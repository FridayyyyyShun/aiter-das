# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Exercise wave64 fusions through their public AITER entry points."""

import os
import subprocess
import sys

import pytest
import torch

import aiter
from aiter.ops import dit_fusions, mhc, sdma_all_to_all, tiled_moe_w8a8


pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or getattr(torch.cuda.get_device_properties(0), "gcnArchName", "").split(":")[0] != "gfx936",
    reason="these HIP kernels require gfx936",
)


def equal_bits(a, b):
    assert torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))


def assert_bf16_swiglu_exact_or_tie(got_bf16, ref_f32):
    """Verify BF16 output matches independent FP32 reference within <=1 BF16 ULP,
    and that any 1-ULP difference occurs strictly at an FP32->BF16 half-way rounding tie
    (due to v_exp_f32 vs libm expf differing by <=2 FP32 ULP)."""
    ref_bf16 = ref_f32.to(torch.bfloat16)
    got_u16 = got_bf16.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    ref_u16 = ref_bf16.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    ulp = (got_u16 - ref_u16).abs()
    assert int(ulp.max().item()) <= 1, f"max BF16 ULP {int(ulp.max().item())} > 1"
    diff_mask = ulp > 0
    diff_cnt = int(diff_mask.sum().item())
    if diff_cnt > 0:
        # Confirm every 1-ULP diff lands within 8 FP32 ULPs of the 0x8000 BF16 rounding boundary.
        ref_i32 = ref_f32.contiguous().view(torch.int32)[diff_mask].to(torch.int64)
        low16 = ref_i32 & 0xFFFF
        dist_to_tie = (low16 - 0x8000).abs()
        assert int(dist_to_tie.max().item()) <= 8, (
            f"non-tie BF16 diff: max dist_to_0x8000={int(dist_to_tie.max().item())}"
        )


def _swiglu7_ref_f32(gate_f32, up_f32):
    g = gate_f32.clamp(max=7.0)
    u = up_f32.clamp(-7.0, 7.0) + 1.0
    return g * (1.0 / (1.0 + torch.exp(-1.702 * g))) * u


def diffusion_case(ops, rows):
    torch.manual_seed(300 + rows)
    bf = torch.bfloat16

    def rand(*shape, dtype=bf):
        return torch.randn(shape, device="cuda", dtype=dtype)

    q, k, v = [rand(rows, h, 128) for h in (32, 8, 8)]
    qo, ko, vo = [torch.empty_like(x) for x in (q, k, v)]
    wq, wk = [rand(3, 128, dtype=torch.float32) for _ in range(2)]
    perm = torch.randperm(rows, device="cuda")
    rope = rand(rows, 64, dtype=torch.float32)
    bounds = (rows // 3, 2 * rows // 3, 1e-6)
    ops.qkv_permute_norm_rope(q, k, v, wq, wk, perm, rope, qo, ko, vo, *bounds)
    equal_bits(vo, v[perm])
    packed = rand(8, rows, 768)
    ops.qkv_permute_norm_rope_cp8_pack(q, k, v, wq, wk, perm, rope, packed, *bounds)
    packed_ref = torch.empty_like(packed)
    ops.cp8_qkv_pack(qo, ko, vo, packed_ref)
    equal_bits(packed, packed_ref)
    kv_packed = torch.empty((8, rows, 256), device="cuda", dtype=bf)
    ops.kv_permute_norm_rope_cp8_pack(k, v, wk, perm, rope, kv_packed, *bounds)
    equal_bits(kv_packed, packed[:, :, 512:])
    q_packed = torch.empty((8, rows, 512), device="cuda", dtype=bf)
    ops.q_permute_norm_rope_cp8_pack(q, wq, perm, rope, q_packed, *bounds)
    equal_bits(q_packed, packed[:, :, :512])

    cp = rand(8, rows, 512)
    cp2 = rand(8, rows, 512)
    restored = rand(2 * rows, 4096)
    ops.cp8_attn_output_restore(cp, cp2, restored, 2 * rows, rows)
    single = torch.empty_like(restored[:rows])
    ops.cp8_attn_slice_restore(cp, single, rows)
    equal_bits(single, cp.transpose(0, 1).reshape(rows, 4096))
    equal_bits(restored[rows:], cp2.transpose(0, 1).reshape(rows, 4096))

    inverse = rand(4096, dtype=torch.float32)
    g = rand(rows, 32, 1, dtype=torch.float32)
    out = torch.empty((rows, 4096), device="cuda", dtype=torch.int8)
    scale = rand(rows, dtype=torch.float32)
    mixed = perm * 2
    ops.attn_permute_gate_quant(restored.view(-1, 32, 128), mixed, g, inverse, out, scale)
    qcp, scp = torch.empty_like(out), torch.empty_like(scale)
    ops.attn_permute_gate_quant_cp8(cp, cp2, mixed, g, inverse, qcp, scp, 2 * rows, rows)
    equal_bits(qcp, out)
    equal_bits(scp, scale)
    residual = torch.empty_like(single)
    norm = torch.empty_like(single)
    ops.residual_rmsnorm_smoothquant(single, restored[rows:], residual, inverse, inverse,
                          out, scale, norm, 1e-6, True, True, True, True)
    equal_bits(residual, single + restored[rows:])

    key, value = rand(rows, 1, 128), rand(rows, 1, 128)
    key_out, value_out = torch.empty_like(key), torch.empty_like(value)
    ops.gather_kv_rows(key, value, perm, key_out, value_out)
    equal_bits(key_out, key[perm])
    equal_bits(value_out, value[perm])
    a, b = rand(rows, 4, 128), rand(rows, 4, 128)
    lse = rand(rows, 4, dtype=torch.float32)
    other = rand(4, rows, dtype=torch.float32)
    merged, stat = torch.empty_like(a), torch.empty_like(lse)
    ops.attention_partition_merge(a, lse, b, other, merged, stat)
    split = torch.empty_like(a)
    ops.splitkv_lse_merge(a, lse.T.contiguous(), split, 1, rows)
    equal_bits(a, split)
    return qo, ko, packed, kv_packed, q_packed, restored, qcp, scp, residual, norm, out, scale, merged, stat, split


def _quant_dynamic_ref(x_bf16, inv_f32):
    smoothed = x_bf16.float() * inv_f32
    max_abs = smoothed.abs().amax(dim=-1)
    max_f64 = max_abs.double()
    scale = (max_f64 / 127.0).float()
    denom = torch.where(max_abs > 0.0, max_f64, torch.ones_like(max_f64))
    factor = torch.where(max_abs > 0.0, (127.0 / denom).float(), torch.zeros_like(max_abs))
    q = torch.round(smoothed * factor[:, None]).clamp(-127.0, 127.0).to(torch.int8)
    return q, scale


def _seq_left_to_right_sum_bf16(routed, rows, heads, top_k, dh):
    view = routed.view(heads, rows, top_k, dh).float()
    acc = torch.zeros((heads, rows, dh), device=routed.device, dtype=torch.float32)
    for k in range(top_k):
        acc = acc + view[:, :, k, :]
    return acc.transpose(0, 1).contiguous().to(torch.bfloat16)


def moe_case(ops, rows, dh=256, de=2560, top_k=6):
    torch.manual_seed(500 + rows + dh + de)
    device = "cuda"
    n = (rows + 63) // 64
    padded = n * 64
    offsets = torch.tensor([0, rows], device=device, dtype=torch.int32)
    experts, starts, ends = ops.route_tiles(offsets, rows, 1, 64)
    assert torch.equal(starts[:n], torch.arange(n, device=device) * 64)
    assert torch.all(ends[:n] == rows) and torch.all(experts[:n] == 0)
    ids = torch.arange(rows, device=device, dtype=torch.int32)
    x = torch.randn(rows, dh, device=device, dtype=torch.bfloat16)
    q = torch.zeros(padded, dh, device=device, dtype=torch.int8)
    sx = torch.zeros(padded, device=device)
    inv = torch.rand(1, dh, device=device) * 0.5 + 0.5
    ops.quantize_dynamic_in_tiles(x, q, sx, ids, experts, starts, ends, inv, 0, n, 1, 1, 64)
    q_ref, sx_ref = _quant_dynamic_ref(x, inv[0])
    equal_bits(sx[:rows], sx_ref)
    equal_bits(q[:rows], q_ref)
    wg = torch.randint(-3, 4, (1, dh, de), device=device, dtype=torch.int8)
    wu = torch.randint(-3, 4, (1, dh, de), device=device, dtype=torch.int8)
    wd = torch.randint(-3, 4, (1, de, dh), device=device, dtype=torch.int8)
    sg, su = [torch.rand(1, de, device=device) * 0.1 for _ in range(2)]
    sd = torch.rand(1, dh, device=device) * 0.1
    gate_args = (q, sx, wg, sg, wu, su)
    hidden = torch.zeros(padded, de, dtype=torch.bfloat16, device=device)
    meta = (experts, starts, ends, 0, n)
    ops.gate_up(*gate_args, hidden, *meta, True, False, -1)
    g_acc = (q[:rows].cpu().to(torch.int32) @ wg[0].cpu().to(torch.int32)).to(device, dtype=torch.float32)
    u_acc = (q[:rows].cpu().to(torch.int32) @ wu[0].cpu().to(torch.int32)).to(device, dtype=torch.float32)
    g_ref = (g_acc * sx[:rows, None]) * sg[0]
    u_ref = (u_acc * sx[:rows, None]) * su[0]
    hidden_ref_f32 = _swiglu7_ref_f32(g_ref, u_ref)
    hidden_ref = hidden_ref_f32.to(torch.bfloat16)
    assert_bf16_swiglu_exact_or_tie(hidden[:rows], hidden_ref_f32)
    qh = torch.zeros_like(hidden, dtype=torch.int8)
    sh = torch.zeros_like(sx)
    invd = torch.rand(1, de, device=device) * 0.5 + 0.5
    ops.quantize_dynamic_down_tiles(hidden, qh, sh, experts, starts, ends, invd, 0, n, 64, 0)
    qh_from_h, sh_from_h = _quant_dynamic_ref(hidden[:rows], invd[0])
    equal_bits(sh[:rows], sh_from_h)
    equal_bits(qh[:rows], qh_from_h)
    qh_indep, sh_indep = _quant_dynamic_ref(hidden_ref, invd[0])
    assert int((qh[:rows].to(torch.int32) - qh_indep.to(torch.int32)).abs().max().item()) <= 1
    torch.testing.assert_close(sh[:rows], sh_indep, atol=1e-6, rtol=1e-2)
    fused, sf = torch.zeros_like(qh), torch.zeros_like(sh)
    ops.fused_gate_up_quant_down(*gate_args, invd, fused, sf, *meta, True, False, -1)
    equal_bits(sf[:rows], sh[:rows])
    equal_bits(fused[:rows], qh[:rows])
    assert int((fused[:rows].to(torch.int32) - qh_indep.to(torch.int32)).abs().max().item()) <= 1
    torch.testing.assert_close(sf[:rows], sh_indep, atol=1e-6, rtol=1e-2)
    routed = torch.zeros(rows, dh, device=device, dtype=torch.bfloat16)
    ops.down_project_scatter(qh, sh, wd, sd, routed, sx[:rows], ids, *meta, True, -1)
    d_acc = (qh[:rows].cpu().to(torch.int32) @ wd[0].cpu().to(torch.int32)).to(device, dtype=torch.float32)
    routed_ref = (((d_acc * sh[:rows, None]) * sd[0]) * sx[:rows, None]).to(torch.bfloat16)
    equal_bits(routed, routed_ref)
    # Distinct non-uniform per-slot values catch any FP32 reduction-order divergence.
    routed_topk = (
        torch.randn(rows * top_k, dh, device=device, dtype=torch.bfloat16)
        * (torch.arange(1, top_k + 1, device=device, dtype=torch.float32).repeat(rows)[:, None] * 0.37)
    ).to(torch.bfloat16)
    reduced = torch.empty(rows, 1, dh, device=device, dtype=torch.bfloat16)
    ops.route_reduce(routed_topk, reduced, rows, 1, top_k)
    reduced_ref = _seq_left_to_right_sum_bf16(routed_topk, rows, 1, top_k, dh)
    equal_bits(reduced, reduced_ref)
    if dh == 256 and top_k == 6:
        reduced6 = torch.empty_like(reduced)
        ops.top6_route_reduce(routed_topk, reduced6, rows, 1)
        equal_bits(reduced6, reduced_ref)
    return q, sx, hidden[:rows], qh[:rows], sh[:rows], fused[:rows], sf[:rows], routed, reduced


@pytest.mark.parametrize("rows", [1, 5, 9, 17, 65])
def test_diffusion(rows):
    diffusion_case(dit_fusions, rows)


@pytest.mark.parametrize("dh,de,top_k", [(256, 2560, 6), (256, 1280, 6), (512, 2048, 8)])
@pytest.mark.parametrize("rows", [1, 5, 9, 17, 65])
def test_moe(dh, de, top_k, rows):
    moe_case(tiled_moe_w8a8, rows, dh=dh, de=de, top_k=top_k)


def test_moe_multitile_swizzle_and_variants():
    """Exercise G_M=16 swizzle across blockIdx.y > 0 (active=18 > 16), BF16 probs, int64 routes, multi-head/expert."""
    torch.manual_seed(700)
    device = "cuda"
    seq, heads, eph, dh, de = 600, 2, 1, 512, 2048
    e_total = heads * eph
    r0, r1 = 545, 544  # 9 + 9 = 18 tiles > G_M=16
    routes = r0 + r1
    offsets = torch.tensor([0, r0, routes], device=device, dtype=torch.int64)
    experts, starts, ends = tiled_moe_w8a8.route_tiles(offsets, routes, e_total, 64)
    active = int((experts >= 0).sum().item())
    assert active == 18
    padded = active * 64
    x = torch.randn(seq, heads, dh, device=device, dtype=torch.bfloat16)
    gather = torch.randint(0, seq, (routes,), device=device, dtype=torch.int64)
    inv_in = torch.rand(e_total, dh, device=device) * 0.5 + 0.5
    q = torch.zeros(padded, dh, device=device, dtype=torch.int8)
    sx = torch.zeros(padded, device=device)
    tiled_moe_w8a8.quantize_dynamic_in_tiles(x, q, sx, gather, experts, starts, ends, inv_in, 0, active, heads, eph, 64)
    wg = torch.randint(-3, 4, (e_total, dh, de), device=device, dtype=torch.int8)
    wu = torch.randint(-3, 4, (e_total, dh, de), device=device, dtype=torch.int8)
    wd = torch.randint(-3, 4, (e_total, de, dh), device=device, dtype=torch.int8)
    sg = torch.rand(e_total, de, device=device) * 0.1
    su = torch.rand(e_total, de, device=device) * 0.1
    sd = torch.rand(e_total, dh, device=device) * 0.1
    hidden = torch.zeros(padded, de, device=device, dtype=torch.bfloat16)
    meta = (experts, starts, ends, 0, active)
    tiled_moe_w8a8.gate_up(q, sx, wg, sg, wu, su, hidden, *meta, True, False, -1)
    qh = torch.zeros(padded, de, device=device, dtype=torch.int8)
    sh = torch.zeros(padded, device=device)
    inv_dn = torch.rand(e_total, de, device=device) * 0.5 + 0.5
    tiled_moe_w8a8.quantize_dynamic_down_tiles(hidden, qh, sh, experts, starts, ends, inv_dn, 0, active, 64, 0)
    fused, sf = torch.zeros_like(qh), torch.zeros_like(sh)
    tiled_moe_w8a8.fused_gate_up_quant_down(q, sx, wg, sg, wu, su, inv_dn, fused, sf, *meta, True, False, -1)
    for t in range(active):
        nr = min(64, int(ends[t].item() - starts[t].item()))
        equal_bits(sh[t * 64 : t * 64 + nr], sf[t * 64 : t * 64 + nr])
        equal_bits(qh[t * 64 : t * 64 + nr], fused[t * 64 : t * 64 + nr])
    probs_bf16 = torch.rand(routes, device=device, dtype=torch.bfloat16)
    route_i64 = torch.randperm(routes, device=device, dtype=torch.int64)
    routed = torch.zeros(routes, dh, device=device, dtype=torch.bfloat16)
    tiled_moe_w8a8.down_project_scatter(qh, sh, wd, sd, routed, probs_bf16, route_i64, *meta, True, -1)
    ref = torch.zeros_like(routed)
    for t in range(active):
        e = int(experts[t].item())
        st = int(starts[t].item())
        nr = min(64, int(ends[t].item()) - st)
        q_sl = qh[t * 64 : t * 64 + nr].float()
        s_sl = sh[t * 64 : t * 64 + nr, None]
        p_sl = probs_bf16[st : st + nr].float()[:, None]
        vals = (((q_sl @ wd[e].float()) * s_sl) * sd[e] * p_sl).to(torch.bfloat16)
        ref[route_i64[st : st + nr]] = vals
    equal_bits(routed, ref)


@pytest.mark.parametrize("de", [1280, 2048, 2560])
@pytest.mark.parametrize("pack_k", [64, 128])
def test_moe_quant_down_pack_k(de, pack_k):
    torch.manual_seed(800 + de + pack_k)
    device = "cuda"
    rows, active = 70, 2
    offsets = torch.tensor([0, rows], device=device, dtype=torch.int32)
    experts, starts, ends = tiled_moe_w8a8.route_tiles(offsets, rows, 1, 64)
    hidden = torch.randn(active * 64, de, device=device, dtype=torch.bfloat16)
    invd = torch.rand(1, de, device=device) * 0.5 + 0.5
    q0 = torch.zeros(active * 64, de, device=device, dtype=torch.int8)
    s0 = torch.zeros(active * 64, device=device)
    qp = torch.zeros_like(q0)
    sp = torch.zeros_like(s0)
    tiled_moe_w8a8.quantize_dynamic_down_tiles(hidden, q0, s0, experts, starts, ends, invd, 0, active, 64, 0)
    tiled_moe_w8a8.quantize_dynamic_down_tiles(hidden, qp, sp, experts, starts, ends, invd, 0, active, 64, pack_k)
    equal_bits(s0[:rows], sp[:rows])
    q0_packed = q0.view(active, 64, de // pack_k, pack_k).permute(0, 2, 1, 3).contiguous()
    qp_view = qp.view(active, de // pack_k, 64, pack_k)
    for t, nr in ((0, 64), (1, rows - 64)):
        equal_bits(qp_view[t, :, :nr, :], q0_packed[t, :, :nr, :])


@pytest.mark.parametrize("dh", [256, 512])
@pytest.mark.parametrize("top_k", [1, 2, 3, 4, 5, 7, 9, 12])
def test_moe_route_reduce_generic_topk(dh, top_k):
    rows, heads = 19, 2
    torch.manual_seed(900 + dh + top_k)
    routed = (
        torch.randn(rows * heads * top_k, dh, device="cuda", dtype=torch.bfloat16)
        * (torch.arange(1, top_k + 1, device="cuda", dtype=torch.float32).repeat(rows * heads)[:, None] * 0.41)
    ).to(torch.bfloat16)
    out = torch.empty(rows, heads, dh, device="cuda", dtype=torch.bfloat16)
    tiled_moe_w8a8.route_reduce(routed, out, rows, heads, top_k)
    ref = _seq_left_to_right_sum_bf16(routed, rows, heads, top_k, dh)
    equal_bits(out, ref)


@pytest.mark.parametrize("dh,de", [(512, 2048), (256, 2560), (256, 1280)])
@pytest.mark.parametrize("per_channel", [True, False])
@pytest.mark.parametrize("static_sq", [False, True])
@pytest.mark.parametrize("skip_expert", [-1, 2])
def test_moe_preshuffled_and_hidden_layout1(dh, de, per_channel, static_sq, skip_expert):
    """Strict 0-bit parity for preshuffled=True (layout 0, layout 1, fused) under inference_mode."""
    torch.manual_seed(1100 + dh + de + int(per_channel) * 10 + int(static_sq) * 100 + skip_expert)
    dev = "cuda"
    with torch.inference_mode():
        e_cnt = 8
        counts = torch.tensor([0, 1, 17, 63, 64, 65, 129, 43], dtype=torch.int32, device=dev)
        offsets = torch.zeros(e_cnt + 1, dtype=torch.int32, device=dev)
        offsets[1:] = counts.cumsum(0)
        routes = int(offsets[-1].item())
        te, ts, tend = tiled_moe_w8a8.route_tiles(offsets, routes, e_cnt, 64)
        active = int((te >= 0).sum().item())
        rows = active * 64

        qx = torch.randint(-64, 64, (rows, dh), dtype=torch.int8, device=dev)
        wg = torch.randint(-64, 64, (e_cnt, dh, de), dtype=torch.int8, device=dev)
        wu = torch.randint(-64, 64, (e_cnt, dh, de), dtype=torch.int8, device=dev)
        wd = torch.randint(-64, 64, (e_cnt, de, dh), dtype=torch.int8, device=dev)
        wg_p0 = tiled_moe_w8a8.preshuffle_weight(wg, out_perm16=False)
        wu_p0 = tiled_moe_w8a8.preshuffle_weight(wu, out_perm16=False)
        wg_p1 = tiled_moe_w8a8.preshuffle_weight(wg, out_perm16=True)
        wu_p1 = tiled_moe_w8a8.preshuffle_weight(wu, out_perm16=True)
        wd_p0 = tiled_moe_w8a8.preshuffle_weight(wd, out_perm16=False)
        assert wg_p0.shape == (e_cnt, de // 32, dh // 32, 4, 16, 2, 8)
        assert wg_p1.shape == (e_cnt, de // 32, dh // 32, 4, 16, 2, 8)
        assert wd_p0.shape == (e_cnt, dh // 32, de // 32, 4, 16, 2, 8)

        wgs = torch.rand((e_cnt, de) if per_channel else (e_cnt,), dtype=torch.float32, device=dev) * 0.002
        wus = torch.rand((e_cnt, de) if per_channel else (e_cnt,), dtype=torch.float32, device=dev) * 0.002
        wds = torch.rand((e_cnt, dh) if per_channel else (e_cnt,), dtype=torch.float32, device=dev) * 0.002
        xs = torch.rand((e_cnt,) if static_sq else (rows,), dtype=torch.float32, device=dev) * 0.05
        invd = torch.rand((e_cnt, de), dtype=torch.float32, device=dev) + 0.5
        prob = torch.rand((routes,), dtype=torch.float32, device=dev)
        route = torch.arange(routes, dtype=torch.int32, device=dev)

        # Unshuffled reference
        h_ref = torch.zeros((rows, de), dtype=torch.bfloat16, device=dev)
        qh_ref = torch.zeros((rows, de), dtype=torch.int8, device=dev)
        sh_ref = torch.zeros((rows,), dtype=torch.float32, device=dev)
        o_ref = torch.zeros((routes, dh), dtype=torch.bfloat16, device=dev)
        tiled_moe_w8a8.gate_up(qx, xs, wg, wgs, wu, wus, h_ref, te, ts, tend, 0, active, per_channel, static_sq, skip_expert, False, 0)
        tiled_moe_w8a8.quantize_dynamic_down_tiles(h_ref, qh_ref, sh_ref, te, ts, tend, invd, 0, active, 64, 0, 0)
        tiled_moe_w8a8.down_project_scatter(qh_ref, sh_ref, wd, wds, o_ref, prob, route, te, ts, tend, 0, active, per_channel, skip_expert, False)

        # Preshuffled layout 0 (7D) + fused_gate_up_quant_down preshuffled
        h_0 = torch.zeros_like(h_ref)
        qh_0 = torch.zeros_like(qh_ref)
        sh_0 = torch.zeros_like(sh_ref)
        o_0 = torch.zeros_like(o_ref)
        tiled_moe_w8a8.gate_up(qx, xs, wg_p0, wgs, wu_p0, wus, h_0, te, ts, tend, 0, active, per_channel, static_sq, skip_expert, True, 0)
        tiled_moe_w8a8.quantize_dynamic_down_tiles(h_0, qh_0, sh_0, te, ts, tend, invd, 0, active, 64, 0, 0)
        tiled_moe_w8a8.down_project_scatter(qh_0, sh_0, wd_p0, wds, o_0, prob, route, te, ts, tend, 0, active, per_channel, skip_expert, True)
        equal_bits(h_0, h_ref)
        equal_bits(qh_0, qh_ref)
        equal_bits(sh_0, sh_ref)
        equal_bits(o_0, o_ref)

        qf_p = torch.zeros_like(qh_ref)
        sf_p = torch.zeros_like(sh_ref)
        tiled_moe_w8a8.fused_gate_up_quant_down(qx, xs, wg_p0, wgs, wu_p0, wus, invd, qf_p, sf_p, te, ts, tend, 0, active, per_channel, static_sq, skip_expert, True)
        equal_bits(qf_p, qh_ref)
        equal_bits(sf_p, sh_ref)

        # Preshuffled layout 1 (exercise both 7D and 3D views)
        h_1 = torch.zeros_like(h_ref)
        qh_1 = torch.zeros_like(qh_ref)
        sh_1 = torch.zeros_like(sh_ref)
        o_1 = torch.zeros_like(o_ref)
        wg_in = wg_p1.view(e_cnt, dh, de) if skip_expert >= 0 else wg_p1
        wu_in = wu_p1.view(e_cnt, dh, de) if skip_expert >= 0 else wu_p1
        tiled_moe_w8a8.gate_up(qx, xs, wg_in, wgs, wu_in, wus, h_1, te, ts, tend, 0, active, per_channel, static_sq, skip_expert, True, 1)
        tiled_moe_w8a8.quantize_dynamic_down_tiles(h_1, qh_1, sh_1, te, ts, tend, invd, 0, active, 64, 0, 1)
        tiled_moe_w8a8.down_project_scatter(qh_1, sh_1, wd_p0.view(e_cnt, de, dh), wds, o_1, prob, route, te, ts, tend, 0, active, per_channel, skip_expert, True)
        equal_bits(qh_1, qh_ref)
        equal_bits(sh_1, sh_ref)
        equal_bits(o_1, o_ref)


@pytest.mark.parametrize("r_cnt", [0, 1, 15, 16, 17, 64])
def test_moe_hidden_layout1_edge_rows(r_cnt):
    """Verify boundary row counts, BF16 probs and int64 routes on hidden_layout=1."""
    torch.manual_seed(1200 + r_cnt)
    dev = "cuda"
    with torch.inference_mode():
        e_cnt, dh, de = 4, 512, 2048
        counts = torch.tensor([r_cnt, 0, 0, 0], dtype=torch.int32, device=dev)
        offsets = torch.zeros(e_cnt + 1, dtype=torch.int32, device=dev)
        offsets[1:] = counts.cumsum(0)
        te, ts, tend = tiled_moe_w8a8.route_tiles(offsets, r_cnt, e_cnt, 64)
        active = int((te >= 0).sum().item())
        if active == 0:
            assert r_cnt == 0
            return
        rows = active * 64
        qx = torch.randint(-64, 64, (rows, dh), dtype=torch.int8, device=dev)
        xs = torch.rand((rows,), dtype=torch.float32, device=dev) * 0.05
        wg = torch.randint(-64, 64, (e_cnt, dh, de), dtype=torch.int8, device=dev)
        wu = torch.randint(-64, 64, (e_cnt, dh, de), dtype=torch.int8, device=dev)
        wd = torch.randint(-64, 64, (e_cnt, de, dh), dtype=torch.int8, device=dev)
        wgs = torch.rand((e_cnt, de), dtype=torch.float32, device=dev) * 0.002
        wus = torch.rand((e_cnt, de), dtype=torch.float32, device=dev) * 0.002
        wds = torch.rand((e_cnt, dh), dtype=torch.float32, device=dev) * 0.002
        invd = torch.rand((e_cnt, de), dtype=torch.float32, device=dev) + 0.5
        prob = torch.rand((r_cnt,), dtype=torch.bfloat16, device=dev)
        route = torch.arange(r_cnt, dtype=torch.int64, device=dev)

        h_ref = torch.zeros((rows, de), dtype=torch.bfloat16, device=dev)
        qh_ref = torch.zeros((rows, de), dtype=torch.int8, device=dev)
        sh_ref = torch.zeros((rows,), dtype=torch.float32, device=dev)
        o_ref = torch.zeros((r_cnt, dh), dtype=torch.bfloat16, device=dev)
        tiled_moe_w8a8.gate_up(qx, xs, wg, wgs, wu, wus, h_ref, te, ts, tend, 0, active, True, False, -1, False, 0)
        tiled_moe_w8a8.quantize_dynamic_down_tiles(h_ref, qh_ref, sh_ref, te, ts, tend, invd, 0, active, 64, 0, 0)
        tiled_moe_w8a8.down_project_scatter(qh_ref, sh_ref, wd, wds, o_ref, prob, route, te, ts, tend, 0, active, True, -1, False)

        h_1 = torch.zeros_like(h_ref)
        qh_1 = torch.zeros_like(qh_ref)
        sh_1 = torch.zeros_like(sh_ref)
        o_1 = torch.zeros_like(o_ref)
        tiled_moe_w8a8.gate_up(
            qx, xs, tiled_moe_w8a8.preshuffle_weight(wg, True), wgs,
            tiled_moe_w8a8.preshuffle_weight(wu, True), wus, h_1, te, ts, tend, 0, active, True, False, -1, True, 1,
        )
        tiled_moe_w8a8.quantize_dynamic_down_tiles(h_1, qh_1, sh_1, te, ts, tend, invd, 0, active, 64, 0, 1)
        tiled_moe_w8a8.down_project_scatter(
            qh_1, sh_1, tiled_moe_w8a8.preshuffle_weight(wd, False), wds, o_1, prob, route, te, ts, tend, 0, active, True, -1, True,
        )
        equal_bits(qh_1, qh_ref)
        equal_bits(sh_1, sh_ref)
        equal_bits(o_1, o_ref)


@pytest.mark.parametrize("m,hidden,split_k,hc_mult3", [
    (1, 4096, 32, 24),
    (17, 1024, 1, 24),
    (64, 4096, 4, 24),
    (65, 6144, 4, 24),
    (256, 4096, 2, 4),
    (1024, 6144, 4, 24),
])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_mhc_pre_gemm_sqrsum_0bit_tilek_parity(m, hidden, split_k, hc_mult3, dtype):
    """Verify mhc_pre_gemm_sqrsum tile_k=64 vs tile_k=128 strict 0-bit parity and FP32 accuracy."""
    torch.manual_seed(1300 + m + hidden + split_k + hc_mult3)
    dev = "cuda"
    hc_h = 4 * hidden
    with torch.inference_mode():
        x = torch.randn((m, hc_h), dtype=dtype, device=dev)
        fn = torch.randn((hc_mult3, hc_h), dtype=torch.float32, device=dev) * 0.02
        pad_n = ((hc_mult3 + 31) // 32) * 32
        o64 = torch.empty((split_k, m, pad_n), dtype=torch.float32, device=dev)
        s64 = torch.empty((split_k, m), dtype=torch.float32, device=dev)
        o128 = torch.empty_like(o64)
        s128 = torch.empty_like(s64)
        mhc.mhc_pre_gemm_sqrsum(o64[:, :, :hc_mult3], s64, x, fn, 64, False)
        mhc.mhc_pre_gemm_sqrsum(o128[:, :, :hc_mult3], s128, x, fn, 128, False)
        equal_bits(o64[:, :, :hc_mult3], o128[:, :, :hc_mult3])
        equal_bits(s64, s128)
        # Verify against independent PyTorch FP32 reference across splits
        x_f32 = x.float()
        out_ref = x_f32 @ fn.t()
        sq_ref = (x_f32 * x_f32).sum(dim=-1)
        torch.testing.assert_close(o128[:, :, :hc_mult3].sum(dim=0), out_ref, atol=1e-2, rtol=1e-3)
        torch.testing.assert_close(s128.sum(dim=0), sq_ref, atol=1e-1, rtol=1e-4)


def test_mhc_pre_explicit_tile_k_override():
    """Verify AITER_MHC_PRE_TILE_K=64/128 is respected by both Python dispatch and C++ stage1 trace."""
    script = (
        "import hashlib, sys, torch, aiter\n"
        "torch.manual_seed(1400)\n"
        "m = int(sys.argv[1])\n"
        "hc_mult, hidden = 4, 4096\n"
        "res = torch.randn((m, hc_mult, hidden), dtype=torch.bfloat16, device='cuda')\n"
        "fn = torch.randn((24, hc_mult * hidden), dtype=torch.float32, device='cuda') * 0.02\n"
        "hc_scale = torch.ones((3,), dtype=torch.float32, device='cuda')\n"
        "hc_base = torch.zeros((24,), dtype=torch.float32, device='cuda')\n"
        "p, c, y = aiter.mhc_pre(res, fn, hc_scale, hc_base, 1e-6, 1e-6, 1e-6, 1.0, 20, False)\n"
        "torch.cuda.synchronize()\n"
        "def hbytes(t):\n"
        "    return hashlib.sha256(t.cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()\n"
        "print('SHA256', hbytes(p), hbytes(c), hbytes(y))\n"
    )
    for m, expected_auto, check_comb_exact in ((1, "64", False), (1024, "128", True)):
        digests = {}
        for mode, expected_tk in (("auto", expected_auto), ("64", "64"), ("128", "128")):
            env = os.environ.copy()
            env.pop("AITER_MHC_PRE_TILE_K", None)
            env.pop("AITER_MHC_PRE_SPLITK", None)
            if mode != "auto":
                env["AITER_MHC_PRE_TILE_K"] = mode
                env["AITER_MHC_PRE_SPLITK"] = "32"
            env["AITER_MHC_PRE_TRACE"] = "1"
            proc = subprocess.run(
                [sys.executable, "-c", script, str(m)],
                env=env,
                capture_output=True,
                text=True,
                check=True,
            )
            assert f"tile_k={expected_tk} " in proc.stdout, f"m={m} mode={mode} stdout: {proc.stdout}"
            assert f"tile_k={expected_tk} " in proc.stderr, f"m={m} mode={mode} stderr: {proc.stderr}"
            sha_lines = [ln for ln in proc.stdout.splitlines() if ln.startswith("SHA256 ")]
            assert len(sha_lines) == 1
            _, hp, hc, hy = sha_lines[0].split()
            digests[mode] = (hp, hc, hy)
        # Note: m=1 routes to upstream mhc_pre_big_fuse (stage2), whose comb_mix is non-deterministic
        # across calls on identical stage1 inputs; stage1 m=1 0-bit parity is covered above.
        if check_comb_exact:
            assert digests["64"] == digests["128"]
            assert digests["auto"] == digests[expected_auto]
        else:
            assert digests["64"][0] == digests["128"][0] and digests["64"][2] == digests["128"][2]
            assert digests["auto"][0] == digests[expected_auto][0] and digests["auto"][2] == digests[expected_auto][2]


def test_moe_int64_large_offset():
    """Verify 64-bit global offsets when routes * DH > 2^31 for both down_project_scatter and route_reduce."""
    seq, heads, top_k, dh, de = 270000, 2, 8, 512, 2048
    routes = seq * heads * top_k
    routed = torch.zeros((routes, dh), device="cuda", dtype=torch.bfloat16)
    # Scatter 1 tile onto the tail route index (routes - 1) where route * DH > 2^31.
    qh = torch.ones((64, de), device="cuda", dtype=torch.int8)
    sh = torch.ones((64,), device="cuda", dtype=torch.float32)
    wd = torch.ones((1, de, dh), device="cuda", dtype=torch.int8)
    wds = torch.full((1, dh), 1.0 / de, device="cuda", dtype=torch.float32)
    prob = torch.ones((1,), device="cuda", dtype=torch.float32)
    route_dst = torch.tensor([routes - 1], device="cuda", dtype=torch.int32)
    exp = torch.tensor([0], device="cuda", dtype=torch.int32)
    st = torch.tensor([0], device="cuda", dtype=torch.int32)
    en = torch.tensor([1], device="cuda", dtype=torch.int32)
    tiled_moe_w8a8.down_project_scatter(qh, sh, wd, wds, routed, prob, route_dst, exp, st, en, 0, 1, True, -1)
    assert torch.all(routed[routes - 1] == 1.0)
    routed[-top_k:-1, :] = 1.0
    out = torch.empty((seq, heads, dh), device="cuda", dtype=torch.bfloat16)
    tiled_moe_w8a8.route_reduce(routed, out, seq, heads, top_k)
    assert torch.all(out[seq - 1, heads - 1] == float(top_k))
    assert torch.all(out[0, 0] == 0.0)


def test_reject_invalid_moe_inputs():
    device = "cuda"
    exp = torch.zeros(1, device=device, dtype=torch.int32)
    st = torch.zeros(1, device=device, dtype=torch.int32)
    en = torch.ones(1, device=device, dtype=torch.int32)
    x = torch.zeros(4, 256, device=device, dtype=torch.bfloat16)
    q = torch.zeros(64, 256, device=device, dtype=torch.int8)
    s = torch.zeros(64, device=device)
    ids = torch.zeros(4, device=device, dtype=torch.int32)
    inv = torch.ones(1, 256, device=device)
    with pytest.raises(RuntimeError, match="invalid input tile layout"):
        tiled_moe_w8a8.quantize_dynamic_in_tiles(x, q, s, ids, exp, st, en, inv, 0, 1, 1, 0, 64)
    hid = torch.zeros(64, 2048, device=device, dtype=torch.bfloat16)
    qh_small = torch.zeros(32, 2048, device=device, dtype=torch.int8)
    invd = torch.ones(1, 2048, device=device)
    with pytest.raises(RuntimeError, match="down tile buffers too small"):
        tiled_moe_w8a8.quantize_dynamic_down_tiles(hid, qh_small, s, exp, st, en, invd, 0, 1, 64, 0)
    wg = torch.zeros(1, 256, 2048, device=device, dtype=torch.int8)
    sg = torch.ones(1, 2048, device=device)
    with pytest.raises(RuntimeError, match="unsupported"):
        tiled_moe_w8a8.gate_up(q, s, wg, sg, wg, sg, hid, exp, st, en, 0, 1, True, False, -1)
    wg_ok = torch.zeros(1, 256, 2560, device=device, dtype=torch.int8)
    sg_small = torch.ones(1, 128, device=device)
    hid_ok = torch.zeros(64, 2560, device=device, dtype=torch.bfloat16)
    with pytest.raises(RuntimeError, match="invalid expert scales"):
        tiled_moe_w8a8.gate_up(q, s, wg_ok, sg_small, wg_ok, sg_small, hid_ok, exp, st, en, 0, 1, True, False, -1)
    qh_ok = torch.zeros(64, 2560, device=device, dtype=torch.int8)
    wd_ok = torch.zeros(1, 2560, 256, device=device, dtype=torch.int8)
    wds_ok = torch.ones(1, 256, device=device)
    out_r = torch.zeros(4, 256, device=device, dtype=torch.bfloat16)
    with pytest.raises(RuntimeError, match="invalid down projection buffers"):
        tiled_moe_w8a8.down_project_scatter(qh_ok, s, wd_ok, wds_ok, out_r, s[:2], ids[:4], exp, st, en, 0, 1, True, -1)
    out3 = torch.empty(4, 1, 256, device=device, dtype=torch.bfloat16)
    with pytest.raises(RuntimeError, match="top_k"):
        tiled_moe_w8a8.route_reduce(out_r, out3, 4, 1, 0)
    with pytest.raises(RuntimeError, match="hidden_layout=1 requires preshuffled"):
        tiled_moe_w8a8.gate_up(q, s, wg_ok, torch.ones(1, 2560, device=device), wg_ok, torch.ones(1, 2560, device=device), hid_ok, exp, st, en, 0, 1, True, False, -1, False, 1)
    with pytest.raises(RuntimeError, match="hidden_layout=1 requires bm=64"):
        tiled_moe_w8a8.quantize_dynamic_down_tiles(hid, torch.zeros_like(hid, dtype=torch.int8), s, exp, st, en, invd, 0, 1, 64, 64, 1)
    bad_7d = torch.zeros(1, 1, 1, 4, 16, 2, 8, device=device, dtype=torch.int8)
    with pytest.raises(RuntimeError, match="invalid gate/up weights"):
        tiled_moe_w8a8.gate_up(q, s, bad_7d, torch.ones(1, 2560, device=device), bad_7d, torch.ones(1, 2560, device=device), hid_ok, exp, st, en, 0, 1, True, False, -1, True, 0)


def test_reject_short_cp8_tail():
    src = torch.zeros(8, 1, 512, dtype=torch.bfloat16, device="cuda")
    out = torch.empty(3, 4096, dtype=src.dtype, device=src.device)
    with pytest.raises(RuntimeError, match="source lengths"):
        dit_fusions.cp8_attn_output_restore(src, src, out, 3, 1)


def test_reject_short_route_offsets():
    offsets = torch.zeros(2, device="cuda", dtype=torch.int32)
    with pytest.raises(RuntimeError, match="route offsets"):
        tiled_moe_w8a8.route_tiles(offsets, 64, 2, 64)


def test_sdma_slot_bounds():
    arena = sdma_all_to_all.DEFAULT_ARENA_BYTES
    qkv = sdma_all_to_all._slot_bounds(sdma_all_to_all.SLOT_QKV, arena)
    kv = sdma_all_to_all._slot_bounds(sdma_all_to_all.SLOT_KV, arena)
    q = sdma_all_to_all._slot_bounds(sdma_all_to_all.SLOT_Q, arena)
    video = sdma_all_to_all._slot_bounds(sdma_all_to_all.SLOT_VIDEO, arena)
    tail = sdma_all_to_all._slot_bounds(sdma_all_to_all.SLOT_TAIL, arena)
    assert kv[0] + kv[1] <= q[0]
    assert qkv[0] + qkv[1] <= video[0]
    assert q[0] + q[1] <= video[0]
    assert video[0] + video[1] <= tail[0]
    assert tail[0] + tail[1] == arena
    with pytest.raises(ValueError, match="invalid SDMA slot"):
        sdma_all_to_all._slot_bounds(99, arena)
    with pytest.raises(ValueError, match="exceeds initialized arena_bytes"):
        sdma_all_to_all._slot_bounds(sdma_all_to_all.SLOT_TAIL, arena - 1)


def test_opt_compiler_config_enables_vgpr_flag():
    """Guard against CI builds dropping -support-768-vgprs=true on gfx936 MoE/mHC modules."""
    from aiter.jit.core import get_args_of_build

    for mod in ("module_tiled_moe_w8a8_gfx936", "module_mhc"):
        args = get_args_of_build(mod)
        hip_flags = " ".join(str(f) for f in args["flags_extra_hip"])
        assert "-support-768-vgprs=true" in hip_flags, f"{mod} missing 768-vgpr flag: {hip_flags}"
