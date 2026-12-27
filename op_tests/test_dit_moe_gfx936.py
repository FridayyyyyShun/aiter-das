# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Exercise wave64 fusions through their public AITER entry points."""

import pytest
import torch

from aiter.ops import dit_fusions, sdma_all_to_all, tiled_moe_w8a8


pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or getattr(torch.cuda.get_device_properties(0), "gcnArchName", "").split(":")[0] != "gfx936",
    reason="these HIP kernels require gfx936",
)


def equal_bits(a, b):
    assert torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))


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


def _swiglu7_ref(gate_f32, up_f32):
    g = gate_f32.clamp(max=7.0)
    u = up_f32.clamp(-7.0, 7.0) + 1.0
    return (g * torch.sigmoid(1.702 * g) * u).to(torch.bfloat16)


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
    equal_bits(sx[:rows], ((x.float() * inv[0]).abs().amax(1).double() / 127).float())
    wg = torch.randint(-3, 4, (1, dh, de), device=device, dtype=torch.int8)
    wu = torch.randint(-3, 4, (1, dh, de), device=device, dtype=torch.int8)
    wd = torch.randint(-3, 4, (1, de, dh), device=device, dtype=torch.int8)
    sg, su = [torch.rand(1, de, device=device) * 0.1 for _ in range(2)]
    sd = torch.rand(1, dh, device=device) * 0.1
    gate_args = (q, sx, wg, sg, wu, su)
    hidden = torch.zeros(padded, de, dtype=torch.bfloat16, device=device)
    meta = (experts, starts, ends, 0, n)
    ops.gate_up(*gate_args, hidden, *meta, True, False, -1)
    g_ref = (q[:rows].float() @ wg[0].float()) * sx[:rows, None] * sg[0]
    u_ref = (q[:rows].float() @ wu[0].float()) * sx[:rows, None] * su[0]
    torch.testing.assert_close(hidden[:rows], _swiglu7_ref(g_ref, u_ref), atol=1e-2, rtol=1e-2)
    qh = torch.zeros_like(hidden, dtype=torch.int8)
    sh = torch.zeros_like(sx)
    invd = torch.rand(1, de, device=device) * 0.5 + 0.5
    ops.quantize_dynamic_down_tiles(hidden, qh, sh, experts, starts, ends, invd, 0, n, 64, 0)
    fused, sf = torch.zeros_like(qh), torch.zeros_like(sh)
    ops.fused_gate_up_quant_down(*gate_args, invd, fused, sf, *meta, True, False, -1)
    equal_bits(sh[:rows], sf[:rows])
    equal_bits(qh[:rows], fused[:rows])
    routed = torch.zeros(rows, dh, device=device, dtype=torch.bfloat16)
    ops.down_project_scatter(qh, sh, wd, sd, routed, sx[:rows], ids, *meta, True, -1)
    routed_ref = (((qh[:rows].float() @ wd[0].float()) * sh[:rows, None]) * sd[0] * sx[:rows, None]).to(torch.bfloat16)
    equal_bits(routed, routed_ref)
    repeated = routed.repeat_interleave(top_k, dim=0)
    reduced = torch.empty_like(routed).view(rows, 1, dh)
    ops.route_reduce(repeated, reduced, rows, 1, top_k)
    equal_bits(reduced[:, 0], (routed.float() * top_k).bfloat16())
    if dh == 256 and top_k == 6:
        reduced6 = torch.empty_like(reduced)
        ops.top6_route_reduce(repeated, reduced6, rows, 1)
        equal_bits(reduced6, reduced)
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


def test_moe_route_reduce_generic_topk():
    rows, heads, dh, top_k = 19, 2, 512, 4
    torch.manual_seed(900)
    routed = torch.randn(rows * heads * top_k, dh, device="cuda", dtype=torch.bfloat16)
    out = torch.empty(rows, heads, dh, device="cuda", dtype=torch.bfloat16)
    tiled_moe_w8a8.route_reduce(routed, out, rows, heads, top_k)
    ref = routed.view(heads, rows, top_k, dh).float().sum(dim=2).transpose(0, 1).to(torch.bfloat16)
    equal_bits(out, ref)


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
