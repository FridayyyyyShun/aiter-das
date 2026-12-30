# SPDX-License-Identifier: Apache-2.0
"""Fused DeepSeek-V4.1 Attention Chain 1 (QKV-LoRA + Q-Norm + Q-RoPE) & Chain 2 (WoA/WoB) ops for Hygon DCU (gfx938)."""

from __future__ import annotations

import importlib.util
import os
import sys
from functools import lru_cache
from typing import Dict, Optional, Tuple

import torch
import triton
import triton.language as tl

_JIT_SO_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "jit",
    "module_dsv41_attn_fused.so",
)

# Keyed by (device_index, data_ptr, shape, panel, pack) -> prepacked contiguous tensor.
# Using a module-level dict ensures cache hits even when callers pass fresh .t() views.
_PANEL_CACHE: Dict[Tuple[int, int, Tuple[int, int], int, int], torch.Tensor] = {}


@lru_cache(maxsize=1)
def _load_ext():
    name = "module_dsv41_attn_fused"
    if name in sys.modules:
        return sys.modules[name]
    if os.path.exists(_JIT_SO_PATH):
        spec = importlib.util.spec_from_file_location(name, _JIT_SO_PATH)
        if spec is not None and spec.loader is not None:
            mod = importlib.util.module_from_spec(spec)
            sys.modules[name] = mod
            spec.loader.exec_module(mod)
            return mod
    from ..jit import core

    try:
        return core.get_module(name)
    except ModuleNotFoundError:
        d_args = core.get_args_of_build(name)
        core.build_module(
            md_name=name,
            srcs=d_args["srcs"],
            flags_extra_cc=d_args["flags_extra_cc"],
            flags_extra_hip=d_args["flags_extra_hip"],
            blob_gen_cmd=d_args["blob_gen_cmd"],
            extra_include=d_args["extra_include"],
            extra_ldflags=d_args["extra_ldflags"],
            verbose=d_args["verbose"],
            is_python_module=d_args["is_python_module"],
            is_standalone=d_args["is_standalone"],
            torch_exclude=d_args["torch_exclude"],
            hipify=d_args.get("hipify", False),
            prefer_hipcc=d_args.get("prefer_hipcc", False),
        )
        return core.get_module(name)


def _normalize_nk_weight(w: torch.Tensor, expected_n: int, expected_k: int) -> Optional[torch.Tensor]:
    """Return a contiguous [N, K] view of w, supporting both [N, K] contiguous and [K, N] stride-(1, K)."""
    if w.ndim != 2 or w.dtype != torch.int8:
        return None
    if w.shape == (expected_n, expected_k) and w.is_contiguous():
        return w
    if w.shape == (expected_k, expected_n) and w.stride(0) == 1 and w.stride(1) == expected_k:
        wt = w.t()
        if wt.is_contiguous():
            return wt
    return None


def _get_panel_weight(w_nk: torch.Tensor, panel: int, pack: int) -> Optional[torch.Tensor]:
    """Prepack contiguous [N, K] int8 weight into [N//panel, K//pack, panel, pack] and cache."""
    key = (w_nk.device.index, w_nk.data_ptr(), (int(w_nk.shape[0]), int(w_nk.shape[1])), panel, pack)
    hit = _PANEL_CACHE.get(key)
    if hit is not None:
        return hit
    if torch.cuda.is_current_stream_capturing():
        return None
    n, k = w_nk.shape
    tiled = (
        w_nk.view(n // panel, panel, k // pack, pack)
        .transpose(1, 2)
        .contiguous()
        .view(n, k)
    )
    _PANEL_CACHE[key] = tiled
    return tiled


@triton.jit
def _splitk_panel_i32_kernel(
    A,
    W,
    T,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    SK: tl.constexpr,
    ORDER: tl.constexpr,
    PACK: tl.constexpr,
    PANEL: tl.constexpr,
    MASK_M: tl.constexpr,
):
    p = tl.program_id(0)
    split = tl.program_id(1)
    num_m = tl.cdiv(M, BM)
    num_n = N // BN
    if ORDER == 1:
        i, j = p % num_m, p // num_m
    else:
        i, j = p // num_n, p % num_n
    rows = i * BM + tl.arange(0, BM)
    cols = j * BN + tl.arange(0, BN)
    CNT: tl.constexpr = K // (BK * SK)
    r = split * CNT * BK + tl.arange(0, BK)
    a = A + rows[:, None] * K + r[None, :]
    w = (
        W
        + (cols[:, None] // PANEL) * PANEL * K
        + (r[None, :] // PACK) * PANEL * PACK
        + (cols[:, None] % PANEL) * PACK
        + r[None, :] % PACK
    )
    acc = tl.full((BM, BN), 0, tl.int32)
    if MASK_M:
        m_mask = rows < M
        for _ in range(CNT):
            x = tl.load(a, mask=m_mask[:, None], other=0)
            v = tl.load(w)
            acc = tl.dot(x, tl.trans(v), acc, out_dtype=tl.int32)
            a += BK
            w += BK * PANEL
        tl.store(
            T + (split * M + rows[:, None]) * N + cols[None, :],
            acc,
            mask=m_mask[:, None],
        )
    else:
        for _ in range(CNT):
            x = tl.load(a)
            v = tl.load(w)
            acc = tl.dot(x, tl.trans(v), acc, out_dtype=tl.int32)
            a += BK
            w += BK * PANEL
        tl.store(T + (split * M + rows[:, None]) * N + cols[None, :], acc)


@triton.jit
def _panel_gemm_bf16_kernel(
    A,
    W,
    SX,
    SW,
    Y,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    ORDER: tl.constexpr,
    PACK: tl.constexpr,
    PANEL: tl.constexpr,
    MASK_M: tl.constexpr,
):
    p = tl.program_id(0)
    num_m = tl.cdiv(M, BM)
    num_n = N // BN
    if ORDER == 1:
        i, j = p % num_m, p // num_m
    else:
        i, j = p // num_n, p % num_n
    rows = i * BM + tl.arange(0, BM)
    cols = j * BN + tl.arange(0, BN)
    r = tl.arange(0, BK)
    a = A + rows[:, None] * K + r[None, :]
    w = (
        W
        + (cols[:, None] // PANEL) * PANEL * K
        + (r[None, :] // PACK) * PANEL * PACK
        + (cols[:, None] % PANEL) * PACK
        + r[None, :] % PACK
    )
    acc = tl.full((BM, BN), 0, tl.int32)
    if MASK_M:
        m_mask = rows < M
        for _ in range(K // BK):
            x = tl.load(a, mask=m_mask[:, None], other=0)
            v = tl.load(w)
            acc = tl.dot(x, tl.trans(v), acc, out_dtype=tl.int32)
            a += BK
            w += BK * PANEL
        sx = tl.load(SX + rows, mask=m_mask, other=0.0)
        sw = tl.load(SW + cols)
        tl.store(
            Y + rows[:, None] * N + cols[None, :],
            (acc.to(tl.float32) * (sx[:, None] * sw[None, :])).to(tl.bfloat16),
            mask=m_mask[:, None],
        )
    else:
        for _ in range(K // BK):
            x = tl.load(a)
            v = tl.load(w)
            acc = tl.dot(x, tl.trans(v), acc, out_dtype=tl.int32)
            a += BK
            w += BK * PANEL
        sx, sw = tl.load(SX + rows), tl.load(SW + cols)
        tl.store(
            Y + rows[:, None] * N + cols[None, :],
            (acc.to(tl.float32) * (sx[:, None] * sw[None, :])).to(tl.bfloat16),
        )


def wqkv_a_fused_qnorm_int8(
    x_q: torch.Tensor,
    x_s: torch.Tensor,
    w: torch.Tensor,
    w_s: torch.Tensor,
    q_norm_w: torch.Tensor,
    eps: float,
) -> Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Fused wqkv_a [M, 5120] x [1792, 5120]^T + split-K reduce + q_norm + per-token INT8 quant + kv split."""
    m, k = x_q.shape
    if m <= 0 or k != 5120 or x_q.dtype != torch.int8 or not x_q.is_contiguous() or q_norm_w.dtype != torch.bfloat16:
        return None
    w_nk = _normalize_nk_weight(w, 1792, 5120)
    if w_nk is None:
        return None
    wp = _get_panel_weight(w_nk, 128, 16)
    if wp is None:
        return None
    bm = 32
    sk = 4
    mask_m = (m % bm) != 0
    partials = torch.empty((sk, m, 1792), dtype=torch.int32, device=x_q.device)
    grid = (triton.cdiv(m, bm) * (1792 // 128), sk)
    _splitk_panel_i32_kernel[grid](
        x_q,
        wp,
        partials,
        m,
        1792,
        5120,
        bm,
        128,
        128,
        sk,
        1,
        16,
        128,
        mask_m,
        num_warps=4,
        num_stages=2,
        matrix_instr_nonkdim=16,
        kpack=2,
        waves_per_eu=2,
    )
    ext = _load_ext()
    xs_c = x_s if x_s.is_contiguous() else x_s.contiguous()
    ws_c = w_s if w_s.is_contiguous() else w_s.contiguous()
    qnw_c = q_norm_w if q_norm_w.is_contiguous() else q_norm_w.contiguous()
    q_lora, q_i8, q_scale, kv = ext.fast_wqkv_reduce_qnorm_quant(
        partials, xs_c, ws_c, qnw_c, float(eps)
    )
    return q_lora, q_i8, q_scale, kv


def wq_b_panel_gemm(
    x_q: torch.Tensor,
    x_s: torch.Tensor,
    w: torch.Tensor,
    w_s: torch.Tensor,
) -> Optional[torch.Tensor]:
    """Prepacked PANEL=256 wq_b GEMM [M, 1280] x [32768, 1280]^T -> [M, 32768] bf16."""
    m, k = x_q.shape
    n = w.shape[0]
    if n % 256 != 0 or k % 128 != 0:
        return None
    wp = _get_panel_weight(w, 256, 16)
    if wp is None:
        return None
    bm = 64
    mask_m = (m % bm) != 0
    y = torch.empty((m, n), dtype=torch.bfloat16, device=x_q.device)
    grid = (triton.cdiv(m, bm) * (n // 256),)
    _panel_gemm_bf16_kernel[grid](
        x_q,
        wp,
        x_s,
        w_s,
        y,
        m,
        n,
        k,
        bm,
        256,
        128,
        1,
        16,
        256,
        mask_m,
        num_warps=8,
        num_stages=2,
        matrix_instr_nonkdim=16,
        kpack=2,
        waves_per_eu=2,
    )
    return y


def wo_b_panel_gemm(
    x_q: torch.Tensor,
    x_s: torch.Tensor,
    w: torch.Tensor,
    w_s: torch.Tensor,
) -> Optional[torch.Tensor]:
    """Prepacked PANEL=256 wo_b GEMM [M, 8192] x [5120, 8192]^T -> [M, 5120] bf16."""
    m, k = x_q.shape
    n = w.shape[0]
    if n % 256 != 0 or k % 128 != 0:
        return None
    wp = _get_panel_weight(w, 256, 16)
    if wp is None:
        return None
    bm = 32
    mask_m = (m % bm) != 0
    y = torch.empty((m, n), dtype=torch.bfloat16, device=x_q.device)
    grid = (triton.cdiv(m, bm) * (n // 256),)
    _panel_gemm_bf16_kernel[grid](
        x_q,
        wp,
        x_s,
        w_s,
        y,
        m,
        n,
        k,
        bm,
        256,
        128,
        1,
        16,
        256,
        mask_m,
        num_warps=8,
        num_stages=2,
        matrix_instr_nonkdim=16,
        kpack=2,
        waves_per_eu=2,
    )
    return y


def fast_q_rope_inplace(
    q: torch.Tensor,
    freqs_cis: torch.Tensor,
    positions: torch.Tensor,
) -> None:
    """In-place GPT-J interleaved RoPE on last 64 dims of q[M, H, 512] bf16."""
    _load_ext().fast_q_rope_inplace(q, freqs_cis, positions)


def fast_woa_scale_quant_8192(
    raw: torch.Tensor,
    xs: torch.Tensor,
    ws: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fused int32 dequant + per-token INT8 quant for wo_a [M, 8, 1024] -> (q[M, 8192], scale[M, 1])."""
    q_out, scale_out = _load_ext().fast_woa_scale_quant_8192(raw, xs, ws)
    return q_out, scale_out


_MAIN_PROJ_W8_CACHE: Dict[Tuple[int, int, Tuple[int, int]], Tuple[torch.Tensor, torch.Tensor]] = {}


def panel_gemm_128(
    x_q: torch.Tensor,
    x_s: torch.Tensor,
    w: torch.Tensor,
    w_s: torch.Tensor,
) -> Optional[torch.Tensor]:
    """Prepacked PANEL=128, BM=32, BN=128, BK=128 INT8 GEMM (for shared_experts gate_up/down & main_proj)."""
    m, k = x_q.shape
    n = w.shape[0]
    if n % 128 != 0 or k % 128 != 0:
        return None
    wp = _get_panel_weight(w, 128, 16)
    if wp is None:
        return None
    bm = 32
    mask_m = (m % bm) != 0
    y = torch.empty((m, n), dtype=torch.bfloat16, device=x_q.device)
    grid = (triton.cdiv(m, bm) * (n // 128),)
    _panel_gemm_bf16_kernel[grid](
        x_q,
        wp,
        x_s,
        w_s,
        y,
        m,
        n,
        k,
        bm,
        128,
        128,
        1,
        16,
        128,
        mask_m,
        num_warps=4,
        num_stages=2,
        matrix_instr_nonkdim=16,
        kpack=2,
        waves_per_eu=2,
    )
    return y


def _get_main_proj_w8(w_bf16: torch.Tensor) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """Quantize BF16 [N, K] main_proj weight once to per-channel INT8 PANEL=128 + FP32 scale."""
    key = (w_bf16.device.index, w_bf16.data_ptr(), (int(w_bf16.shape[0]), int(w_bf16.shape[1])))
    hit = _MAIN_PROJ_W8_CACHE.get(key)
    if hit is not None:
        return hit
    if torch.cuda.is_current_stream_capturing():
        return None
    wf = w_bf16.detach().float()
    amax = wf.abs().amax(dim=-1, keepdim=True).clamp_min(1e-10)
    ws = (amax / 127.0).squeeze(-1).contiguous()  # [N] fp32
    wq = torch.clamp(torch.round(wf * (127.0 / amax)), -127.0, 127.0).to(torch.int8).contiguous()
    n, k = wq.shape
    wp = wq.view(n // 128, 128, k // 16, 16).transpose(1, 2).contiguous().view(n, k)
    _MAIN_PROJ_W8_CACHE[key] = (wp, ws)
    return wp, ws


def main_proj_w8a8(main_hidden: torch.Tensor, w_bf16: torch.Tensor) -> Optional[torch.Tensor]:
    """W8A8 INT8 main_proj [M, 15360] x [5120, 15360]^T -> [M, 5120] bf16 (half HBM traffic vs BF16)."""
    if (
        main_hidden.ndim != 2
        or main_hidden.dtype != torch.bfloat16
        or w_bf16.ndim != 2
        or w_bf16.dtype != torch.bfloat16
        or main_hidden.shape[1] != w_bf16.shape[1]
        or w_bf16.shape[0] % 128 != 0
        or w_bf16.shape[1] % 128 != 0
    ):
        return None
    cached = _get_main_proj_w8(w_bf16)
    if cached is None:
        return None
    wp, ws = cached
    from sglang.kernels.ops.quantization.int8_kernel import per_token_quant_int8

    x_c = main_hidden if main_hidden.is_contiguous() else main_hidden.contiguous()
    xq, xs = per_token_quant_int8(x_c)
    m, k = xq.shape
    n = w_bf16.shape[0]
    bm = 32
    mask_m = (m % bm) != 0
    y = torch.empty((m, n), dtype=torch.bfloat16, device=xq.device)
    grid = (triton.cdiv(m, bm) * (n // 128),)
    _panel_gemm_bf16_kernel[grid](
        xq,
        wp,
        xs,
        ws,
        y,
        m,
        n,
        k,
        bm,
        128,
        128,
        1,
        16,
        128,
        mask_m,
        num_warps=4,
        num_stages=2,
        matrix_instr_nonkdim=16,
        kpack=2,
        waves_per_eu=2,
    )
    return y
