# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""BW1100 (gfx938) regression for incorrect comb_mix at odd M below 128."""

import math
from unittest.mock import Mock

import pytest
import torch

import aiter
from aiter.ops import mhc


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a GPU")


def _big_fuse_ref(mul, sqrsum, scale, base, residual, eps, post_mult, repeat):
    m, hc_mult, hidden = residual.shape
    inv_rms = (sqrsum.sum(0) / (hc_mult * hidden) + eps).rsqrt()
    mixes = mul.sum(0) * inv_rms[:, None]
    sizes = [hc_mult, hc_mult, hc_mult**2]
    pre, post, comb = mixes.split(sizes, dim=-1)
    pre_bias, post_bias, comb_bias = base.split(sizes)
    pre = (pre * scale[0] + pre_bias).sigmoid() + eps
    post = (post * scale[1] + post_bias).sigmoid() * post_mult
    comb = (comb * scale[2] + comb_bias).view(m, hc_mult, hc_mult)

    comb = comb.softmax(-1) + eps
    comb = comb / (comb.sum(-2, keepdim=True) + eps)
    for _ in range(repeat - 1):
        comb = comb / (comb.sum(-1, keepdim=True) + eps)
        comb = comb / (comb.sum(-2, keepdim=True) + eps)

    layer_input = (residual.float() * pre.unsqueeze(-1)).sum(1).bfloat16()
    return post.unsqueeze(-1), comb, layer_input


@pytest.fixture(scope="module", params=range(1, 133), ids="M={}".format)
def fixed_stage1(request):
    """Share one set of split-K partials and reference outputs across both modes."""
    m = request.param
    hc_mult, hidden, splits = 4, 4096, 32
    channels = hc_mult * (2 + hc_mult)
    eps, post_mult, repeat = 1e-6, 2.0, 20
    gen = torch.Generator(device="cuda").manual_seed(731 + m)

    def randn(*shape):
        return torch.randn(*shape, generator=gen, device="cuda", dtype=torch.float32)

    # Compute stage 1 once in PyTorch. Both paths consume the same FP32 partials.
    residual = randn(m, hc_mult, hidden).bfloat16()
    weight = randn(channels, hc_mult * hidden) * 0.02
    x = residual.float().view(m, splits, -1).transpose(0, 1)
    w = weight.view(channels, splits, -1).permute(1, 2, 0)
    mul = torch.bmm(x, w)
    sqrsum = x.square().sum(-1).contiguous()
    scale = torch.tensor([0.125, 0.25, 0.5], device="cuda", dtype=torch.float32)
    base = randn(channels) * 0.1
    expected = _big_fuse_ref(mul, sqrsum, scale, base, residual, eps, post_mult, repeat)
    args = residual, weight, scale, base, eps, eps, eps, post_mult, repeat
    return args, mul, sqrsum, expected


@pytest.fixture(scope="module")
def comb_errors():
    """Include failing cases in the per-mode summary (pytest -s)."""
    errors = {}
    yield errors
    for mode, cases in errors.items():
        # A non-finite result must not be hidden by a finite maximum.
        worst_m = max(cases, key=lambda m: (not math.isfinite(cases[m]), cases[m]))
        print(
            f"\n{mode}: {len(cases)} cases, comb_mix max_abs_error="
            f"{cases[worst_m]:.8g} at M={worst_m}"
        )


@pytest.mark.parametrize("mode", ["default", "tlstyle"])
def test_mhc_pre_big_fuse_small_m(fixed_stage1, mode, monkeypatch, comb_errors):
    args, mul, sqrsum, expected = fixed_stage1
    splits, m = sqrsum.shape

    # Keep mhc_pre's padded layout and real stage-2 dispatch, including M > 128.
    def copy_stage1(out, sq, *_):
        out.copy_(mul)
        sq.copy_(sqrsum)

    monkeypatch.setattr(mhc, "mhc_pre_gemm_sqrsum", copy_stage1)
    monkeypatch.setattr(mhc, "mhc_pre_gemm_sqrsum_stage1_m128", copy_stage1)
    monkeypatch.setenv("AITER_MHC_PRE_SPLITK", str(splits))
    for name in ("STAGE1", "TILE_K", "REDUCE_SPLITK", "BIG_FUSE_KERNEL"):
        monkeypatch.delenv(f"AITER_MHC_PRE_{name}", raising=False)
    if mode == "default":
        monkeypatch.delenv("AITER_MHC_PRE_KERNEL", raising=False)
    else:
        monkeypatch.setenv("AITER_MHC_PRE_KERNEL", "tlstyle")
    tlstyle = Mock(wraps=mhc.mhc_pre_big_fuse_tlstyle)
    monkeypatch.setattr(mhc, "mhc_pre_big_fuse_tlstyle", tlstyle)

    # Repeat identical inputs to catch intermittent comb_mix corruption at M=1.
    runs = [aiter.mhc_pre(*args) for _ in range(3)]
    diff = (torch.stack([outputs[1] for outputs in runs]) - expected[1]).abs()
    comb_errors.setdefault(mode, {})[m] = diff.amax().item()
    if mode == "tlstyle":
        assert tlstyle.call_count == len(runs)

    for run, outputs in enumerate(runs):
        for name, actual, ref in zip(
            ("post_mix", "comb_mix", "layer_input"), outputs, expected
        ):
            rtol, atol = (1e-2, 2e-3) if name == "layer_input" else (1e-5, 1e-6)
            torch.testing.assert_close(
                actual,
                ref,
                rtol=rtol,
                atol=atol,
                msg=lambda msg: f"{mode}, M={m}, run={run}, {name}\n{msg}",
            )
