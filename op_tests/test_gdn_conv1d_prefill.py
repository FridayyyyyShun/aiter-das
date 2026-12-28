# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.

from itertools import accumulate

import pytest
import torch

import aiter


pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or not getattr(torch.cuda.get_device_properties(0), "gcnArchName", "").startswith("gfx936"),
    reason="GDN Conv1d prefill requires gfx936",
)


@pytest.mark.parametrize("lengths", [[1, 2, 3, 63, 64, 65], [65] * 8, [1280], [96, 8800, 1344]])
def test_gdn_conv1d_prefill(lengths):
    torch.manual_seed(1217)
    batch, tokens = len(lengths), sum(lengths)

    def bf(*shape):
        return torch.randn(shape, device="cuda", dtype=torch.bfloat16) * 0.25

    x = bf(tokens, 8200)[:, :8192]
    w = bf(8192, 4)
    bias = bf(8192) if batch > 1 else None
    initial = bf(batch + 1, 8192, 3)
    state = initial.clone()
    slots = torch.arange(batch, 0, -1, dtype=torch.int32, device="cuda")
    offsets = torch.tensor([0, *accumulate(lengths)], dtype=torch.int32, device="cuda")
    hot = [i % 2 == 0 for i in range(batch)]
    history = torch.tensor(hot, device="cuda")
    pool = initial.clone()
    outputs = []
    for i, seq in enumerate(x.split(lengths)):
        old = initial[batch - i].T if hot[i] else seq.new_zeros(3, 8192)
        joined = torch.cat((old, seq))
        pool[batch - i].copy_(joined[-3:].T)
        acc = torch.zeros_like(seq, dtype=torch.float32)
        if bias is not None:
            acc += bias
        for j in range(4):
            acc += (joined[j : j + len(seq)] * w[:, j]).float()
        outputs.append((acc / (1 + torch.exp2(-1.4426950408889634 * acc))).bfloat16())
    expected = torch.cat(outputs).split([2048, 2048, 4096], dim=1)

    for ctas in (0, 6, 20):
        args = (x, w, state, offsets, slots, history, bias, max(lengths), ctas)
        aiter.gdn_conv1d_prefill(*args)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = aiter.gdn_conv1d_prefill(*args)
        for _ in range(50):
            state.copy_(initial)
            graph.replay()
        assert torch.equal(state, pool)
        for actual, ref in zip(out, expected):
            assert actual.is_contiguous()
            assert torch.equal(actual.flatten(1), ref)


def test_gdn_conv1d_prefill_replay_with_longer_sequence():
    x = torch.randn(128, 8192, device="cuda", dtype=torch.bfloat16)
    w = torch.ones(8192, 4, device="cuda", dtype=x.dtype)
    state = x.new_zeros(3, 8192, 3)
    slots = torch.tensor([1, 2], device="cuda", dtype=torch.int32)
    offsets = torch.tensor([0, 64, 128], device="cuda", dtype=torch.int32)
    history = torch.zeros(2, device="cuda", dtype=torch.bool)
    args = (x, w, state, offsets, slots, history)
    aiter.gdn_conv1d_prefill(*args)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = aiter.gdn_conv1d_prefill(*args, max_seqlen=64)
    offsets[1] = 1
    graph.replay()
    expected = aiter.gdn_conv1d_prefill(*args, max_seqlen=127)
    assert all(torch.equal(a, b) for a, b in zip(out, expected))
    with pytest.raises(RuntimeError, match="ctas_per_cu"):
        aiter.gdn_conv1d_prefill(*args, ctas_per_cu=10)


@pytest.mark.parametrize("lengths", [[65] * 8, [512], [1280], [4097], [96, 8800, 1344]])
def test_mixed_prefill_padded_history(lengths):
    tokens, batch = sum(lengths), len(lengths)
    opts = dict(device="cuda", dtype=torch.bfloat16)
    x = torch.randn(tokens, 8200, **opts)[:, :8192]
    w = torch.randn(8192, 4, **opts)
    offsets = torch.tensor([0, *accumulate(lengths)], device="cuda", dtype=torch.int32)
    slots = torch.arange(1, 2 * batch, device="cuda", dtype=torch.int32)[::2]
    history = torch.arange(batch, device="cuda") % 2 == 0
    pool = torch.randn(2 * batch, 6, 8192, **opts).transpose(1, 2)
    initial = pool.clone()
    args = (x, w, pool, offsets, slots, history)
    ref = aiter.gdn_conv1d_prefill(*args, max_seqlen=max(lengths))
    expected = pool.clone()
    pool.copy_(initial)
    out = aiter.gdn_conv1d_prefill_mixed(*args, max_seqlen=max(lengths))
    assert out.is_contiguous()
    assert torch.equal(out, torch.cat([part.flatten(1) for part in ref], dim=1))
    assert torch.equal(pool, expected)
    assert torch.equal(pool[:, :, 3:], initial[:, :, 3:])
