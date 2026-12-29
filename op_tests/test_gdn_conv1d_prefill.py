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


@pytest.mark.parametrize("mixed", [False, True])
def test_gdn_conv1d_prefill_replay_with_longer_sequence(mixed):
    fn = aiter.gdn_conv1d_prefill_mixed if mixed else aiter.gdn_conv1d_prefill
    x = torch.randn(512, 8192, device="cuda", dtype=torch.bfloat16)
    w = torch.ones(8192, 4, device="cuda", dtype=x.dtype)
    state = x.new_zeros(9, 8192, 3)
    slots = torch.arange(1, 9, device=x.device, dtype=torch.int32)
    offsets = torch.arange(0, 513, 64, device=x.device, dtype=torch.int32)
    history = torch.zeros(8, device=x.device, dtype=torch.bool)
    args = (x, w, state, offsets, slots, history)
    fn(*args, max_seqlen=64)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = fn(*args, max_seqlen=64)
    offsets[1:-1].copy_(slots[:-1])
    graph.replay()
    expected_state = torch.zeros_like(state)
    expected = fn(x, w, expected_state, offsets, slots, history, max_seqlen=505, ctas_per_cu=20)
    assert torch.equal(state, expected_state)
    if mixed:
        assert torch.equal(out, expected)
    else:
        assert all(torch.equal(a, b) for a, b in zip(out, expected))
    with pytest.raises(RuntimeError, match="ctas_per_cu"):
        aiter.gdn_conv1d_prefill(*args, ctas_per_cu=10)


@pytest.mark.parametrize(
    "lengths",
    [
        [65] * 8, [97] * 8, [128] * 8, [512], [1279], [1280], [1281], [2047], [2048], [2049],
        [2048] * 4, [4097], [4095, 4097], [8575], [8577], [10239],
        [96, 8799, 1345], [96, 8800, 1344],
    ],
)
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
    ref = aiter.gdn_conv1d_prefill(*args, max_seqlen=max(lengths), ctas_per_cu=6)
    expected = pool.clone()
    pool.copy_(initial)
    split = aiter.gdn_conv1d_prefill(*args, max_seqlen=max(lengths))
    assert all(torch.equal(x, y) for x, y in zip(ref, split))
    assert torch.equal(pool, expected)
    pool.copy_(initial)
    out = aiter.gdn_conv1d_prefill_mixed(*args, max_seqlen=max(lengths))
    assert out.is_contiguous()
    assert torch.equal(out, torch.cat([part.flatten(1) for part in ref], dim=1))
    assert torch.equal(pool, expected)
    assert torch.equal(pool[:, :, 3:], initial[:, :, 3:])


@pytest.mark.parametrize("mixed", [False, True])
def test_prefill_compile_and_null_slot(mixed):
    from torch._subclasses.fake_tensor import FakeTensorMode

    fn = aiter.gdn_conv1d_prefill_mixed if mixed else aiter.gdn_conv1d_prefill
    x = torch.randn(65, 8200, device="cuda", dtype=torch.bfloat16)[:, :8192]
    w = x.new_ones(8192, 4)
    initial = x.new_full((3, 8192, 3), 0.5)
    offsets = torch.tensor([0, 2, 65], device=x.device, dtype=torch.int32)
    slots = torch.tensor([0, 2], device=x.device, dtype=torch.int32)
    history = torch.ones(2, device=x.device, dtype=torch.bool)
    args = (x, w, initial.clone(), offsets, slots, history)
    with FakeTensorMode() as mode:
        fake = fn(*(mode.from_tensor(t) for t in args))
        shapes = [(65, 8192)] if mixed else [(65, 16, 128), (65, 16, 128), (65, 32, 128)]
        tensors = [fake] if mixed else fake
        assert [tuple(t.shape) for t in tensors] == shapes
        assert all(t.is_contiguous() and t.dtype == x.dtype for t in tensors)

    expected = initial.clone()
    ref = fn(x[2:], w, expected, offsets[1:] - 2, slots[1:], history[1:])
    out = torch.compile(fn, backend="eager", fullgraph=True)(*args)
    for actual, target in ([(out, ref)] if mixed else zip(out, ref)):
        # Slot zero has no defined output and must not modify the cache.
        assert torch.equal(actual[2:], target)
    assert torch.equal(args[2], expected)
    assert torch.equal(args[2][0], initial[0])


@pytest.mark.parametrize("mixed", [False, True])
def test_prefill_aot_inference_weight(mixed):
    """AOT must only copy back state, never inference-mode weights or bias."""
    fn = aiter.gdn_conv1d_prefill_mixed if mixed else aiter.gdn_conv1d_prefill
    x = torch.randn(65, 8192, device="cuda", dtype=torch.bfloat16)
    with torch.inference_mode():
        weight = x.new_ones(8192, 4)
        bias = x.new_ones(8192)
    state = x.new_zeros(2, 8192, 3)
    expected = state.clone()
    offsets = torch.tensor([0, 65], device=x.device, dtype=torch.int32)
    slots = torch.tensor([1], device=x.device, dtype=torch.int32)
    history = torch.tensor([False], device=x.device)
    args = (offsets, slots, history, bias)
    ref = fn(x, weight, expected, *args)
    out = torch.compile(fn, backend="aot_eager", fullgraph=True)(x, weight, state, *args)
    torch.testing.assert_close(out, ref, rtol=0, atol=0)
    assert torch.equal(state, expected)


@pytest.mark.parametrize("mixed", [False, True])
@pytest.mark.parametrize("compiled", [False, True])
def test_prefill_state_overlap(mixed, compiled):
    fn = aiter.gdn_conv1d_prefill_mixed if mixed else aiter.gdn_conv1d_prefill
    run = torch.compile(fn, backend="aot_eager", fullgraph=True) if compiled else fn
    # Each slot has one unused row of padding. x may occupy these gaps.
    buf = torch.randn(2, 4, 8192, device="cuda", dtype=torch.bfloat16)
    state = buf[:, :3].transpose(1, 2)
    x = buf[:, 3]
    weight = x.new_ones(8192, 4)
    offsets = torch.tensor([0, 2], device=x.device, dtype=torch.int32)
    slots = torch.tensor([1], device=x.device, dtype=torch.int32)
    history = torch.tensor([True], device=x.device)
    args = (offsets, slots, history)
    expected = state.clone()
    ref = fn(x.clone(), weight, expected, *args)
    original_x = x.clone()
    out = run(x, weight, state, *args)
    torch.testing.assert_close(out, ref, rtol=0, atol=0)
    assert torch.equal(state, expected)
    assert torch.equal(x, original_x)

    # The first row fits in the gap but the next overlaps the live slot.
    before = buf.clone()
    with pytest.raises(RuntimeError, match="state must not overlap x"):
        run(buf.view(-1, 8192)[3:5], weight, state, *args)
    # Same shape and strides as the legal view, but inside each slot.
    with pytest.raises(RuntimeError, match="state must not overlap x"):
        run(buf[:, 2], weight, state, *args)
    with pytest.raises(RuntimeError, match="state must not overlap weight"):
        run(x, buf[1].view(8192, 4), state, *args)
    with pytest.raises(RuntimeError, match="state must not overlap bias"):
        run(x, weight, state, *args, bias=buf[1, 0])
    assert torch.equal(buf, before)
