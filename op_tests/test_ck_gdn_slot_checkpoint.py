# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Accuracy, short-batch (T<=256), FP32 checkpoint snapshot, Export=False,
NULL slot 0, input validation, and 50x HIP Graph replay tests for
`aiter.ck_gdn_prefill_slot`."""

from __future__ import annotations

import pytest
import torch

import aiter


def _build_chunk_meta(lengths: list[int], device: torch.device):
    cu = [0]
    chunk_indices = []
    chunk_offsets = [0]
    for seq_idx, length in enumerate(lengths):
        cu.append(cu[-1] + length)
        n_chunks = (length + 63) // 64
        for c in range(n_chunks):
            chunk_indices.append([seq_idx, c])
        chunk_offsets.append(chunk_offsets[-1] + n_chunks)
    return (
        torch.tensor(cu, dtype=torch.int64, device=device),
        torch.tensor(chunk_indices, dtype=torch.int64, device=device),
        torch.tensor(chunk_offsets, dtype=torch.int64, device=device),
    )


def _make_inputs(lengths: list[int], seed: int = 42):
    torch.manual_seed(seed)
    dev = torch.device("cuda")
    total_t = sum(lengths)
    q = torch.randn((total_t, 16, 128), dtype=torch.bfloat16, device=dev) * 0.25
    k = torch.randn((total_t, 16, 128), dtype=torch.bfloat16, device=dev) * 0.25
    v = torch.randn((total_t, 32, 128), dtype=torch.bfloat16, device=dev) * 0.25
    g = -torch.rand((total_t, 32), dtype=torch.float32, device=dev) * 0.5
    beta = torch.rand((total_t, 32), dtype=torch.float32, device=dev) * 0.5
    cu, c_idx, c_off = _build_chunk_meta(lengths, dev)
    return q, k, v, g, beta, cu, c_idx, c_off


def test_ck_gdn_prefill_slot_cold_warm_and_checkpoint():
    dev = torch.device("cuda")
    lengths = [192, 135, 256]
    q, k, v, g, beta, cu, c_idx, c_off = _make_inputs(lengths, seed=101)
    total_t = sum(lengths)
    num_chunks = c_idx.shape[0]

    # Reference via dense ck_gdn_prefill (seq 0 cold, seq 1 warm, seq 2 cold)
    init_dense = torch.zeros((3, 32, 128, 128), dtype=torch.float32, device=dev)
    init_dense[1].normal_(0.0, 0.1)
    ref_out, ref_final = aiter.ck_gdn_prefill(
        q, k, v, g, beta,
        initial_state=init_dense,
        cu_seqlens=cu,
        use_g=True,
        use_exp2=False,
        transpose_state=True,
        output_final_state=True,
    )

    # Prefix-cut reference for checkpoint at offset=128 of seq 0 and offset=64 of seq 2
    ref_cp0_out, ref_cp0_state = aiter.ck_gdn_prefill(
        q[:128], k[:128], v[:128], g[:128], beta[:128],
        use_g=True, use_exp2=False, transpose_state=True, output_final_state=True,
    )
    s2 = cu[2].item()
    ref_cp2_out, ref_cp2_state = aiter.ck_gdn_prefill(
        q[s2 : s2 + 64], k[s2 : s2 + 64], v[s2 : s2 + 64],
        g[s2 : s2 + 64], beta[s2 : s2 + 64],
        use_g=True, use_exp2=False, transpose_state=True, output_final_state=True,
    )

    # Slot pool: slot 0 is NULL (must stay untouched), live slots = [2, 5, 7], cp slots = [3, 0, 8]
    pool = torch.zeros((10, 32, 128, 128), dtype=torch.float32, device=dev)
    pool[0].fill_(123.0)
    pool[5].copy_(init_dense[1])
    state_slots = torch.tensor([2, 5, 7], dtype=torch.int32, device=dev)
    has_history = torch.tensor([False, True, False], dtype=torch.bool, device=dev)
    cp_offsets = torch.tensor([128, 0, 64], dtype=torch.int64, device=dev)
    cp_slots = torch.tensor([3, 0, 8], dtype=torch.int64, device=dev)

    ws = aiter.ck_gdn_prefill_slot_alloc_workspace(total_t, num_chunks, h_v=32, device=dev)
    out = aiter.ck_gdn_prefill_slot(
        q, k, v, g, beta, cu, c_idx, c_off,
        pool, state_slots, has_history,
        checkpoint_offsets=cp_offsets,
        checkpoint_slots=cp_slots,
        workspace=ws,
    )
    torch.cuda.synchronize()

    assert torch.allclose(out.float(), ref_out.float(), atol=2e-2, rtol=2e-2)
    assert torch.allclose(pool[2], ref_final[0], atol=5e-3, rtol=5e-3)
    assert torch.allclose(pool[5], ref_final[1], atol=5e-3, rtol=5e-3)
    assert torch.allclose(pool[7], ref_final[2], atol=5e-3, rtol=5e-3)
    assert torch.allclose(pool[3], ref_cp0_state[0], atol=5e-3, rtol=5e-3)
    assert torch.allclose(pool[8], ref_cp2_state[0], atol=5e-3, rtol=5e-3)
    assert torch.equal(pool[0], torch.full_like(pool[0], 123.0))


def test_ck_gdn_prefill_slot_short_batch_null_slot_and_no_export():
    """Covers T <= 256 (single/multi short sequences), Export=False (checkpoint=None),
    actual NULL slot 0 in state_slots, and scale=0.0 fallback."""
    dev = torch.device("cuda")
    for lengths in ([37], [64, 50], [128]):
        q, k, v, g, beta, cu, c_idx, c_off = _make_inputs(lengths, seed=303 + sum(lengths))
        batch = len(lengths)
        init_dense = torch.zeros((batch, 32, 128, 128), dtype=torch.float32, device=dev)
        ref_out, ref_final = aiter.ck_gdn_prefill(
            q, k, v, g, beta,
            initial_state=init_dense,
            cu_seqlens=cu,
            use_g=True,
            use_exp2=False,
            transpose_state=True,
            output_final_state=True,
        )

        pool = torch.zeros((batch + 2, 32, 128, 128), dtype=torch.float32, device=dev)
        pool[0].fill_(77.0)
        # Put NULL slot 0 on the last sequence (even with has_history=True, must be ignored)
        slots_list = list(range(1, batch)) + [0]
        state_slots = torch.tensor(slots_list, dtype=torch.int32, device=dev)
        has_history = torch.tensor([False] * (batch - 1) + [True], dtype=torch.bool, device=dev)

        out = aiter.ck_gdn_prefill_slot(
            q, k, v, g, beta, cu, c_idx, c_off,
            pool, state_slots, has_history,
            checkpoint_offsets=None,
            checkpoint_slots=None,
            workspace=None,
            scale=0.0,
        )
        torch.cuda.synchronize()

        assert torch.allclose(out.float(), ref_out.float(), atol=2e-2, rtol=2e-2), f"lengths={lengths}"
        for i in range(batch - 1):
            assert torch.allclose(pool[slots_list[i]], ref_final[i], atol=5e-3, rtol=5e-3)
        assert torch.equal(pool[0], torch.full_like(pool[0], 77.0)), "NULL slot 0 modified!"


def test_ck_gdn_prefill_slot_input_validation():
    dev = torch.device("cuda")
    q, k, v, g, beta, cu, c_idx, c_off = _make_inputs([64], seed=404)
    pool = torch.zeros((4, 32, 128, 128), dtype=torch.float32, device=dev)
    state_slots = torch.tensor([1], dtype=torch.int32, device=dev)
    has_history = torch.tensor([False], dtype=torch.bool, device=dev)

    # 1. 1D g must be rejected
    with pytest.raises(RuntimeError, match="2D"):
        aiter.ck_gdn_prefill_slot(
            q, k, v, g.flatten(), beta, cu, c_idx, c_off, pool, state_slots, has_history,
        )

    # 2. Empty tokens must be rejected
    with pytest.raises(RuntimeError, match="tokens > 0"):
        aiter.ck_gdn_prefill_slot(
            q[:0], k[:0], v[:0], g[:0], beta[:0], cu, c_idx, c_off, pool, state_slots, has_history,
        )

    # 3. Only one of checkpoint_offsets / checkpoint_slots provided
    with pytest.raises(RuntimeError, match="checkpoint_offsets and checkpoint_slots"):
        aiter.ck_gdn_prefill_slot(
            q, k, v, g, beta, cu, c_idx, c_off, pool, state_slots, has_history,
            checkpoint_offsets=torch.tensor([0], dtype=torch.int64, device=dev),
        )


def test_ck_gdn_prefill_slot_hip_graph_replay():
    dev = torch.device("cuda")
    lengths = [256, 128]
    q, k, v, g, beta, cu, c_idx, c_off = _make_inputs(lengths, seed=202)
    total_t = sum(lengths)
    num_chunks = c_idx.shape[0]

    pool_eager = torch.zeros((6, 32, 128, 128), dtype=torch.float32, device=dev)
    pool_graph = torch.zeros((6, 32, 128, 128), dtype=torch.float32, device=dev)
    state_slots = torch.tensor([1, 2], dtype=torch.int32, device=dev)
    has_history = torch.tensor([False, False], dtype=torch.bool, device=dev)
    cp_offsets = torch.tensor([128, 64], dtype=torch.int64, device=dev)
    cp_slots = torch.tensor([3, 4], dtype=torch.int64, device=dev)
    ws = aiter.ck_gdn_prefill_slot_alloc_workspace(total_t, num_chunks, h_v=32, device=dev)

    out_eager = aiter.ck_gdn_prefill_slot(
        q, k, v, g, beta, cu, c_idx, c_off,
        pool_eager, state_slots, has_history,
        checkpoint_offsets=cp_offsets, checkpoint_slots=cp_slots, workspace=ws,
    )
    torch.cuda.synchronize()

    cg = torch.cuda.CUDAGraph()
    with torch.cuda.graph(cg):
        out_graph = aiter.ck_gdn_prefill_slot(
            q, k, v, g, beta, cu, c_idx, c_off,
            pool_graph, state_slots, has_history,
            checkpoint_offsets=cp_offsets, checkpoint_slots=cp_slots, workspace=ws,
        )
    for _ in range(50):
        pool_graph.zero_()
        cg.replay()
    torch.cuda.synchronize()

    assert torch.equal(out_eager, out_graph)
    assert torch.equal(pool_eager, pool_graph)


@pytest.mark.parametrize("export", [False, True])
def test_ck_gdn_slot_split_tail_replay(export):
    """Compare the long packed launch with separate guarded launches."""
    dev = torch.device("cuda")
    # The same graph and workspace must also handle changes to the split.
    shapes = ([63, 64, 3969], [1, 64, 4031])
    data = _make_inputs(shapes[0], seed=1217)
    pool = torch.randn(7, 32, 128, 128, device=dev) * 0.1
    initial = pool.clone()
    slots = torch.tensor([0, 2, 3], dtype=torch.int32, device=dev)
    hot = torch.tensor([True, True, False], device=dev)
    cuts = torch.tensor([0, 0, 3968], device=dev) if export else None
    dest = torch.tensor([4, 5, 6], device=dev) if export else None
    args = (*data, pool, slots, hot, cuts, dest)
    aiter.ck_gdn_prefill_slot(*args)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = aiter.ck_gdn_prefill_slot(*args)
    for lengths in shapes:
        for dst, src in zip(data[5:], _build_chunk_meta(lengths, dev)):
            dst.copy_(src)
        if export:
            cuts[2] = (lengths[2] - 1) // 64 * 64
        pool.copy_(initial)
        graph.replay()
        expected = initial.clone()
        start = 0
        for i, n in enumerate(lengths):
            ref = aiter.ck_gdn_prefill_slot(
                *(x[start : start + n] for x in data[:5]),
                *_build_chunk_meta([n], dev),
                expected,
                slots[i : i + 1],
                hot[i : i + 1],
                cuts[i : i + 1] if export else None,
                dest[i : i + 1] if export else None,
            )
            assert torch.equal(out[start : start + n], ref)
            start += n
        assert torch.equal(pool, expected)


@pytest.mark.parametrize("export", [False, True])
def test_ck_gdn_slot_empty_row_replay(export):
    """A packed batch may have a live, cold row with no chunks on replay."""
    dev = torch.device("cuda")
    data = _make_inputs([4032, 64])
    pool = torch.full((4, 32, 128, 128), 7.0, device=dev)
    slots = torch.tensor([1, 2], dtype=torch.int32, device=dev)
    history = torch.zeros(2, dtype=torch.bool, device=dev)
    cuts = torch.tensor([64, 0], device=dev) if export else None
    dest = torch.tensor([3, 0], device=dev) if export else None
    args = (*data, pool, slots, history, cuts, dest)
    aiter.ck_gdn_prefill_slot(*args)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        aiter.ck_gdn_prefill_slot(*args)

    # Both batches have 64 chunks. Only the per-request boundaries change.
    for dst, src in zip(data[5:], _build_chunk_meta([4096, 0], dev)):
        dst.copy_(src)
    for slot, warm, expected in ((2, False, 0), (2, True, 7), (0, False, 7)):
        slots[1] = slot
        history[1] = warm
        for replay in (False, True):
            pool.fill_(7)
            if replay:
                graph.replay()
            else:
                aiter.ck_gdn_prefill_slot(*args)
            assert torch.all(pool[2] == expected)
            assert torch.all(pool[0] == 7)


@pytest.mark.parametrize("slot", [0, 1])
def test_ck_gdn_aligned_single_slot(slot):
    """The single packed request has no tail, including a NULL slot."""
    data = _make_inputs([4096])
    pool = torch.randn(3, 32, 128, 128, device="cuda") * 0.1
    expected = pool.clone()
    slots = torch.tensor([slot], dtype=torch.int32, device="cuda")
    hot = torch.tensor([False], device="cuda")
    out = aiter.ck_gdn_prefill_slot(*data, pool, slots, hot)
    # A valid cold slot initialized to zero and a NULL slot have the same
    # input state. Two short guarded calls provide an independent reference.
    refs = []
    for start in (0, 2048):
        refs.append(aiter.ck_gdn_prefill_slot(
            *(t[start:start + 2048] for t in data[:5]),
            *_build_chunk_meta([2048], torch.device("cuda")), expected,
            torch.ones_like(slots), torch.full_like(hot, bool(start)),
        ))
    assert torch.equal(out, torch.cat(refs))
    assert torch.equal(pool[0], expected[0])
    if slot:
        assert torch.equal(pool[1], expected[1])


@pytest.mark.parametrize("slot", [0, 1])
@pytest.mark.parametrize("export", [False, True])
def test_ck_gdn_slot_padded_replay(slot, export):
    """A 64-chunk graph must honor the device length on every replay."""
    dev = torch.device("cuda")
    data = _make_inputs([4096])
    pool = torch.randn(3, 32, 128, 128, device=dev) * 0.1
    initial = pool.clone()
    slots = torch.tensor([slot], dtype=torch.int32, device=dev)
    hot = torch.tensor([True], device=dev)
    cuts = torch.tensor([4032], device=dev) if export else None
    dest = torch.tensor([2], device=dev) if export else None
    ws = aiter.ck_gdn_prefill_slot_alloc_workspace(4096, 64, device=dev)
    args = (*data, pool, slots, hot, cuts, dest, ws)
    aiter.ck_gdn_prefill_slot(*args)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = aiter.ck_gdn_prefill_slot(*args)

    for length in (4096, 4095, 4033, 4095):
        data[5][1] = length
        pool.copy_(initial)
        ws.zero_()
        graph.replay()
        # The shorter references use the original guarded scan. Only the
        # valid prefix is defined, including for a read-only NULL slot.
        expected = initial.clone()
        ref = aiter.ck_gdn_prefill_slot(
            *(t[:length] for t in data[:5]),
            *_build_chunk_meta([length], dev),
            expected, slots, hot, cuts, dest,
        )
        assert torch.equal(out[:length], ref)
        assert torch.equal(pool, expected)
        if slot == 0:
            assert torch.equal(pool, initial)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
