# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Compare GDN prefill schedules on one idle gfx936 using paired HIP graphs."""

import argparse
import importlib.util
from itertools import accumulate
from statistics import median

import torch

import aiter


def capture(fn):
    fn()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        output = fn()
    return graph, output


def compare(case, a, b):
    def time_us(graph):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(10):
            graph.replay()
        end.record()
        end.synchronize()
        return start.elapsed_time(end) * 100

    for _ in range(5):
        a.replay()
        b.replay()
    samples = []
    for _ in range(7):
        a1, b1, b2, a2 = (time_us(g) for g in (a, b, b, a))
        samples.append(((a1 + a2) / 2, (b1 + b2) / 2))
    baseline, candidate = zip(*samples)
    ratio = median(x / y for x, y in samples)
    print(f"{case:<38} {median(baseline):9.2f} {median(candidate):9.2f} {ratio:8.4f}")


def bf(*shape):
    return torch.randn(shape, device="cuda", dtype=torch.bfloat16) * 0.125


def load_baseline(name, path):
    spec = importlib.util.spec_from_file_location(f"baseline.{name}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def bench_conv(lengths, base=None):
    batch, tokens = len(lengths), sum(lengths)
    x, weight = bf(tokens, 8192), bf(8192, 4)
    slots = torch.arange(1, batch + 1, device="cuda", dtype=torch.int32)
    offsets = torch.tensor([0, *accumulate(lengths)], device="cuda", dtype=torch.int32)
    history = torch.zeros(batch, device="cuda", dtype=torch.bool)
    initial = bf(batch + 1, 8192, 3)

    def build(mixed, baseline):
        pool = initial.clone()
        args = (x, weight, pool, offsets, slots, history)
        if baseline and base is not None:
            graph, flat = capture(
                lambda: base.gdn_conv1d_prefill(*args, None, max(lengths), 0, mixed)
            )
            chunks = (flat,) if mixed else flat.split((tokens * 2048, tokens * 2048, tokens * 4096))
        else:
            fn = aiter.gdn_conv1d_prefill_mixed if mixed else aiter.gdn_conv1d_prefill
            ctas = (20 if mixed else 6) if baseline else 0
            graph, out = capture(lambda: fn(*args, max_seqlen=max(lengths), ctas_per_cu=ctas))
            chunks = (out,) if mixed else out
        return graph, tuple(t.view(-1) for t in chunks), pool

    for mixed in (False, True):
        a, ref, pool_a = build(mixed, True)
        b, out, pool_b = build(mixed, False)
        # The warmup already populated the final state. Reset before checking
        # replay, then time cold requests (history is false) without copies.
        pool_a.copy_(initial)
        pool_b.copy_(initial)
        a.replay()
        b.replay()
        assert torch.equal(pool_a, pool_b)
        assert len(ref) == len(out) and all(torch.equal(r, o) for r, o in zip(ref, out))
        label = "mixed" if mixed else "split"
        reference = "prior" if base is not None else (20 if mixed else 6)
        compare(f"{label} {reference}/auto {lengths}", a, b)


def bench_slot(base, lengths, export):
    batch, tokens = len(lengths), sum(lengths)
    counts = [(n + 63) // 64 for n in lengths]
    idx = [[i, j] for i, count in enumerate(counts) for j in range(count)]

    def ids(values):
        return torch.tensor(values, device="cuda", dtype=torch.long)

    data = (
        bf(tokens, 16, 128), bf(tokens, 16, 128), bf(tokens, 32, 128),
        -torch.rand(tokens, 32, device="cuda") * 0.3,
        torch.rand(tokens, 32, device="cuda") * 0.4,
        ids([0, *accumulate(lengths)]), ids(idx), ids([0, *accumulate(counts)]),
    )
    slots = torch.arange(1, batch + 1, device="cuda", dtype=torch.int32)
    history = torch.zeros(batch, device="cuda", dtype=torch.bool)
    cuts = ids([(n - 1) // 64 * 64 for n in lengths]) if export else None
    dest = ids(list(range(batch + 1, 2 * batch + 1))) if export else None

    def build(module):
        pool = torch.zeros(2 * batch + 1, 32, 128, 128, device="cuda")
        size = module.ck_gdn_prefill_slot_workspace_bytes(tokens, len(idx), 32)
        ws = torch.empty(size, dtype=torch.uint8, device="cuda")
        g, out = capture(
            lambda: module.ck_gdn_prefill_slot(*data, pool, slots, history, cuts, dest, ws)
        )
        return g, out, pool, ws

    a, ref, pool_a, ws_a = build(base)
    b, out, pool_b, ws_b = build(aiter)
    a.replay()
    b.replay()
    assert torch.equal(out, ref) and torch.equal(pool_a, pool_b)
    compare(f"slot {lengths} cp={export}", a, b)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", help="Path to main's module_gdn_ck.so for Slot A/B")
    parser.add_argument(
        "--conv-baseline", help="Previous module_gdn_conv1d_prefill.so (default: fixed CTA schedules)"
    )
    args = parser.parse_args()
    torch.manual_seed(1217)
    print(f"{'case':<38} {'base_us':>9} {'new_us':>9} {'speedup':>8}")
    with torch.cuda.stream(torch.cuda.Stream()):
        if args.baseline:
            base = load_baseline("module_gdn_ck", args.baseline)
            for lengths in ([257], [4095], [4096], [4097], [8576], [10240], [6145, 4095],
                            [96, 8800, 1344], [1024] * 4, [10241]):
                for export in (False, True):
                    bench_slot(base, lengths, export)
        conv_base = (
            load_baseline("module_gdn_conv1d_prefill", args.conv_baseline)
            if args.conv_baseline else None
        )
        for lengths in (
            [65] * 8, [97] * 8, [128] * 8, [1279], [1280], [1281], [2047], [2048], [2049], [2048] * 4,
            [8575], [8576], [8577], [10239], [10240], [4095, 4097], [4096, 4096],
            [6144, 4096], [6145, 4095], [96, 8799, 1345], [96, 8800, 1344],
        ):
            bench_conv(lengths, conv_base)
