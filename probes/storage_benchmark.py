# SPDX-License-Identifier: Apache-2.0
"""Single-HCU storage microbenchmarks and a repeated Batch refill workload."""

import argparse
import json
import statistics
import time
from pathlib import Path

import torch
from nvalchemi.data import AtomicData, Batch, storage_backend
from nvalchemi.data.storage_backend import storage_kernel


def measure(fn, samples, prepare):
    def timed():
        prepare()
        torch.cuda.synchronize()
        start = time.perf_counter_ns()
        fn()
        torch.cuda.synchronize()
        return (time.perf_counter_ns() - start) / 1000

    cold = timed()
    for _ in range(5):
        prepare()
        fn()
    torch.cuda.synchronize()
    times = [timed() for _ in range(samples)]
    prepare()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    before = torch.cuda.memory_allocated()
    fn()
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - before
    # Count runtime calls separately to keep instrumentation out of the timing.
    prepare()
    torch.cuda.synchronize()
    with torch.profiler.profile(
        activities=[
            torch.profiler.ProfilerActivity.CPU,
            torch.profiler.ProfilerActivity.CUDA,
        ]
    ) as prof:
        fn()
    events = prof.events()
    kernels = [
        e
        for e in events
        if e.device_type == torch.autograd.DeviceType.CUDA
        and not e.name.startswith(("Memcpy", "Memset"))
    ]
    syncs = [
        e.name
        for e in events
        if "StreamSynchronize" in e.name or "DeviceSynchronize" in e.name
    ]
    return {
        "first_us": cold,
        "warm_us": statistics.median(times),
        "samples_us": times,
        "peak_bytes": peak,
        "kernels": len(kernels),
        "syncs": syncs,
    }


def cases(lengths, holes, dtype):
    n = len(lengths)
    ptr = torch.tensor([0, *lengths], dtype=torch.int32, device="cuda").cumsum(
        0, dtype=torch.int32
    )
    rows = sum(lengths)
    src = torch.randn(rows, 3, dtype=dtype, device="cuda")
    dest = torch.zeros_like(src)
    quota = round(n * holes / 100)
    mask = (torch.arange(n, device="cuda") * 37) % n < quota
    ids = mask.nonzero().flatten()
    selected = sum(v for i, v in enumerate(lengths) if (i * 37) % n < quota)
    dp = torch.zeros_like(ptr)
    dp[1 : len(ids) + 1] = (ptr[ids + 1] - ptr[ids]).cumsum(0, dtype=torch.int32)
    copied = torch.zeros_like(mask)
    occupied = torch.zeros_like(mask)
    edges = torch.zeros((rows, 2), dtype=torch.int32, device="cuda")
    system = src[:n]
    field_bytes = src.element_size() * 3
    yield "expand_segments", (ids, ptr), selected * 8
    yield (
        "put_masked_segmented",
        (src, ptr, mask, dest, dp, 0, copied),
        selected * field_bytes * 2,
    )
    yield "defrag_segmented", (src, ptr, mask), (rows - selected) * field_bytes * 2
    yield "shift_put_segments", (edges, ptr, ptr, dp, dp, mask, 0, rows), selected * 16
    yield "compute_put_fit_mask_per_system", (mask, occupied, copied), 2 * n
    yield (
        "put_masked_per_system",
        (system, mask, dest[:n], occupied, copied),
        len(ids) * field_bytes * 2,
    )
    yield "defrag_per_system", (system, mask), (n - len(ids)) * field_bytes * 2


def refill(samples):
    data = [
        AtomicData(
            positions=torch.full((8 + i % 9, 3), float(i)),
            atomic_numbers=torch.ones(8 + i % 9, dtype=torch.long),
        )
        for i in range(128)
    ]
    source = Batch.from_data_list(data, device="cuda")

    def cycle():
        dest = Batch.empty(
            num_systems=128,
            num_nodes=sum(d.num_nodes for d in data),
            num_edges=0,
            template=source,
            device="cuda",
        )
        dest.put(source, torch.ones(128, dtype=torch.bool, device="cuda"))
        for _ in range(8):
            dest.defrag(torch.arange(128, device="cuda") >= 96)
            dest.put(source, torch.arange(128, device="cuda") >= 96)
        return dest

    result = cycle()
    torch.testing.assert_close(result.positions, source.positions, rtol=0, atol=0)
    # Caller-stream intervals include host gaps within each executor.
    from unittest.mock import patch

    from nvalchemi.data import batch, level_storage

    intervals = []

    def tracked(name):
        fn = storage_kernel(name)

        def call(*args):
            start, end = (
                torch.cuda.Event(enable_timing=True),
                torch.cuda.Event(enable_timing=True),
            )
            start.record()
            value = fn(*args)
            end.record()
            intervals.append((name, start, end))
            return value

        return call

    result = measure_cycle(cycle, samples)
    with (
        patch.object(batch, "storage_kernel", tracked),
        patch.object(level_storage, "storage_kernel", tracked),
    ):
        start, end = (
            torch.cuda.Event(enable_timing=True),
            torch.cuda.Event(enable_timing=True),
        )
        start.record()
        cycle()
        end.record()
        end.synchronize()
    result["instrumented_ms"] = start.elapsed_time(end)
    result["entry_ms"] = {
        key: sum(a.elapsed_time(b) for name, a, b in intervals if name == key)
        for key in sorted({x[0] for x in intervals})
    }
    return result


def measure_cycle(fn, samples):
    times = []
    for _ in range(samples):
        torch.cuda.synchronize()
        start = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        times.append((time.perf_counter() - start) * 1000)
    return {"wall_ms": statistics.median(times), "samples_ms": times}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", default="torch_reference")
    parser.add_argument("--samples", default=15, type=int)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--validate-only", action="store_true",
        help="compare all return values and mutated inputs with the device Torch executor",
    )
    args = parser.parse_args()
    if args.samples < 1:
        parser.error("--samples must be positive")
    if not torch.version.hip or torch.cuda.device_count() != 1:
        parser.error("requires one visible HIP device")
    torch.manual_seed(21)
    with storage_backend(args.backend) as actual:
        result = {
            "device": torch.cuda.get_device_name(),
            "torch": torch.__version__,
            "arch": torch.cuda.get_device_properties(0).gcnArchName,
            "implementation": actual.implementation_id,
            "measurements": [],
        }
        for label, lengths, dtype in [
            ("small", [16] * 4096, torch.float32),
            ("mixed", [(i * 73) % 257 for i in range(1024)], torch.float64),
            ("large", [65536] * 8, torch.float32),
        ]:
            for holes in (10, 50, 90):
                for name, inputs, size in cases(lengths, holes, dtype):
                    fn = storage_kernel(name)
                    if args.validate_only:
                        expected_inputs = tuple(
                            arg.clone() if isinstance(arg, torch.Tensor) else arg
                            for arg in inputs
                        )
                        # Keep the shared case generator pristine. Compaction mutates
                        # the source pointer needed by the following edge-shift case.
                        actual_inputs = tuple(
                            arg.clone() if isinstance(arg, torch.Tensor) else arg
                            for arg in inputs
                        )
                        with storage_backend("torch_reference"):
                            expected = storage_kernel(name)(*expected_inputs)
                        actual = fn(*actual_inputs)
                        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                        torch.testing.assert_close(actual_inputs, expected_inputs, rtol=0, atol=0)
                        result["measurements"].append(
                            {"case": label, "op": name, "target_percent": holes, "exact": True}
                        )
                        continue

                    reset = {
                        "defrag_segmented": (0, 1),
                        "defrag_per_system": (0, 1),
                        "put_masked_per_system": (3,),
                    }.get(name, ())
                    backups = [(inputs[i], inputs[i].clone()) for i in reset]

                    def prepare(backups=backups):
                        for dst, original in backups:
                            dst.copy_(original)

                    timing = measure(
                        lambda fn=fn, inputs=inputs: fn(*inputs), args.samples, prepare
                    )
                    prepare()
                    result["measurements"].append(
                        dict(
                            case=label,
                            systems=len(lengths),
                            rows=sum(lengths),
                            dtype=str(dtype),
                            target_percent=holes,
                            selected_systems=round(len(lengths) * holes / 100),
                            op=name,
                            payload_bytes=size,
                            gb_s=size / (1000 * timing["warm_us"]),
                            **timing,
                        )
                    )
                print(label, holes, flush=True)
        result["refill"] = refill(5)
        args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
