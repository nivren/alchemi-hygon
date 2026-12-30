# SPDX-License-Identifier: Apache-2.0
"""Run identical eager path reductions on the project and upstream deployments."""

import argparse
from pathlib import Path
from statistics import median
from time import perf_counter

import nvalchemi
import nvalchemiops
import torch
from nvalchemi.dynamics.mep.path_ops.torch_paths import path_energy_stats


def run(n, energy, ptr, out, options):
    torch.cuda.synchronize()
    start = perf_counter()
    for _ in range(n):
        path_energy_stats(energy, ptr, *out, **options)
    torch.cuda.synchronize()
    return (perf_counter() - start) * 1000 / n


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--upstream", action="store_true")
    args = parser.parse_args()
    for package, component, suffix in (
        (nvalchemi, "framework", ""),
        (nvalchemiops, "ops", "-ops"),
    ):
        path = Path(package.__file__).resolve()
        print(path)
        if args.upstream:
            expected = Path.home() / "codes" / f"nvalchemi-toolkit{suffix}-clean-main"
        else:
            expected = Path(__file__).resolve().parents[1] / "packages" / component
        if not path.is_relative_to(expected):
            raise RuntimeError(f"expected imports from {expected}")
    assert torch.cuda.device_count() == 1
    print(torch.__version__, torch.version.hip, torch.cuda.get_device_name())
    options = {} if args.upstream else {"backend": "torch_reference"}
    # Repeated short paths, high endpoints and tied peaks in a long path.
    paths = [
        [0, 0.5625, 1, 0.5625, 0],
        [10, -1, 8],
        [2, 3, 3, 0],
        [1] + [-1] * 36 + [2],
    ]
    paths[-1][31:33] = [5, 5]
    paths *= 256
    packed = [energy for path in paths for energy in path]
    offsets = [0]
    expected = []
    for row in paths:
        peak = max(row[1:-1])
        expected.append(
            (min(row[0], row[-1]), peak, offsets[-1] + row.index(peak, 1, len(row) - 1))
        )
        offsets.append(offsets[-1] + len(row))
    for dtype in (torch.float32, torch.float64):
        energy = torch.tensor(packed, device="cuda", dtype=dtype)
        ptr = torch.tensor(offsets, device="cuda", dtype=torch.int32)
        out = (
            energy.new_empty(len(paths)),
            energy.new_empty(len(paths)),
            ptr.new_empty(len(paths)),
        )

        first = run(1, energy, ptr, out, options)
        for tensor, values in zip(out, zip(*expected), strict=True):
            torch.testing.assert_close(
                tensor.cpu(), torch.tensor(values, dtype=tensor.dtype), atol=0, rtol=0
            )
        run(10, energy, ptr, out, options)
        timings = [round(run(100, energy, ptr, out, options), 5) for _ in range(5)]
        print(
            dtype,
            len(paths),
            energy.numel(),
            "exact",
            "first_ms",
            round(first, 5),
            "warm_ms",
            timings,
            "median",
            median(timings),
        )


if __name__ == "__main__":
    main()
