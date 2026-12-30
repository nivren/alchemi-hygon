# SPDX-License-Identifier: Apache-2.0
"""Validate two repeats per device, then compare all six fixed-cell pairs."""

import argparse
import csv
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
from check_lbfgs_direct import verify


def delta(x, y):
    return float(np.max(np.abs(x.astype(float) - y)))


def load(path):
    result = json.loads(path.read_text())
    verify(result)
    with np.load(path.with_suffix(".npz")) as archive:
        frames = dict(archive)
    if not all(np.isfinite(v).all() for v in frames.values()):
        raise ValueError(f"Nonfinite input in {path}")
    if frames["x"].shape[0] != 33 or frames["x"].shape != frames["f"].shape:
        raise ValueError("Expected the original input and 32 updates")
    if result["trace"][0]["ids"] != result["audit"]["ids"]:
        raise ValueError("Unexpected source order")
    for field, name in (("x", "positions"), ("f", "forces")):
        first = np.concatenate(
            [result["initial"][str(i)][name] for i in result["audit"]["ids"]]
        )
        if not np.array_equal(frames[field][1], first):
            raise ValueError(f"Different snapshot at step one in {path}")
    return result, frames


def check_inputs(a, b, x, y):
    for field in ("sources", "checkpoint", "dtype", "variable", "capacity", "budget"):
        if a[field] != b[field]:
            raise ValueError(field)
    for field in (
        "ids",
        "seed",
        "history_size",
        "maxstep",
        "skin",
        "curvature_eps",
        "tf32",
        "precision",
        "deterministic",
        "edges",
        "sorted_sha",
    ):
        if a["audit"][field] != b["audit"][field]:
            raise ValueError(field)
    for pkg in ("mace-torch", "e3nn"):
        if a["audit"]["versions"][pkg] != b["audit"]["versions"][pkg]:
            raise ValueError(pkg)
    if (
        a["audit"]["deterministic"]
        and a["audit"]["ordered_sha"] != b["audit"]["ordered_sha"]
    ):
        raise ValueError("Controlled runs must use the same edge order")
    for key in ("idx", "cell", "attrs", "x"):
        left, right = (z[key][0] if key == "x" else z[key] for z in (x, y))
        if left.dtype != right.dtype or not np.array_equal(left, right):
            raise ValueError(f"Initial {key} mismatch")


def compare(left, right):
    a, x = left
    b, y = right
    check_inputs(a, b, x, y)
    stats = {"initial_force": delta(x["f"][0], y["f"][0])}
    for tick in (1, 2, 4, 8, 16, 32):
        stats[f"dx{tick}"] = delta(x["x"][tick], y["x"][tick])
    diffs, steps, coord = [], [], []
    for i, src in enumerate(a["sources"]):
        first, second = a["final"][str(i)], b["final"][str(i)]
        diffs.append(
            abs(first["energy_eV"] - second["energy_eV"]) * 1000 / src["atoms"]
        )
        steps.append(abs(first["updates"] - second["updates"]))
        coord.append(delta(np.array(first["positions"]), np.array(second["positions"])))
    stats.update(
        different_steps=np.count_nonzero(steps),
        max_steps=max(steps),
        median_meV_atom=np.median(diffs),
        max_meV_atom=max(diffs),
        max_energy_id=np.argmax(diffs),
        final_dx=max(coord),
    )
    return stats


def check_intervention(path, baseline):
    samples = [load(path.with_suffix(f".warm{i}.json")) for i in (1, 2, 3)]
    for run, frames in samples:
        check_inputs(samples[0][0], run, samples[0][1], frames)
        if run["upstream"] or not run["audit"]["deterministic"]:
            raise ValueError("Expected controlled DCU repeats")
    if samples[0][0]["sources"] != baseline["sources"]:
        raise ValueError("Intervention used different crystals")
    a, b, changed = (s[1] for s in samples)
    for key in ("x", "f"):
        if not np.array_equal(a[key], b[key]):
            raise ValueError("Control trajectories differ before intervention")
    first, second = b["native"]
    expected = b["f"][0] + (first - second)
    if not np.array_equal(expected, changed["f"][0]) or np.array_equal(first, second):
        raise ValueError("Initial perturbation mismatch")
    print("initial perturbation", compare(samples[1], samples[2]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dcu", type=Path)
    parser.add_argument("gpu", type=Path)
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--replay", type=Path, help="DCU replay of the first GPU run")
    parser.add_argument(
        "--intervention", type=Path, help="Four-run controlled DCU experiment"
    )
    args = parser.parse_args()
    runs = {}
    for key, path in (("D", args.dcu), ("G", args.gpu)):
        for i, suffix in enumerate((".json", ".warm1.json"), 1):
            run, data = load(path.with_suffix(suffix))
            if run["upstream"] != (key == "G"):
                raise ValueError(f"Wrong backend for {key}")
            runs[f"{key}{i}"] = run, data
            print(key, i, run["audit"])
            for mode in ("native", "sorted", "deterministic"):
                if mode in data:
                    print(mode, delta(*data[mode]))
    rows = []
    if args.intervention:
        check_intervention(args.intervention, runs["D1"][0])
    for left, right in itertools.combinations(runs, 2):
        rows.append({"pair": left + "-" + right, **compare(runs[left], runs[right])})
    if args.replay:
        source = args.gpu.with_suffix(".npz")
        with np.load(args.replay) as shared:
            if (
                shared["source_sha"].item()
                != hashlib.sha256(source.read_bytes()).hexdigest()
            ):
                raise ValueError("Replay source mismatch")
            gpu = runs["G1"][1]
            for k in ("step", "counts"):
                if (
                    shared[k].shape != (2, *gpu[k].shape)
                    or not np.isfinite(shared[k]).all()
                ):
                    raise ValueError(f"Invalid replay {k}")
                print(
                    "same input",
                    k,
                    "within DCU",
                    delta(*shared[k]),
                    "vs GPU",
                    delta(shared[k], gpu[k]),
                )
    with args.csv.open("w", newline="") as dst:
        writer = csv.DictWriter(dst, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
