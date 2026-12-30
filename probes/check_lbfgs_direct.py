# SPDX-License-Identifier: Apache-2.0
"""Audit two JSON logs from lbfgs_direct.py and export one row per CIF."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np


def verify(data):
    sources = data["sources"]
    count = len(sources)
    if len({r["name"] for r in sources}) != count:
        raise ValueError("Duplicate CIF")
    keys = {str(i) for i in range(count)}
    if data["initial"].keys() != keys or data["final"].keys() != keys:
        raise ValueError("Incomplete output")
    updates = Counter()
    closed = set()
    previous = set()
    for tick, step in enumerate(data["trace"], 1):
        ids = step["ids"]
        if (
            len(ids) != len(set(ids))
            or closed.intersection(ids)
            or len(ids) > data["capacity"]
        ):
            raise ValueError(f"Invalid batch at {tick}")
        if not previous.issubset(ids):
            raise ValueError(f"Active source disappeared at {tick}")
        previous = set(ids)
        for i, row, it, pending in zip(
            ids, step["metrics"], step["iteration"], step["skip"], strict=True
        ):
            key = str(i)
            if key not in keys or not np.isfinite(row).all():
                raise ValueError(f"Invalid row at {tick}")
            if i not in updates:
                first = data["initial"][key]
                if [first["energy_eV"], first["fmax"]] != row[:2]:
                    raise ValueError(f"Initial output mismatch for {i}")
            if pending and (i in updates or tick == 1):
                raise ValueError(f"Unexpected priming for {i}")
            updates[i] += int(not pending)
            if updates[i] != it + 1:
                raise ValueError(f"Invalid history for {i} at {tick}")
            if pending:
                continue
            ok = row[1] < 0.01 and (not data["variable"] or row[2] <= 0.1)
            if not ok and updates[i] < data["budget"]:
                continue
            last = data["final"][key]
            norms = np.linalg.norm(last["forces"], axis=1)
            if len(norms) != sources[i]["atoms"] or not np.isclose(
                norms.max(), row[1], rtol=1e-6, atol=1e-12
            ):
                raise ValueError(f"Invalid force for {i}")
            if (
                last["updates"] != updates[i]
                or last["tick"] != tick
                or (last["exit"] == "converged") != ok
            ):
                raise ValueError(f"Invalid retirement for {i}")
            if row[:2] != [last["energy_eV"], last["fmax"]]:
                raise ValueError(f"Final metric mismatch for {i}")
            if data["variable"]:
                if last["stress_GPa"] != row[2]:
                    raise ValueError(f"Invalid stress for {i}")
            elif last["cell"] != data["initial"][key]["cell"]:
                raise ValueError(f"Changed fixed cell for {i}")
            closed.add(i)
        previous.difference_update(closed)
    if closed != set(range(count)):
        raise ValueError("Missing exit")
    print(
        data["device"],
        Counter(r["exit"] for r in data["final"].values()),
        sum(updates.values()),
        "updates",
        data["model_calls"],
        "calls",
        data["wall_s"],
        "s",
    )


def compare(left, right):
    for field in ("sources", "checkpoint", "dtype", "variable", "capacity", "budget"):
        if left[field] != right[field]:
            raise ValueError(f"Different {field}")
    for item in (left, right):
        verify(item)
    if right.get("resumed_at"):
        tick = right["resumed_at"]
        if left["trace"][:tick] != right["trace"][:tick]:
            raise ValueError("Checkpoint prefix mismatch")
        for field in ("ids", "skip", "iteration"):
            if left["trace"][tick][field] != right["trace"][tick][field]:
                raise ValueError(f"Restart mismatch in {field}")
        for item in (left, right):
            print("pending after restore", item["trace"][tick]["skip"].count(True))

        def admissions(item):
            return [
                (t, i)
                for t, step in enumerate(item["trace"], 1)
                for i, pending in zip(step["ids"], step["skip"], strict=True)
                if pending
            ]

        if admissions(left) != admissions(right):
            raise ValueError("Restored sampler changed admission order")
        print("same admissions", len(admissions(left)))
    for phase in ("initial", "final"):
        for key in (
            "energy_eV",
            "forces",
            "positions",
            "cell",
            "stress_GPa",
            "updates",
        ):
            if left[phase]["0"].get(key) is None:
                continue
            delta = max(
                np.abs(np.asarray(a[key]) - np.asarray(right[phase][i][key])).max()
                for i, a in left[phase].items()
            )
            print(phase, key, delta)
    for i, src in enumerate(left["sources"]):
        a, b = left["final"][str(i)], right["final"][str(i)]
        row = dict(index=i, **src)
        for side, r in (("local", a), ("reference", b)):
            for name in ("exit", "updates", "energy_eV", "fmax", "stress_GPa"):
                row[f"{side}_{name}"] = r[name]
        row["abs_meV_per_atom"] = (
            abs(a["energy_eV"] - b["energy_eV"]) * 1000 / src["atoms"]
        )
        yield row


def main():
    p = argparse.ArgumentParser()
    p.add_argument("local", type=Path)
    p.add_argument("reference", type=Path)
    p.add_argument("--csv", type=Path)
    args = p.parse_args()
    rows = list(
        compare(
            json.loads(args.local.read_text()), json.loads(args.reference.read_text())
        )
    )
    print("max meV/atom", max(r["abs_meV_per_atom"] for r in rows))
    if args.csv:
        with args.csv.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    main()
