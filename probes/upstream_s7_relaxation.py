# SPDX-License-Identifier: Apache-2.0
"""Single-card alchemi-app acceptance on the installed DCU pair."""
import argparse
from contextlib import nullcontext
import hashlib
import json
import math
from pathlib import Path
import shutil
import sys

from ase.geometry import find_mic
from ase.io import read
import numpy as np
import torch

from nvalchemi.data import storage_backend
from nvalchemi.dynamics import hip_caller_stream


def compare(control, candidate):
    errors = {}
    for name, row in candidate.items():
        old = control[name]
        for key in ("steps", "status", "exit_reason", "source_index", "natoms"):
            assert old[key] == row[key], (name, key)
        for key in ("energy_ev", "volume_a3", "fmax_ev_a", "max_abs_stress_ev_a3"):
            assert math.isclose(old[key], row[key], rel_tol=2e-8, abs_tol=2e-9), (name, key)
            errors[key] = max(errors.get(key, 0), abs(old[key] - row[key]))
        a, b = read(old["final_cif"]), read(row["final_cif"])
        np.testing.assert_array_equal(a.numbers, b.numbers)
        np.testing.assert_array_equal(a.pbc, b.pbc)
        np.testing.assert_allclose(a.cell.array, b.cell.array, rtol=2e-8, atol=2e-9)
        _, distances = find_mic(b.positions - a.positions, a.cell, a.pbc)
        assert distances.max() <= 2e-9, name
        errors["mic_angstrom"] = max(errors.get("mic_angstrom", 0), float(distances.max()))
    return errors


def index(summary, names):
    assert summary["failure"] is None, summary["failure"]
    assert summary["valid_structures"] == len(summary["records"]) == len(names)
    assert summary["inference_backend"] == "e3nn" and summary["neighbor_backend"] == "hip"
    rows = {row["stem"]: row for row in summary["records"]}
    assert set(rows) == {Path(name).stem for name in names}
    return rows


def main(args):
    sys.path.insert(0, str(args.app.resolve()))
    from apps.relaxation.config import RelaxationConfig
    from apps.relaxation.pipeline import run_relaxation

    assert torch.version.hip and torch.cuda.device_count() == 1
    names = Path(__file__).with_name("upstream_s7_li64.txt").read_text().splitlines()
    assert len(set(names)) == len(names) == 64
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    inputs = out / "inputs"
    inputs.mkdir()
    hashes = {}
    for name in names:
        assert Path(name).name == name and name.endswith(".cif")
        shutil.copyfile(args.data_root / name, inputs / name)
        hashes[name] = hashlib.sha256((inputs / name).read_bytes()).hexdigest()
    cfg = RelaxationConfig(
        model=dict(path=str(args.checkpoint.resolve()), dtype="float64", inference="e3nn",
                   sha256="75428afe3a1d7d8062e19bcaabd5c433623cabf308242ec9fb493e38604fb638"),
        input=dict(dir=str(inputs), max_files=64),
        runtime=dict(output_dir=str(out / "results"), batch_size=8, max_wall_seconds=140,
                     neighbor_backend="hip", skin=0.0, expandable_segments=not args.control),
        stages=[dict(name="relax", optimizer="fire2", cell="variable", fmax=0.01,
                     stress_gpa=0.1, dt=0.02, max_steps=10)],
    )
    scope = nullcontext() if args.control else hip_caller_stream()
    with storage_backend("torch_reference"), scope:
        result = run_relaxation(cfg, device=torch.device("cuda"))
    result["inputs_sha256"] = hashes
    result["control"] = args.control
    (out / "summary.json").write_text(json.dumps(result, default=str))
    rows = index(result, names)
    print("records", len(rows), "atoms", sum(r["natoms"] for r in rows.values()))
    if args.compare:
        baseline = json.loads(args.compare.read_text())
        assert baseline["control"] and baseline["inputs_sha256"] == hashes
        print(compare(index(baseline, names), rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("app", "checkpoint", "data-root", "output"):
        parser.add_argument("--" + flag, required=True, type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--control", action="store_true", help="dedicated stream, standard allocator")
    mode.add_argument("--compare", type=Path, help="summary.json from a control run")
    main(parser.parse_args())
