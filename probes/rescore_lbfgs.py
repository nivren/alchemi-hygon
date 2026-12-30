# SPDX-License-Identifier: Apache-2.0
"""Single-point CPU double-precision re-evaluation of fixed-cell end structures."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import torch
from ase.io import read
from mace.calculators import MACECalculator


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("logs", type=Path, nargs="+")
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--ids", nargs="+", type=int, help="Zero-based CIF indices")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    checkpoint = Path.home() / ".cache/mace/MACE-OFF23_small.model"
    sha = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    calc = MACECalculator(model_paths=checkpoint, device="cpu", default_dtype="float64")
    logs = [json.loads(path.read_text()) for path in args.logs]
    sources = logs[0]["sources"]
    for run in logs:
        if run["sources"] != sources or run["checkpoint"] != sha or run["variable"]:
            raise ValueError("Expected same ordered fixed-cell systems and weights")
    with args.csv.open("w", newline="") as dst:
        writer = csv.writer(dst, lineterminator="\n")
        writer.writerow(["id", "run", "updates", "energy_eV", "cpu64_eV", "cpu64_fmax"])
        for i in args.ids or range(len(sources)):
            src = sources[i]
            cif = args.root / src["name"]
            if hashlib.sha256(cif.read_bytes()).hexdigest() != src["sha256"]:
                raise ValueError(cif)
            atoms = read(cif)
            atoms.calc = calc
            for j, run in enumerate(logs):
                snap = run["final"][str(i)]
                atoms.set_cell(snap["cell"])
                atoms.positions = snap["positions"]
                energy = atoms.get_potential_energy()
                fmax = max((v @ v) ** 0.5 for v in atoms.get_forces())
                writer.writerow(
                    [i, j, snap["updates"], snap["energy_eV"], energy, fmax]
                )
            dst.flush()
            print("rescored", i, flush=True)


if __name__ == "__main__":
    main()
