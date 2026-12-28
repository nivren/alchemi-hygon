# SPDX-FileCopyrightText: Copyright (c) 2026 alchemi-hygon contributors
# SPDX-License-Identifier: Apache-2.0
"""Exercise public CLI examples with one trusted local MACE checkpoint."""

import argparse
import json
from pathlib import Path
import runpy
import sys
from unittest.mock import patch

from ase.io import read
import nvalchemi
import nvalchemiops
import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--wheel", action="store_true")
    args = parser.parse_args()
    if args.wheel:
        for mod in (nvalchemi, nvalchemiops):
            assert Path(mod.__file__).is_relative_to(sys.prefix)
            print(mod.__file__)
    hip = args.device == "cuda"
    if hip:
        assert torch.version.hip and torch.cuda.device_count() == 1
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    cifs = [
        args.data_root / name
        for name in (
            "mp-1222651_Li2MgGe.cif",
            "mp-998591_LiSnCl3.cif",
            "mp-1096278_NaLiTl2.cif",
        )
    ]
    root = Path(__file__).resolve().parents[1] / "examples"

    def run(number, *options):
        (path,) = root.glob(f"{number:02}_*.py")
        argv = [str(path), "--device", args.device]
        if number != 1:
            argv.extend(("--checkpoint", str(args.checkpoint)))
            if "--resume" not in options:
                argv.extend(
                    ["--cif", *map(str, cifs if number in (3, 8) else cifs[1:2])]
                )
        if hip and number in (5, 6, 8, 9):
            argv.extend(("--backend", "hip.bfgs-ase-jacobi-streams-v1"))
        if hip and number == 1:
            argv.extend(("--backend", "hip"))
        with patch.object(sys, "argv", argv + list(map(str, options))):
            runpy.run_path(str(path), run_name="__main__")
        print("PASS", number, flush=True)

    run(1)
    run(2, "--output", out / "02.cif", "--steps", 2)
    run(3)
    run(4, "--output", out / "04.traj", "--steps", 2)
    run(5, "--output", out / "05.cif", "--steps", 2)
    run(6, "--output-prefix", out / "06", "--fire-steps", 2, "--bfgs-steps", 2)
    run(7, "--output", out / "07.traj", "--steps", 2)
    for number in (4, 7):
        frames = read(out / f"{number:02}.traj", index=":")
        assert len(frames) == 3
        assert all(
            torch.isfinite(torch.tensor(frame.get_potential_energy()))
            for frame in frames
        )
    run(8, "--output-dir", out / "08", "--steps", 100)
    summary = json.loads((out / "08/summary.json").read_text())
    assert sorted(row["source_index"] for row in summary) == [0, 1, 2]
    run(9, "--output-dir", out / "split", "--steps", 1)
    run(
        9,
        "--resume",
        out / "split/restart.pt",
        "--output-dir",
        out / "resume",
        "--steps",
        1,
    )
    run(9, "--output-dir", out / "continuous", "--steps", 2)

    # Only read files generated in this fresh directory.
    def snapshot(name):
        return torch.load(
            out / name / "restart.pt", map_location=args.device, weights_only=False
        )

    resumed, full = snapshot("resume"), snapshot("continuous")
    assert not torch.equal(
        snapshot("split")["batch"].positions, full["batch"].positions
    )
    for field in ("positions", "cell", "energy", "forces", "stress"):
        torch.testing.assert_close(
            getattr(resumed["batch"], field),
            getattr(full["batch"], field),
            rtol=2e-8,
            atol=2e-9,
        )
    print("PASS split versus continuous")


if __name__ == "__main__":
    main()
