# SPDX-FileCopyrightText: Copyright (c) 2026 alchemi-hygon contributors
# SPDX-License-Identifier: Apache-2.0
"""Run the six standalone reference probes with one Torch initialization."""

import argparse
from pathlib import Path
import runpy
import sys
from unittest.mock import patch

import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    device = parser.parse_args().device
    if device == "cuda" and not (torch.version.hip and torch.cuda.is_available()):
        raise RuntimeError("An accessible HIP device is required")
    for name in (
        "neighbor_lj_reference",
        "pbc_neighbor_reference",
        "pbc_cell_list_reference",
        "dynamics_reference_velocity_verlet",
        "dynamics_reference_kinetics",
        "dynamics_reference_fire",
    ):
        path = str(Path(__file__).with_name(name + ".py"))
        with patch.object(sys, "argv", [path, "--device", device]):
            runpy.run_path(path, run_name="__main__")


if __name__ == "__main__":
    main()
