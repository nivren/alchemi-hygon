# SPDX-FileCopyrightText: Copyright (c) 2026 alchemi-hygon contributors
# SPDX-License-Identifier: Apache-2.0
"""Bounded single-device comparison of two source trees in separate processes."""

import argparse
from contextlib import nullcontext
import gc
import hashlib
import json
from pathlib import Path
from statistics import median
import subprocess
import time

import torch
from ase.io import read
import nvalchemi.data as data
import nvalchemiops
from nvalchemi.dynamics import FIRE2VariableCell, FIREVariableCell, NVTNoseHoover
from nvalchemi.dynamics.base import DynamicsStage
from nvalchemi.dynamics.hooks.cell_align import AlignCellHook
from nvalchemi.hooks import NeighborListHook
from nvalchemi.models.mace import MACEWrapper
from mace_mpa0_cpu_baseline import CHECKPOINT_SHA256, SAMPLES


# Optional process-wide observation only. Never alter collection thresholds.
_gc_intervals = []


def record_gc(phase, info):
    if phase == "start":
        _gc_intervals.append([time.perf_counter(), None])
    elif _gc_intervals:
        _gc_intervals[-1][1] = time.perf_counter()


def gc_ms(start, end):
    return 1000 * sum(
        b - a for a, b in _gc_intervals if b is not None and start <= a <= b <= end
    )


def stamp():
    torch.cuda.synchronize()
    return time.perf_counter()


def run_once(model, systems, cls, audit):
    torch.cuda.reset_peak_memory_stats()
    start = stamp()
    batch = data.Batch.from_data_list([x.clone() for x in systems], device="cuda")
    hooks = [
        NeighborListHook(
            model.model_config.neighbor_config,
            stage=DynamicsStage.BEFORE_COMPUTE,
            backend="hip",
            method="cell_list",
            skin=0,
        )
    ]
    if cls is FIRE2VariableCell:
        hooks.append(AlignCellHook(backend="torch_reference"))
    if cls is NVTNoseHoover:
        opts = dict(
            dt=0.5,
            temperature=300.0,
            thermostat_time=25.0,
            chain_length=3,
            yoshida_order=3,
        )
    else:
        opts = dict(dt=0.02)
        if cls is FIREVariableCell:
            opts["dt_min"] = 0.0
    dyn = cls(model=model, hooks=hooks, backend="torch_reference", **opts)
    # One initial model evaluation in both versions. Separate it from the three kicks.
    dyn._ensure_state_initialized(batch)
    if hasattr(dyn, "_prime_forces"):
        dyn._ensure_admission_initialized(batch)
        dyn._prime_forces(batch, None)
        dyn._forces_primed = True
    else:
        dyn._call_hooks(DynamicsStage.BEFORE_COMPUTE, batch)
        dyn.compute(batch)
    primed = stamp()
    frames = []
    fields = ["positions", "cell", "velocities", "forces", "energy"]
    if cls is not NVTNoseHoover:
        fields.append("stress")
    for _ in range(3):
        dyn.step(batch)
        if audit:
            row = {"ptr": batch.batch_ptr.tolist()}
            for key in fields:
                value = getattr(batch, key)
                assert (
                    value.is_cuda
                    and value.dtype == torch.float64
                    and value.isfinite().all()
                )
                row[key] = value.tolist()
            frames.append(row)
    end = stamp()
    assert dyn.step_count == 3
    timing = dict(
        task_ms=1000 * (end - start),
        updates_ms=1000 * (end - primed),
        peak_mib=torch.cuda.max_memory_allocated() / 2**20,
    )
    if record_gc in gc.callbacks:
        timing["prime_gc_ms"] = gc_ms(start, primed)
        timing["updates_gc_ms"] = gc_ms(primed, end)
    return timing, frames


def main(args):
    root = args.root.resolve()
    assert Path(data.__file__).resolve().is_relative_to(root / "packages/framework")
    assert Path(nvalchemiops.__file__).resolve().is_relative_to(root / "packages/ops")
    revision = subprocess.check_output(
        ["git", "-C", root, "rev-parse", "HEAD"], text=True
    ).strip()
    assert torch.version.hip and torch.cuda.device_count() == 1
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(42)
    digest = hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
    assert digest == CHECKPOINT_SHA256
    names = args.manifest.read_text().splitlines() if args.manifest else SAMPLES
    if not names or len(set(names)) != len(names) or any(
        Path(n).name != n or not n.endswith(".cif") for n in names
    ):
        raise ValueError("expected unique CIF filenames, one per line")
    files = [args.data_root / name for name in names]
    metadata = dict(
        model=digest,
        inputs=[hashlib.sha256(p.read_bytes()).hexdigest() for p in files],
        torch=torch.__version__,
        hip=torch.version.hip,
        device=torch.cuda.get_device_name(),
        threads=torch.get_num_threads(),
        seed=42,
        steps=3,
        dtype="float64",
        neighbor="hip",
    )
    previous = json.loads(args.compare.read_text()) if args.compare else None
    if previous:
        assert previous["metadata"] == metadata
    results = dict(metadata=metadata, revision=revision, cases={})
    start = stamp()
    model = MACEWrapper.from_checkpoint(
        args.checkpoint,
        device=torch.device("cuda"),
        dtype=torch.float64,
        enable_cueq=False,
        compile_model=False,
    )
    model.eval().requires_grad_(False)
    loaded = stamp()
    results["load_ms"] = 1000 * (loaded - start)
    if args.trace_gc:
        results["load_gc_ms"] = gc_ms(start, loaded)
    for cls in (FIREVariableCell, FIRE2VariableCell, NVTNoseHoover):
        name = cls.__name__
        outputs = {"energy", "forces"}
        if cls is not NVTNoseHoover:
            outputs.add("stress")
        model.set_config("active_outputs", outputs)
        systems = [
            data.AtomicData.from_atoms(read(p), dtype=torch.float64) for p in files
        ]
        rng = torch.Generator().manual_seed(42)
        for x in systems:
            x.velocities = torch.zeros_like(x.positions)
            if cls is NVTNoseHoover:
                x.velocities.normal_(0.0, 0.025, generator=rng)
            x.forces = torch.zeros_like(x.positions)
            x.energy = torch.zeros(1, 1)
            if "stress" in outputs:
                x.stress = torch.zeros(1, 3, 3)
        first, _ = run_once(model, systems, cls, False)
        _, frames = run_once(model, systems, cls, True)
        errors = {}
        if previous:
            baseline = previous["cases"][name]
            for row, expected in zip(frames, baseline["frames"], strict=True):
                assert row.keys() == expected.keys() and row["ptr"] == expected["ptr"]
                for key in row.keys() - {"ptr"}:
                    value, ref = torch.tensor(row[key]), torch.tensor(expected[key])
                    torch.testing.assert_close(
                        value,
                        ref,
                        rtol=2e-8,
                        atol=2e-9,
                        msg=lambda msg: f"{name} {key}: {msg}",
                    )
                    errors[key] = max(
                        errors.get(key, 0), (value - ref).abs().max().item()
                    )
        run_once(model, systems, cls, False)
        samples = [run_once(model, systems, cls, False)[0] for _ in range(7)]
        med = {k: median(s[k] for s in samples) for k in first}
        results["cases"][name] = dict(
            first=first, frames=frames, errors=errors, samples=samples, median=med
        )
        print(name, med, errors, flush=True)
        args.output.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("root", "data-root", "checkpoint", "output", "compare"):
        parser.add_argument("--" + flag, type=Path, required=flag != "compare")
    parser.add_argument("--manifest", type=Path, help="ordered list of CIF filenames")
    parser.add_argument("--trace-gc", action="store_true", help="time Python GC pauses")
    args = parser.parse_args()
    if args.trace_gc:
        gc.callbacks.append(record_gc)
    # The 9ee1a1a data API predates scoped storage selection.
    with (
        data.storage_backend("torch_reference")
        if callable(getattr(data, "storage_backend", None))
        else nullcontext()
    ):
        main(args)
