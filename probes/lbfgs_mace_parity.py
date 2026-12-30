# SPDX-License-Identifier: Apache-2.0
"""Single-card MPA-0 variable-cell FIRE2 -> L-BFGS, shared with clean upstream."""

import argparse
import hashlib
import json
from io import BytesIO
from pathlib import Path
from statistics import median
from time import perf_counter

import torch
from ase.io import read

import nvalchemi
import nvalchemiops
from nvalchemi.data import AtomicData
from nvalchemi.dynamics import FIRE2VariableCell, FusedStage, LBFGSVariableCell
from nvalchemi.dynamics.base import DynamicsStage
from nvalchemi.dynamics.hooks.cell_align import AlignCellHook
from nvalchemi.dynamics.sampler import SizeAwareSampler
from nvalchemi.hooks import NeighborListHook
from nvalchemi.models.mace import MACEWrapper

GPA = 160.21766208
DTYPE = torch.float64
MODEL_SHA = "75428afe3a1d7d8062e19bcaabd5c433623cabf308242ec9fb493e38604fb638"
TRIO = ("mp-1222651_Li2MgGe.cif", "mp-998591_LiSnCl3.cif", "mp-1096278_NaLiTl2.cif")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Crystals:
    def __init__(self, paths):
        self.rows = []
        self.sources = []
        for i, path in enumerate(paths):
            atoms = read(path)
            if not atoms.pbc.all() or atoms.get_volume() <= 0:
                raise ValueError(path)
            self.sources.append(
                dict(name=path.name, atoms=len(atoms), sha256=digest(path))
            )
            data = AtomicData.from_atoms(atoms, dtype=DTYPE)
            data.add_node_property("velocities", torch.zeros_like(data.positions))
            data.forces = torch.zeros_like(data.positions)
            data.stress = torch.zeros(1, 3, 3)
            data.energy = torch.zeros(1, 1)
            data.add_system_property("source_index", torch.tensor([[i]]))
            self.rows.append(data)

    def __len__(self):
        return len(self.rows)

    def get_metadata(self, i):
        return self.rows[i].num_nodes, 0

    def __getitem__(self, i):
        return self.rows[i].clone(), {}


def workflow(model, upstream, sampler):
    if upstream:
        from apps.relaxation.builders import VARIABLE_CELL_OPTIMIZERS

        fire = VARIABLE_CELL_OPTIMIZERS["fire2"]
        lbfgs = VARIABLE_CELL_OPTIMIZERS["lbfgs"]
        options = {}
    else:
        fire, lbfgs = FIRE2VariableCell, LBFGSVariableCell
        options = {"backend": "torch_reference"}
    warm = fire(model, dt=0.02, n_steps=10, device_type="cuda", **options)
    refine = lbfgs(model, history_size=6, maxstep=0.1, device_type="cuda", **options)
    stage = FusedStage(
        [(0, warm), (1, refine)],
        device_type="cuda",
        sampler=sampler,
        refill_frequency=1,
    )
    stage.register_hook(AlignCellHook(**options))
    stage.register_hook(
        NeighborListHook(
            model.model_config.neighbor_config,
            skin=0,
            stage=DynamicsStage.BEFORE_COMPUTE,
            **options,
        )
    )
    return stage, warm, refine


def values(b):
    force = b.forces.norm(dim=1)
    fmax = force.new_zeros(b.num_graphs).scatter_reduce_(
        0, b.batch_idx.long(), force, reduce="amax"
    )
    stress = b.stress.abs().amax((-1, -2)) * GPA
    vol = torch.linalg.det(b.cell)
    metrics = torch.stack((b.energy.flatten(), fmax, stress, vol), 1)
    if not torch.isfinite(metrics).all() or (vol <= 0).any():
        raise ValueError(
            f"Invalid step for sources {b.source_index.flatten().tolist()}"
        )
    return metrics.tolist()


def snapshot(b, i, metrics):
    start, end = b.batch_ptr[i : i + 2].tolist()
    energy, force, stress, volume = metrics
    return dict(
        energy_eV=energy,
        fmax=force,
        stress_GPa=stress,
        volume=volume,
        positions=b.positions[start:end].tolist(),
        cell=b.cell[i].tolist(),
        forces=b.forces[start:end].tolist(),
        stress=b.stress[i].tolist(),
    )


def check_restart(model, batch, stage, warm, refine, upstream):
    """Round-trip a live packed history and compare one update without advancing the sampler."""
    payload = BytesIO()
    torch.save(
        (batch.clone(), stage.state_dict(), warm.state_dict(), refine.state_dict()),
        payload,
    )
    payload.seek(0)
    restored, outer, first, second = torch.load(payload, weights_only=False)
    replay, fire, lbfgs = workflow(model, upstream, None)
    for obj, state in ((fire, first), (lbfgs, second)):
        obj._ensure_state_initialized(restored)
        obj.load_state_dict(state)
    replay.load_state_dict(outer)
    # The checkpoint contains current model outputs. Priming a second time
    # would evaluate a different workload and overwrite those forces.
    replay._forces_primed = True
    replay.step(restored)
    return restored, lbfgs


def verify_restart(batch, refine, replay):
    restored, lbfgs = replay
    errors = {}
    if not torch.equal(restored.status, batch.status):
        raise ValueError("Restart changed graph status")
    for name in ("positions", "cell", "forces", "stress", "energy"):
        actual = getattr(restored, name)
        expected = getattr(batch, name)
        torch.testing.assert_close(actual, expected, atol=2e-8, rtol=2e-8, msg=name)
        errors[name] = (actual - expected).abs().max().item()
    for name in (
        "iteration",
        "history_count",
        "end",
        "s_history",
        "y_history",
        "ref_cell",
    ):
        torch.testing.assert_close(
            refine._state[name], lbfgs._state[name], atol=2e-8, rtol=2e-8, msg=name
        )
    return errors


def run(model, dataset, args):
    sampler = SizeAwareSampler(
        dataset,
        max_batch_size=args.batch_size,
        max_atoms=sum(s["atoms"] for s in dataset.sources),
    )
    b = sampler.build_initial_batch().to("cuda")
    stage, warm, refine = workflow(model, args.upstream, sampler)
    counts = [0] * len(dataset)
    initial, final, trace = {}, {}, []
    timings = []
    restart = None
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    started = perf_counter()
    while b is not None:
        ids = b.source_index.flatten().tolist()
        if len(set(ids)) != len(ids) or any(i in final for i in ids):
            raise RuntimeError(f"Duplicate live source {ids}")
        replay = None
        if args.restart_at and stage.step_count == args.restart_at:
            replay = check_restart(model, b, stage, warm, refine, args.upstream)
        pending = getattr(b, "reprime_pending", None)
        skip = pending.flatten().tolist() if pending is not None else [False] * len(ids)
        torch.cuda.synchronize()
        start = perf_counter()
        stage.step(b)
        torch.cuda.synchronize()
        timings.append(1000 * (perf_counter() - start))
        if replay is not None:
            restart = verify_restart(b, refine, replay)
        metrics = values(b)
        status = b.status.flatten().tolist()
        iterations = refine._state.iteration.flatten().tolist()
        trace.append(
            dict(
                ids=ids, status=status, metrics=metrics, skip=skip, iteration=iterations
            )
        )
        for i, key in enumerate(ids):
            if not skip[i]:
                counts[key] += 1
            if key not in initial:
                initial[key] = snapshot(b, i, metrics[i])
            _, force, stress, _ = metrics[i]
            if force <= 0.01 and stress <= 0.1 and status[i] == 1 and not skip[i]:
                reason = "converged"
            elif counts[key] >= args.steps:
                reason = "budget"
            else:
                continue
            final[key] = dict(
                snapshot(b, i, metrics[i]),
                updates=counts[key],
                exit=reason,
                phase=status[i],
                tick=stage.step_count,
            )
            b.status[i] = stage.exit_status
        if any(i in final for i in ids):
            b = stage.refill_check(b, stage.exit_status)
        if stage.step_count > (args.steps + 2) * len(dataset):
            raise RuntimeError("No progress")
    if sorted(final) != list(range(len(dataset))):
        raise RuntimeError("Missing or duplicated outputs")
    if args.restart_at and restart is None:
        raise RuntimeError("Incomplete restart comparison")
    return dict(
        initial=initial,
        final=final,
        trace=trace,
        step_ms=timings,
        restart=restart,
        wall_s=perf_counter() - started,
        peak_bytes=torch.cuda.max_memory_allocated(),
    )


def compare(local, reference):
    """Match by CIF, keeping exit and physical convergence separate from iteration count."""
    torch.set_num_threads(1)
    if any(
        local[k] != reference[k]
        for k in ("checkpoint", "sources", "capacity", "budget")
    ):
        raise ValueError("Inputs, checkpoint, batch capacity or step budget differ")
    keys = {str(i) for i in range(len(local["sources"]))}
    for data in (local, reference):
        if data.get("restart") is not None:
            raise ValueError("Restart runs include extra evaluations")
        if set(data["final"]) != keys or set(data["initial"]) != keys:
            raise ValueError("Missing source")
        counts = [0] * len(keys)
        retired = set()
        previous = set()
        entered = set()
        for tick, frame in enumerate(data["trace"], 1):
            current = set(frame["ids"])
            if previous - retired - current:
                raise ValueError(f"Live sources disappeared at step {tick}")
            if (current - previous) & entered:
                raise ValueError(f"Duplicate admission at step {tick}")
            entered.update(current)
            previous = current
            if len(current) != len(frame["ids"]) or not current.issubset(
                range(len(keys))
            ):
                raise ValueError(f"Duplicate source at step {tick}")
            for slot, (i, skip, status) in enumerate(
                zip(frame["ids"], frame["skip"], frame["status"], strict=True)
            ):
                if i in retired:
                    raise ValueError(f"Retired source {i} reappeared")
                counts[i] += int(not skip)
                if "iteration" in frame:
                    expected_round = max(counts[i] - 11, -1)
                    if frame["iteration"][slot] != expected_round:
                        raise ValueError(
                            f"L-BFGS update counter mismatch for {i} at {tick}"
                        )
                row = data["final"][str(i)]
                metrics = frame["metrics"][slot]
                in_tolerance = metrics[1] <= 0.01 and metrics[2] <= 0.1
                if row["tick"] > tick and in_tolerance and status == 1 and not skip:
                    raise ValueError(f"Missed convergence for source {i} at {tick}")
                if row["tick"] == tick:
                    energy, force, stress, volume = metrics
                    recorded = (
                        row["energy_eV"],
                        row["fmax"],
                        row["stress_GPa"],
                        row["volume"],
                    )
                    if (energy, force, stress, volume) != recorded:
                        raise ValueError(
                            f"Exit metrics disagree with the trajectory for {i}"
                        )
                    force_norm = (
                        torch.tensor(row["forces"], dtype=DTYPE).norm(dim=1).max()
                    )
                    load = torch.tensor(row["stress"], dtype=DTYPE).abs().max() * GPA
                    volume_now = torch.linalg.det(
                        torch.tensor(row["cell"], dtype=DTYPE)
                    )
                    torch.testing.assert_close(
                        torch.stack((force_norm, load, volume_now)),
                        torch.tensor((force, stress, volume), dtype=DTYPE),
                        atol=1e-9,
                        rtol=1e-10,
                        msg=f"Exit geometry or outputs for source {i}",
                    )
                    if counts[i] != row["updates"] or status != row["phase"]:
                        raise ValueError(f"Update or phase mismatch for {i}")
                    success = row["fmax"] <= 0.01 and row["stress_GPa"] <= 0.1
                    expected = (
                        "converged"
                        if success and status == 1 and not skip
                        else "budget"
                    )
                    if expected != row["exit"] or (
                        expected == "budget" and counts[i] != data["budget"]
                    ):
                        raise ValueError(f"Exit predicate mismatch for {i}")
                    retired.add(i)
        if len(retired) != len(keys):
            raise ValueError("Incomplete lifecycle")
    for label in ("initial", "final"):
        errors = {}
        for field, tol in (
            ("energy_eV", 2e-7),
            ("forces", 2e-7),
            ("stress", 2e-9),
            ("cell", 2e-8),
            ("positions", 2e-8),
            ("volume", 2e-6),
        ):
            worst = 0
            for i in sorted(keys, key=int):
                a = torch.tensor(local[label][i][field], dtype=DTYPE)
                b = torch.tensor(reference[label][i][field], dtype=DTYPE)
                if not torch.isfinite(a).all() or not torch.isfinite(b).all():
                    raise ValueError(f"Non-finite {label} {field} for {i}")
                if label == "initial":
                    torch.testing.assert_close(
                        a, b, atol=tol, rtol=2e-8, msg=f"{i} {field}"
                    )
                worst = max(worst, (a - b).abs().max().item())
            errors[field] = worst
        print(label, errors)
    mismatches = [
        i
        for i in sorted(keys, key=int)
        if local["final"][i]["exit"] != reference["final"][i]["exit"]
    ]
    for data in (local, reference):
        rows = data["final"].values()
        print(
            data["gpu"],
            data.get("engine", "e3nn"),
            "converged",
            sum(r["exit"] == "converged" for r in rows),
            "updates",
            sum(r["updates"] for r in rows),
            "wall_s",
            data.get("wall_s"),
            "step_sum_ms",
            sum(data["step_ms"]),
            "median_ms_after_2",
            median(data["step_ms"][2:]) if len(data["step_ms"]) > 2 else None,
        )
    # Matching exits do not imply identical endpoints. Report converged-only
    # energy differences separately from unrelaxed budget exits.
    shared = [
        key
        for key in keys
        if local["final"][key]["exit"] == reference["final"][key]["exit"] == "converged"
    ]
    if shared:
        print(
            "jointly converged",
            len(shared),
            "max energy gap eV",
            max(
                abs(local["final"][k]["energy_eV"] - reference["final"][k]["energy_eV"])
                for k in shared
            ),
        )
    print("exit differences", mismatches)
    if mismatches:
        raise ValueError("Exit reasons differ")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--upstream", action="store_true")
    parser.add_argument("--accelerated", action="store_true")
    parser.add_argument("--root", type=Path)
    parser.add_argument(
        "--compare", type=Path, help="Compare existing output with another result"
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path.home() / ".cache/mace/mace-mpa-0-medium.model",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--list", type=Path)
    parser.add_argument("--restart-at", type=int)
    parser.add_argument("--steps", type=int, default=150)
    parser.add_argument("--batch-size", type=int, default=3)
    parser.add_argument(
        "--repeat",
        type=int,
        default=1,
        help="Recreate batches, sampler and workflows, reusing the loaded model and JIT cache",
    )
    args = parser.parse_args()
    if args.compare:
        compare(
            json.loads(args.output.read_text()), json.loads(args.compare.read_text())
        )
        return
    if not args.root:
        parser.error("--root is required for device execution")
    if not 1 <= args.repeat <= 4 or (args.restart_at and args.repeat > 1):
        parser.error("Choose 1-4 repetitions, or a separate one-shot restart check")
    if args.restart_at is not None and args.restart_at < 11:
        parser.error("Select a restart after L-BFGS admission")
    if args.steps < 3 or args.batch_size < 1:
        parser.error("at least 3 updates and positive batch size required")
    if args.upstream:
        for module, suffix in ((nvalchemi, ""), (nvalchemiops, "-ops")):
            expected = Path.home() / "codes" / f"nvalchemi-toolkit{suffix}-clean-main"
            if not Path(module.__file__).resolve().is_relative_to(expected.resolve()):
                raise RuntimeError(f"Unexpected upstream module {module.__file__}")
    if torch.cuda.device_count() != 1 or bool(torch.version.hip) == args.upstream:
        raise RuntimeError("Select a single HIP card locally or CUDA card upstream")
    torch.set_default_dtype(DTYPE)
    if digest(args.checkpoint) != MODEL_SHA:
        raise ValueError("MPA-0 checkpoint mismatch")
    paths = args.list.read_text().splitlines() if args.list else TRIO
    if not paths or any(not p for p in paths) or len(set(paths)) != len(paths):
        raise ValueError("Empty or duplicate CIF set")
    dataset = Crystals([args.root / name for name in paths])
    print(
        len(dataset),
        torch.cuda.get_device_name(),
        nvalchemi.__file__,
        nvalchemiops.__file__,
    )
    device = torch.device("cuda")
    if args.upstream:
        from types import SimpleNamespace
        from apps.relaxation.builders import build_model

        config = SimpleNamespace(
            model=SimpleNamespace(
                path=args.checkpoint, dtype="float64", enable_cueq=args.accelerated
            )
        )
        model = build_model(config, device)
        engine = "cueq" if args.accelerated else "e3nn"
    elif args.accelerated:
        from apps.relaxation.builders import configure_fasteq_runtime, _load_fasteq_mace

        configure_fasteq_runtime()
        model = _load_fasteq_mace(args.checkpoint, device, DTYPE)
        engine = "fasteq"
    else:
        raw = torch.load(args.checkpoint, weights_only=False, map_location=device)
        model = MACEWrapper(raw.to(device=device, dtype=DTYPE))
        engine = "e3nn"
    model.set_config("active_outputs", {"energy", "forces", "stress"})
    model.eval()
    for param in model.model.parameters():
        param.requires_grad_(False)
    if any(p.dtype != DTYPE for p in model.model.parameters() if p.is_floating_point()):
        raise RuntimeError("MPA-0 weights must be FP64")
    layers = sum(
        type(m).__module__.startswith("cuequivariance") for m in model.model.modules()
    )
    fast = sum(bool(getattr(m, "fast_inference", False)) for m in model.model.modules())
    print(engine, "cueq modules", layers, "FastEq layers", fast)
    if engine == "e3nn" and (layers or fast):
        raise RuntimeError("Unexpected accelerated model in control run")
    if (args.accelerated and not layers) or (engine == "fasteq" and not fast):
        raise RuntimeError("Requested inference engine not active")
    calls = 0

    def record_call(module, inputs, outputs):
        nonlocal calls
        calls += 1

    handle = model.register_forward_hook(record_call)
    try:
        for cycle in range(args.repeat):
            calls = 0
            result = run(model, dataset, args)
            result["model_calls"] = calls
            result["cycle"] = cycle
            save(result, args.output, cycle, args, engine, layers, fast, dataset)
    finally:
        handle.remove()


def save(result, path, cycle, args, engine, layers, fast, dataset):
    if cycle:
        path = path.with_name(f"{path.stem}.warm{cycle}{path.suffix}")
    result.update(
        engine=engine,
        cueq_modules=layers,
        fast_layers=fast,
        checkpoint=MODEL_SHA,
        sources=dataset.sources,
        torch=torch.__version__,
        gpu=torch.cuda.get_device_name(),
        upstream=args.upstream,
        budget=args.steps,
        capacity=args.batch_size,
    )
    path.write_text(json.dumps(result, allow_nan=False))
    print("output", path, "steps", len(result["trace"]), "ms", sum(result["step_ms"]))
    for key, row in result["final"].items():
        print(key, row["exit"], row["updates"], row["fmax"], row["stress_GPa"])


if __name__ == "__main__":
    main()
