# SPDX-License-Identifier: Apache-2.0
"""Direct fixed/variable cell MACE relaxation using a single L-BFGS optimizer."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import nvalchemi
import nvalchemiops
import torch
from ase.io import read
from nvalchemi.data import AtomicData
from nvalchemi.dynamics import LBFGS, LBFGSVariableCell
from nvalchemi.dynamics.base import DynamicsStage
from nvalchemi.dynamics.hooks.cell_align import AlignCellHook
from nvalchemi.dynamics.sampler import SizeAwareSampler
from nvalchemi.hooks import NeighborListHook
from nvalchemi.models.mace import MACEWrapper

GPA = 160.21766208
TRIO = ("mp-1222651_Li2MgGe.cif", "mp-998591_LiSnCl3.cif", "mp-1096278_NaLiTl2.cif")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Inputs:
    def __init__(self, paths, dtype):
        self.rows = []
        self.sources = []
        for i, path in enumerate(paths):
            atoms = read(path)
            if not atoms.pbc.all() or atoms.get_volume() <= 0:
                raise ValueError(path)
            data = AtomicData.from_atoms(atoms, dtype=dtype)
            data.forces = torch.zeros_like(data.positions)
            data.stress = data.positions.new_zeros(1, 3, 3)
            data.energy = data.positions.new_zeros(1, 1)
            data.add_system_property("source_index", torch.tensor([[i]]))
            self.rows.append(data)
            self.sources.append(
                {"name": path.name, "atoms": len(atoms), "sha256": digest(path)}
            )

    def __len__(self):
        return len(self.rows)

    def get_metadata(self, i):
        return self.rows[i].num_nodes, 0

    def __getitem__(self, i):
        return self.rows[i].clone(), {}


def metrics(batch, variable):
    norms = batch.forces.norm(dim=1)
    force = norms.new_zeros(batch.num_graphs).scatter_reduce_(
        0, batch.batch_idx.long(), norms, reduce="amax"
    )
    values = [batch.energy.flatten(), force]
    if variable:
        values.append(batch.stress.abs().amax((-1, -2)) * GPA)
    result = torch.stack(values, dim=1)
    if not torch.isfinite(result).all() or not (torch.linalg.det(batch.cell) > 0).all():
        raise ValueError("Invalid model output or cell")
    return result.tolist()


def snapshot(batch, i, row):
    start, end = batch.batch_ptr[i : i + 2].tolist()
    return {
        "energy_eV": row[0],
        "fmax": row[1],
        "stress_GPa": row[2] if len(row) > 2 else None,
        "positions": batch.positions[start:end].tolist(),
        "cell": batch.cell[i].tolist(),
        "forces": batch.forces[start:end].tolist(),
    }


def optimizer(model, sampler, args):
    options = {} if args.upstream else {"backend": "torch_reference"}
    cls = LBFGSVariableCell if args.variable else LBFGS
    dynamics = cls(
        model,
        history_size=6,
        maxstep=0.1,
        device_type="cuda",
        sampler=sampler,
        refill_frequency=1,
        **options,
    )
    if args.variable:
        dynamics.register_hook(AlignCellHook(**options))
    dynamics.register_hook(
        NeighborListHook(
            model.model_config.neighbor_config,
            skin=0,
            stage=DynamicsStage.BEFORE_COMPUTE,
            **options,
        )
    )
    return dynamics


def run(model, data, args):
    sampler = SizeAwareSampler(
        data,
        max_batch_size=args.batch_size,
        max_atoms=sum(s["atoms"] for s in data.sources),
    )
    batch = sampler.build_initial_batch().to("cuda")
    dynamics = optimizer(model, sampler, args)
    initial, final, times, trace = {}, {}, [], []
    updates = [0] * len(data)
    if args.resume:
        # Use only the trusted local checkpoint produced by this probe.
        saved = torch.load(args.resume, weights_only=False)
        if saved["signature"] != (
            data.sources,
            args.batch_size,
            args.steps,
            args.variable,
            args.upstream,
            args.double,
            args.model_sha,
        ):
            raise ValueError("Incompatible restart input")
        batch, sampler = saved["batch"], saved["sampler"]
        initial, final, trace, updates = saved["progress"]
        dynamics = optimizer(model, sampler, args)
        dynamics._ensure_state_initialized(batch)
        dynamics.load_state_dict(saved["optimizer"])
        dynamics._admission_initialized = True
        dynamics._forces_primed, dynamics._refill_pending = saved["priming"]
    offset = len(trace)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    while batch is not None:
        ids = batch.source_index.flatten().tolist()
        if len(set(ids)) != len(ids) or final.keys() & set(ids):
            raise RuntimeError(f"Repeated source {ids}")
        pending = getattr(batch, "reprime_pending", None)
        skip = pending.flatten().tolist() if pending is not None else [False] * len(ids)
        torch.cuda.synchronize()
        tick = perf_counter()
        dynamics.step(batch)
        torch.cuda.synchronize()
        times.append(1000 * (perf_counter() - tick))
        rows = metrics(batch, args.variable)
        iterations = dynamics._state.iteration.flatten().tolist()
        trace.append(
            {
                "ids": ids,
                "metrics": rows,
                "iteration": iterations,
                "skip": skip,
                "allocated": torch.cuda.memory_allocated(),
                "reserved": torch.cuda.memory_reserved(),
            }
        )
        for i, key in enumerate(ids):
            updates[key] += int(not skip[i])
            if iterations[i] != updates[key] - 1:
                raise RuntimeError((key, iterations[i], updates[key]))
            if key not in initial:
                initial[key] = snapshot(batch, i, rows[i])
            if skip[i]:
                continue
            converged = rows[i][1] < 0.01 and (not args.variable or rows[i][2] <= 0.1)
            if not converged and updates[key] < args.steps:
                continue
            final[key] = dict(
                snapshot(batch, i, rows[i]),
                updates=updates[key],
                exit="converged" if converged else "budget",
                tick=len(trace),
            )
            batch.status[i] = dynamics.exit_status
        if any(k in final for k in ids):
            batch = dynamics.refill_check(batch, dynamics.exit_status)
        if args.save_at == len(trace):
            if batch is None:
                raise ValueError("Checkpoint after exhaustion")
            payload = {
                "batch": batch,
                "sampler": sampler,
                "optimizer": dynamics.state_dict(),
                "priming": (dynamics._forces_primed, dynamics._refill_pending),
                "signature": (
                    data.sources,
                    args.batch_size,
                    args.steps,
                    args.variable,
                    args.upstream,
                    args.double,
                    args.model_sha,
                ),
                "progress": (initial, final, trace, updates),
            }
            with args.output.with_suffix(".pt").open("xb") as dst:
                torch.save(payload, dst)
            del payload
        if len(times) % 50 == 0:
            print(len(times), len(final), perf_counter() - start, flush=True)
        if len(times) > (args.steps + 1) * len(data):
            raise RuntimeError("No progress")
    torch.cuda.synchronize()
    if sorted(final) != list(range(len(data))):
        raise RuntimeError("Missing results")
    if args.save_at and args.save_at > len(trace):
        raise ValueError("Checkpoint not reached")
    return {
        "initial": initial,
        "final": final,
        "trace": trace,
        "step_ms": times,
        "resumed_at": offset,
        "wall_s": perf_counter() - start,
        "peak_bytes": torch.cuda.max_memory_allocated(),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--variable", action="store_true")
    p.add_argument(
        "--double", action="store_true", help="Use FP64 for fixed-cell diagnostics"
    )
    p.add_argument("--upstream", action="store_true")
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--list", type=Path)
    p.add_argument("--steps", type=int, default=500)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--repeat", type=int, default=1)
    p.add_argument(
        "--perturb-first",
        action="store_true",
        help="Add the measured same-input force difference only at the start of run four",
    )
    p.add_argument(
        "--controlled",
        action="store_true",
        help="Sort MACE edges and request deterministic Torch algorithms during an audit",
    )
    p.add_argument(
        "--audit",
        action="store_true",
        help="Capture early fixed-cell model inputs and forces",
    )
    restart = p.add_mutually_exclusive_group()
    restart.add_argument(
        "--save-at", type=int, help="Save after this tick and continue for comparison"
    )
    restart.add_argument(
        "--resume", type=Path, help="Trusted local checkpoint from --save-at"
    )
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.controlled and not args.audit:
        p.error("--controlled requires --audit")
    if args.perturb_first and (
        not args.controlled or args.repeat != 4 or args.steps != 32
    ):
        p.error(
            "Use --controlled --repeat 4 --steps 32 for the initial force intervention"
        )
    if args.audit and (args.variable or args.resume or args.save_at or args.steps < 32):
        p.error("Use a fresh fixed-cell batch with at least 32 steps for the audit")
    if (args.resume or args.save_at is not None) and (
        args.repeat != 1 or (args.save_at is not None and args.save_at < 1)
    ):
        p.error("Use a single run and a positive checkpoint tick")
    if min(args.steps, args.batch_size, args.repeat) < 1:
        p.error("positive limits required")
    if torch.cuda.device_count() != 1 or bool(torch.version.hip) == args.upstream:
        raise ValueError("Select a single HIP device locally or CUDA on upstream")
    for module, suffix in ((nvalchemi, ""), (nvalchemiops, "-ops")):
        print(module.__file__)
        if args.upstream:
            root = Path.home() / "codes" / f"nvalchemi-toolkit{suffix}-clean-main"
            if not Path(module.__file__).resolve().is_relative_to(root.resolve()):
                raise ValueError(module.__file__)
    dtype = torch.float64 if args.variable or args.double else torch.float32
    if args.audit:
        torch.manual_seed(42)
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    torch.set_default_dtype(dtype)
    name = "mace-mpa-0-medium.model" if args.variable else "MACE-OFF23_small.model"
    checkpoint = Path.home() / ".cache/mace" / name
    names = args.list.read_text().splitlines() if args.list else TRIO
    if (
        not names
        or len(names) != len(set(names))
        or any(Path(n).name != n for n in names)
    ):
        raise ValueError("Expected distinct CIF names")
    data = Inputs([args.root / n for n in names], dtype)
    if args.audit and len(data) != args.batch_size:
        p.error("Audit requires one full batch")
    args.model_sha = digest(checkpoint)
    raw = torch.load(checkpoint, weights_only=False, map_location="cpu")
    wrapper = MACEWrapper
    if args.controlled:
        from lbfgs_replay import controlled_wrapper

        torch.use_deterministic_algorithms(True)
        wrapper = controlled_wrapper(MACEWrapper)
    model = wrapper(raw.to(device="cuda", dtype=dtype))
    outputs = {"energy", "forces"}
    if args.variable:
        outputs.add("stress")
    model.set_config("active_outputs", outputs)
    model.eval()
    for param in model.model.parameters():
        param.requires_grad_(False)
        if param.is_floating_point() and param.dtype != dtype:
            raise ValueError("Unexpected weight dtype")
    calls = 0
    frames = []
    perturbation = None

    def count(module, inputs, outputs):
        nonlocal calls
        calls += 1
        if args.audit and calls <= 33:
            batch = inputs[0]
            if calls == 1 and perturbation is not None:
                outputs["forces"] = outputs["forces"] + perturbation
            frames.append(
                {
                    "x": batch.positions.detach().cpu().clone(),
                    "f": outputs["forces"].detach().cpu().clone(),
                    "ids": batch.source_index.flatten().tolist(),
                }
            )
            if calls == 1:
                frames[0]["inputs"] = {
                    k: v.detach().cpu() for k, v in module.adapt_input(batch).items()
                }

    model.register_forward_hook(count)
    for cycle in range(args.repeat):
        calls = 0
        frames.clear()
        result = run(model, data, args)
        result.update(
            sources=data.sources,
            checkpoint=args.model_sha,
            model_calls=calls,
            device=torch.cuda.get_device_name(),
            dtype=str(dtype),
            variable=args.variable,
            capacity=args.batch_size,
            budget=args.steps,
            upstream=args.upstream,
        )
        path = (
            args.output if not cycle else args.output.with_suffix(f".warm{cycle}.json")
        )
        if args.audit:
            from lbfgs_replay import audit

            result["audit"] = audit(model, frames, path, args.upstream)
            result["audit"]["perturbed"] = perturbation is not None
            if args.perturb_first and cycle == 2:
                import numpy as np

                with np.load(path.with_suffix(".npz")) as archive:
                    a, b = archive["native"]
                    perturbation = torch.from_numpy(a - b).to("cuda")
        path.write_text(json.dumps(result, allow_nan=False))
        print(
            path,
            calls,
            result["wall_s"],
            max(r["fmax"] for r in result["final"].values()),
            sum(r["exit"] == "converged" for r in result["final"].values()),
            flush=True,
        )


if __name__ == "__main__":
    main()
