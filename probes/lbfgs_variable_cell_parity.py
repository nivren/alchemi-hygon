# SPDX-License-Identifier: Apache-2.0
"""S9.5 public FIRE2 to L-BFGS trajectory and synchronized timing on both hosts."""

import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import torch

import nvalchemi
import nvalchemiops
from nvalchemi.data import AtomicData, Batch
from nvalchemi.dynamics import FIRE2VariableCell, FusedStage, LBFGSVariableCell
from nvalchemi.dynamics.base import ConvergenceHook
from nvalchemi.models.base import BaseModelMixin, ModelConfig


class ElasticTrap(BaseModelMixin):
    """Same analytic energy and row-cell stress as the S9.5 handoff test."""

    def __init__(self):
        self.model_config = ModelConfig(
            outputs=frozenset({"energy", "forces", "stress"}), supports_pbc=True
        )

    @property
    def embedding_shapes(self):
        return {}

    def compute_embeddings(self, data, **kwargs):
        return data

    def __call__(self, batch):
        h, x = batch.cell, batch.positions
        w = h.mT @ h
        w.index_add_(0, batch.batch_idx.long(), x.unsqueeze(-1) * x.unsqueeze(-2))
        vol = torch.linalg.det(h).abs()
        return {
            "energy": 0.5 * w.diagonal(dim1=-2, dim2=-1).sum(1) - 4 * vol.log(),
            "forces": -x,
            "stress": (w - 4 * torch.eye(3, dtype=x.dtype, device=x.device))
            / vol[:, None, None],
        }


def inputs(dtype):
    systems = []
    for i, n in enumerate((2, 3)):
        h = torch.tensor(
            [[2.2, 0, 0], [0.1, 2.1, 0], [0.03, -0.02, 2.3]], dtype=dtype
        ) * (1 + 0.05 * i)
        r = torch.arange(n * 3, dtype=dtype).reshape(n, 3) / 11 @ h
        systems.append(
            AtomicData(
                positions=r,
                atomic_numbers=torch.ones(n, dtype=torch.long),
                atomic_masses=torch.ones(n, dtype=dtype),
                velocities=torch.zeros_like(r),
                forces=torch.zeros_like(r),
                stress=torch.zeros(1, 3, 3, dtype=dtype),
                energy=torch.zeros(1, 1, dtype=dtype),
                cell=h[None],
                pbc=torch.ones(1, 3, dtype=torch.bool),
            )
        )
    return systems


def workflow(upstream, *, relax=False):
    if upstream:
        from apps.relaxation.builders import VARIABLE_CELL_OPTIMIZERS

        fire = VARIABLE_CELL_OPTIMIZERS["fire2"]
        lbfgs = VARIABLE_CELL_OPTIMIZERS["lbfgs"]
        options = {}
    else:
        fire, lbfgs = FIRE2VariableCell, LBFGSVariableCell
        options = {"backend": "torch_reference"}
    warm = fire(ElasticTrap(), dt=0.05, n_steps=3, device_type="cuda", **options)
    if relax:
        options["convergence_hook"] = ConvergenceHook(
            criteria=[
                {
                    "key": "forces",
                    "threshold": 1e-4,
                    "reduce_op": "norm",
                    "reduce_dims": -1,
                },
                {
                    "key": "stress",
                    "threshold": 1e-4,
                    "custom_op": lambda x: x.abs().amax((-1, -2)) <= 1e-4,
                },
            ],
            source_status=0,
            target_status=1,
        )
    else:
        options.update(maxstep=0.09, n_steps=5)
    refine = lbfgs(ElasticTrap(), history_size=3, device_type="cuda", **options)
    return FusedStage([(0, warm), (1, refine)], device_type="cuda"), refine


def trajectory(systems, upstream):
    batch = Batch.from_data_list(systems).to("cuda")
    stage, refine = workflow(upstream)
    frames = []
    for _ in range(8):
        stage.step(batch)
        frame = {
            key: getattr(batch, key).flatten().tolist()
            for key in ("positions", "cell", "energy", "forces", "stress", "status")
        }
        for key in ("iteration", "end", "history_count", "n_loop"):
            frame[key] = refine._state[key].flatten().tolist()
        frames.append(frame)
    if frames[-1]["status"] != [2, 2] or frames[-1]["history_count"] != [3, 3]:
        raise RuntimeError("Unexpected stage exit or history length")
    return frames


def relaxation(systems, upstream):
    stage, _ = workflow(upstream, relax=True)
    batch = Batch.from_data_list(systems).to("cuda")
    result = stage.run(batch, n_steps=50)
    fmax = result.forces.norm(dim=1).max().item()
    smax = result.stress.abs().max().item()
    if result.status.flatten().tolist() != [2, 2] or not (fmax < 1e-4 and smax < 1e-4):
        raise RuntimeError(f"Failed joint convergence: {fmax=} {smax=}")
    torch.testing.assert_close(
        result.cell, 2 * torch.eye(3, device="cuda", dtype=result.cell.dtype).expand_as(result.cell),
        atol=3e-4, rtol=0,
    )
    return {"steps": stage.step_count, "fmax": fmax, "smax": smax}


def benchmark(systems, upstream, expected):
    template = Batch.from_data_list(systems).to("cuda")
    samples = []
    for _ in range(11):
        batch = template.clone()
        stage, _refine = workflow(upstream)
        torch.cuda.synchronize()
        start = perf_counter()
        for _step in range(8):
            stage.step(batch)
        torch.cuda.synchronize()
        samples.append((perf_counter() - start) * 1000)
        if not (batch.status == 2).all().item():
            raise RuntimeError("Incomplete timed trajectory")
    # Each timed batch repeats the same ragged pair. Check every final system.
    repeats = len(systems) // 2
    for name in ("positions", "cell", "energy", "forces", "stress"):
        actual = getattr(batch, name).flatten().cpu()
        target = torch.tensor(expected[name], dtype=torch.float64).repeat(repeats)
        torch.testing.assert_close(actual, target, atol=1e-12, rtol=1e-11, msg=name)
    return samples[2:]


def compare(result, reference):
    for dtype in ("float32", "float64"):
        atol, rtol = (3e-6, 3e-5) if dtype == "float32" else (1e-12, 1e-11)
        errors = {}
        for step, (actual, expected) in enumerate(
            zip(result[dtype], reference[dtype], strict=True), 1
        ):
            for name, values in actual.items():
                if name in ("status", "iteration", "end", "history_count", "n_loop"):
                    if values != expected[name]:
                        raise ValueError(f"{dtype} step {step} {name} differs")
                    continue
                a = torch.tensor(values, dtype=torch.float64)
                b = torch.tensor(expected[name], dtype=torch.float64)
                torch.testing.assert_close(a, b, atol=atol, rtol=rtol, msg=f"{step} {name}")
                errors[name] = max(errors.get(name, 0), (a - b).abs().max().item())
        print(dtype, errors)
        if result["relax"][dtype]["steps"] != reference["relax"][dtype]["steps"]:
            raise ValueError(f"{dtype} convergence step differs")
    for count, samples in result["ms"].items():
        baseline = median(reference["ms"][count])
        print(count, "systems, median ms, upstream ms, ratio", median(samples),
              baseline, median(samples) / baseline)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--upstream", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--compare", type=Path, help="Compare existing output to upstream JSON")
    args = parser.parse_args()
    if args.compare:
        compare(json.loads(args.output.read_text()), json.loads(args.compare.read_text()))
        return
    if torch.cuda.device_count() != 1 or bool(torch.version.hip) == args.upstream:
        raise RuntimeError("Expose one CUDA device for upstream or one HIP device locally")
    result = {
        "device": str(torch.cuda.get_device_properties(0)),
        "torch": torch.__version__,
        "hip": torch.version.hip,
        "cuda": torch.version.cuda,
        "framework": nvalchemi.__file__,
        "ops": nvalchemiops.__file__,
        "ms": {},
        "relax": {},
    }
    print(result, flush=True)
    if args.upstream:
        for package, suffix in (("framework", ""), ("ops", "-ops")):
            root = Path.home() / "codes" / f"nvalchemi-toolkit{suffix}-clean-main"
            if not Path(result[package]).resolve().is_relative_to(root.resolve()):
                raise RuntimeError(f"Unexpected upstream import for {package}")
    for dtype in (torch.float32, torch.float64):
        key = str(dtype).split(".")[-1]
        result[key] = trajectory(inputs(dtype), args.upstream)
        result["relax"][key] = relaxation(inputs(dtype), args.upstream)
        print(key, result["relax"][key], flush=True)
    for count in (2, 256):
        samples = benchmark(
            inputs(torch.float64) * (count // 2), args.upstream, result["float64"][-1]
        )
        result["ms"][str(count)] = samples
        print(count, "systems, FP64 median ms", median(samples), flush=True)
    args.output.write_text(json.dumps(result, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
