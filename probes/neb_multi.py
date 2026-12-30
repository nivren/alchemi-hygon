# SPDX-License-Identifier: Apache-2.0
"""Grouped analytical NEB parity probe, also runnable on upstream via stdin."""

import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import nvalchemi
import nvalchemiops
import torch
from nvalchemi.data import AtomicData, Batch
from nvalchemi.dynamics.mep import NEB, ClimbingImageConfig
from nvalchemi.models.base import BaseModelMixin, ModelConfig


class DoubleWell(torch.nn.Module, BaseModelMixin):
    """V=(x²-1)²+y²+z², plus constrained spectators."""

    def __init__(self):
        super().__init__()
        self.model_config = ModelConfig(
            outputs=frozenset({"energy", "forces"}),
            autograd_outputs=frozenset(),
            autograd_inputs=frozenset(),
            neighbor_config=None,
            needs_pbc=True,
            supports_pbc=True,
        )

    @property
    def embedding_shapes(self):
        return {}

    def compute_embeddings(self, data):
        return data

    def forward(self, batch):
        moving = batch.batch_ptr[:-1].long()
        x, y, z = batch.positions[moving].unbind(1)
        forces = -2 * batch.positions
        forces[moving, 0] = 4 * x * (1 - x.square())
        # Every non-moving atom is constrained, with a nonzero physical force.
        spectator = batch.positions.square().sum(1)
        spectator[moving] = 0
        energy = (x.square() - 1).square() + y.square() + z.square()
        energy.index_add_(0, batch.batch_idx.long(), spectator)
        return {"energy": energy[:, None], "forces": forces}


# (image coordinates, atoms per image). The three-image path starts at the saddle.
BANDS = (
    ([-1.0, -0.5, 0.08, 0.5, 1.0], 2),
    ([-0.55, -0.06, 0.39, 0.84, 1.3], 2),
    ([-1.0, 0.0, 1.0], 1),
    ([-0.55, -0.24, 0.06, 0.375, 0.68, 0.99, 1.3], 3),
)
MIXED = (2, 0, 3)


def optimize(
    device,
    ids=(0, 1),
    climbing="immediate",
    steps=250,
    *,
    upstream=False,
    perturb=False,
    trace=None,
    history=None,
):
    images = []
    groups = []
    fixed = {}
    for group, source in enumerate(ids):
        xs, atoms = BANDS[source]
        groups.extend([group] * len(xs))
        if atoms > 1:
            fixed[group] = list(range(1, atoms))
        for index, x in enumerate(xs):
            y = 0.12 if index == 2 and source != 2 else 0.0
            if source in (1, 3) and perturb and index == 1:
                y += 0.08
            pos = torch.tensor(
                [[x, y, 0.0]] + [[0.0, 0.0, float(i)] for i in range(1, atoms)],
                dtype=torch.float64,
                device=device,
            )
            image = AtomicData(
                atomic_numbers=torch.tensor([3] + [8] * (atoms - 1), device=device),
                positions=pos,
                cell=(8 + source) * torch.eye(3, device=device, dtype=pos.dtype)[None],
                pbc=torch.ones((1, 3), device=device, dtype=torch.bool),
                energy=pos.new_zeros((1, 1)),
                forces=torch.zeros_like(pos),
            )
            image.add_node_property("velocities", torch.zeros_like(pos))
            images.append(image)
    path = Batch.from_data_list(images)
    path.set_group_layout(torch.tensor(groups, device=device))
    model = DoubleWell().to(device).eval()
    if trace is not None:

        def capture(module, args):
            batch = args[0]
            trace.append(batch.positions.clone())
            if history is not None:
                history.append(
                    torch.stack((batch.status.flatten(), batch.force_mode.flatten()))
                )

        model.register_forward_pre_hook(capture)
    neb = NEB(
        model=model,
        n_steps=steps,
        cache_engine=True,
        fixed_atom_indices=fixed or None,
        climbing=(
            ClimbingImageConfig(regular_fmax=0.04)
            if climbing == "after_regular"
            else ClimbingImageConfig(mode=climbing)
            if climbing
            else None
        ),
        spring=1.0,
        fmax=1e-5,
        optimizer_kwargs={"device_type": device},
        **({} if upstream else {"backend": "torch_reference"}),
    )
    result = neb.run(path)
    return result, neb._engine.step_count


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--upstream", action="store_true")
    parser.add_argument(
        "--mixed", action="store_true", help="Run 3x1, 5x2 and 7x3 paths"
    )
    args = parser.parse_args()
    ids = MIXED if args.mixed else (0, 1)
    for package, component, suffix in (
        (nvalchemi, "framework", ""),
        (nvalchemiops, "ops", "-ops"),
    ):
        path = Path(package.__file__).resolve()
        print(path)
        if args.upstream:
            expected = Path.home() / "codes" / f"nvalchemi-toolkit{suffix}-clean-main"
        else:
            expected = Path(__file__).resolve().parents[1] / "packages" / component
        if not path.is_relative_to(expected):
            raise RuntimeError(f"expected imports from {expected}")
    assert torch.cuda.device_count() == 1
    print(torch.__version__, torch.version.hip, torch.cuda.get_device_name())

    def timed(mode, steps, record=True):
        frames = [] if record else None
        history = [] if record and args.mixed else None
        torch.cuda.synchronize()
        start = perf_counter()
        batch, performed = optimize(
            "cuda",
            ids,
            climbing=mode,
            steps=steps,
            upstream=args.upstream,
            trace=frames,
            history=history,
        )
        torch.cuda.synchronize()
        elapsed = (perf_counter() - start) * 1000
        if record:
            fields = (
                "positions",
                "forces",
                "energy",
                "force_mode",
                "status",
                "forward_link_length",
            )
            state = {key: getattr(batch, key).tolist() for key in fields}
            state["steps"] = performed
            state["frames"] = torch.stack(frames).tolist()
            if history is not None:
                state["history"] = torch.stack(history).tolist()
                state["image_ptr"] = batch.group_layout.group_ptr.tolist()
                state["atom_ptr"] = batch.batch_ptr.tolist()
                for key in ("velocities", "physical_forces", "neb_fixed_node_mask"):
                    state[key] = getattr(batch, key).tolist()
            peaks, barriers = [], []
            counts = [len(BANDS[source][0]) for source in ids]
            for energy in batch.energy.flatten().split(counts):
                peak = 1 + int(energy[1:-1].argmax())
                peaks.append(peak)
                barriers.append((energy[peak] - energy[[0, -1]]).tolist())
            state["peaks"] = peaks
            state["barriers"] = barriers
            print("state", mode, steps, json.dumps(state, allow_nan=False))
            if steps == 250:
                assert (batch.status == (2 if mode == "after_regular" else 1)).all()
                assert batch.forces.norm(dim=1).max() < 1e-5
                assert peaks == ([1, 2, 2] if args.mixed else [2, 1])
        print("run", mode, steps, performed, elapsed)
        return elapsed

    for mode in (None, "immediate", "after_regular"):
        timed(mode, 1)
        timed(mode, 250)
    if args.mixed:
        timed("after_regular", 10)
    timed("immediate", 10, False)
    print("median ms", median(timed("immediate", 10, False) for _ in range(5)))


if __name__ == "__main__":
    main()
