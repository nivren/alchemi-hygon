# SPDX-License-Identifier: Apache-2.0
"""Two-band analytical NEB parity probe, also runnable on upstream via stdin."""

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
    """V=(x²-1)²+y²+z², plus a constrained spectator."""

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
        x, y, z = batch.positions[::2].unbind(1)
        force = torch.stack((4 * x * (1 - x.square()), -2 * y, -2 * z), dim=1)
        # The spectator experiences a real force before the fixed mask.
        spectator = batch.positions[1::2]
        return {
            "energy": (
                (x.square() - 1).square()
                + y.square()
                + z.square()
                + spectator.square().sum(1)
            )[:, None],
            "forces": torch.stack((force, -2 * spectator), 1).flatten(0, 1),
        }


def optimize(
    device,
    ids=(0, 1),
    climbing="immediate",
    steps=250,
    *,
    upstream=False,
    perturb=False,
    trace=None,
):
    images = []
    for source in ids:
        xs = ([-1.0, -0.5, 0.08, 0.5, 1.0], [-0.55, -0.06, 0.39, 0.84, 1.3])[source]
        for index, x in enumerate(xs):
            y = 0.12 if index == 2 else 0.0
            if source == 1 and perturb and index == 1:
                y += 0.08
            pos = torch.tensor(
                [[x, y, 0.0], [0.0, 0.0, 1.0]], dtype=torch.float64, device=device
            )
            image = AtomicData(
                atomic_numbers=torch.tensor([3, 8], device=device),
                positions=pos,
                cell=(8 + source) * torch.eye(3, device=device, dtype=pos.dtype)[None],
                pbc=torch.ones((1, 3), device=device, dtype=torch.bool),
                energy=pos.new_zeros((1, 1)),
                forces=torch.zeros_like(pos),
            )
            image.add_node_property("velocities", torch.zeros_like(pos))
            images.append(image)
    path = Batch.from_data_list(images)
    path.set_group_layout(torch.arange(len(ids), device=device).repeat_interleave(5))
    model = DoubleWell().to(device).eval()
    if trace is not None:

        def capture(module, args):
            trace.append(args[0].positions.clone())

        model.register_forward_pre_hook(capture)
    neb = NEB(
        model=model,
        n_steps=steps,
        cache_engine=True,
        fixed_atom_indices={i: [1] for i in range(len(ids))},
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
    args = parser.parse_args()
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
        torch.cuda.synchronize()
        start = perf_counter()
        batch, performed = optimize(
            "cuda", climbing=mode, steps=steps, upstream=args.upstream, trace=frames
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
            energies = batch.energy.reshape(2, 5)
            peaks = energies[:, 1:-1].argmax(dim=1) + 1
            state["peaks"] = peaks.tolist()
            state["barriers"] = (
                energies.gather(1, peaks[:, None]) - energies[:, [0, 4]]
            ).tolist()
            print("state", mode, steps, json.dumps(state, allow_nan=False))
            if steps == 250:
                assert (batch.status == (2 if mode == "after_regular" else 1)).all()
                assert batch.forces.norm(dim=1).max() < 1e-5
                assert state["peaks"] == [2, 1]
        print("run", mode, steps, performed, elapsed)
        return elapsed

    for mode in (None, "immediate", "after_regular"):
        timed(mode, 1)
        timed(mode, 250)
    timed("immediate", 10, False)
    print("median ms", median(timed("immediate", 10, False) for _ in range(5)))


if __name__ == "__main__":
    main()
