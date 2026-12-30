# SPDX-License-Identifier: Apache-2.0
"""Single-band analytical NEB parity probe, also runnable on upstream via stdin."""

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
    """V=(x²-1)²+y²+z², one atom per image."""

    def __init__(self):
        super().__init__()
        self.model_config = ModelConfig(
            outputs=frozenset({"energy", "forces"}),
            autograd_outputs=frozenset(),
            autograd_inputs=frozenset(),
            neighbor_config=None,
            needs_pbc=False,
        )

    @property
    def embedding_shapes(self):
        return {}

    def compute_embeddings(self, data):
        return data

    def forward(self, batch):
        x, y, z = batch.positions.unbind(1)
        return {
            "energy": ((x.square() - 1).square() + y.square() + z.square())[:, None],
            "forces": torch.stack((4 * x * (1 - x.square()), -2 * y, -2 * z), dim=1),
        }


def optimize(
    device, upstream=False, climbing="immediate", steps=120, *, count_steps=False
):
    images = []
    for x, y in [(-1.0, 0.0), (-0.5, 0.0), (0.08, 0.12), (0.5, 0.0), (1.0, 0.0)]:
        pos = torch.tensor([[x, y, 0.0]], dtype=torch.float64, device=device)
        image = AtomicData(
            atomic_numbers=torch.tensor([3], device=device),
            positions=pos,
            energy=pos.new_zeros((1, 1)),
            forces=torch.zeros_like(pos),
        )
        image.add_node_property("velocities", torch.zeros_like(pos))
        images.append(image)
    path = Batch.from_data_list(images)
    path.set_group_layout(torch.zeros(5, dtype=torch.long, device=device))
    options = {} if upstream else {"backend": "torch_reference"}
    neb = NEB(
        model=DoubleWell().to(device).eval(),
        n_steps=steps,
        cache_engine=count_steps,
        climbing=ClimbingImageConfig(mode=climbing) if climbing else None,
        spring=1.0,
        fmax=1e-5,
        optimizer_kwargs={"device_type": device},
        **options,
    )
    result = neb.run(path)
    if count_steps:
        return result, neb._engine.step_count
    return result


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

    def timed(steps, *, record=True):
        torch.cuda.synchronize()
        start = perf_counter()
        batch, performed = optimize(
            "cuda", args.upstream, steps=steps, count_steps=True
        )
        torch.cuda.synchronize()
        elapsed = (perf_counter() - start) * 1000
        if steps == 120:
            assert (batch.status == 1).all()
            assert batch.forces.norm(dim=1).max() < 1e-5
            assert abs(batch.energy.max().item() - 1.0) < 1e-8
        if record:
            fields = (
                "positions",
                "forces",
                "energy",
                "force_mode",
                "status",
                "forward_link_length",
            )
            state = {field: getattr(batch, field).tolist() for field in fields}
            print("state", steps, json.dumps(state))
        print("steps", performed)
        print("ms", elapsed)
        return elapsed

    timed(1)
    timed(120)
    timed(10)
    print("warm median ms", median(timed(10, record=False) for _ in range(5)))


if __name__ == "__main__":
    main()
