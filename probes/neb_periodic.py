# SPDX-License-Identifier: Apache-2.0
"""Periodic constrained IDPP followed by climbing-image NEB, also on upstream."""

import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import nvalchemi
import nvalchemiops
import torch
from nvalchemi.data import AtomicData, Batch
from nvalchemi.dynamics.mep import (
    NEB,
    ClimbingImageConfig,
    IDPPModel,
    interpolate_paths,
    prepare_idpp_targets,
)
from nvalchemi.models.base import BaseModelMixin, ModelConfig


class PairWell(torch.nn.Module, BaseModelMixin):
    """Local double well in minimum-image coordinates relative to a frozen site."""

    def __init__(self):
        super().__init__()
        self.model_config = ModelConfig(
            outputs=frozenset({"energy", "forces"}),
            autograd_outputs=frozenset(),
            autograd_inputs=frozenset(),
            neighbor_config=None,
            supports_pbc=True,
            needs_pbc=True,
        )

    @property
    def embedding_shapes(self):
        return {}

    def compute_embeddings(self, data):
        return data

    def forward(self, batch):
        delta = batch.positions[::2] - batch.positions[1::2]
        delta = delta - 8 * (delta / 8).round()
        x, y, z = delta.unbind(1)
        y = y - 1
        force = torch.stack((4 * x * (1 - x.square()), -2 * y, -2 * z), dim=1)
        return {
            "energy": ((x.square() - 1).square() + y.square() + z.square())[:, None],
            "forces": torch.stack((force, -force), dim=1).reshape(-1, 3),
        }


def endpoint(x, device):
    image = AtomicData(
        positions=torch.tensor(
            [[x, 1, 0], [0, 0, 0]], dtype=torch.float64, device=device
        ),
        atomic_numbers=torch.tensor([3, 8], device=device),
        cell=8 * torch.eye(3, dtype=torch.float64, device=device)[None],
        pbc=torch.ones((1, 3), dtype=torch.bool, device=device),
    )
    return Batch.from_data_list([image])


def run_band(device, upstream=False, *, trace=None):
    linear = interpolate_paths(endpoint(7, device), endpoint(1, device), 5)
    options = {} if upstream else {"backend": "torch_reference"}

    def relax(path, model, climbing=None):
        path.energy = path.positions.new_zeros((5, 1))
        path.forces = torch.zeros_like(path.positions)
        path.velocities = torch.zeros_like(path.positions)
        if trace is not None:
            frames = []

            def capture(module, args):
                frames.append(args[0].positions.clone())

            model.register_forward_pre_hook(capture)
        neb = NEB(
            model=model.to(device).eval(),
            n_steps=300,
            cache_engine=True,
            fixed_atom_indices={0: [1]},
            climbing=climbing,
            spring=1.0,
            fmax=1e-5,
            optimizer_kwargs={"device_type": device},
            **options,
        )
        result = neb.run(path)
        if trace is not None:
            trace.append((neb._engine.step_count, torch.stack(frames)))
        return result

    initial = relax(prepare_idpp_targets(linear.clone()), IDPPModel())
    if not (initial.status == 1).all():
        raise RuntimeError("IDPP failed to converge")
    fresh = linear.clone()
    fresh.positions.copy_(initial.positions)
    final = relax(fresh, PairWell(), ClimbingImageConfig(mode="immediate"))
    return linear, initial, final


def validate(bands, trace):
    linear, initial, final = bands
    fixed = torch.tensor(
        [True, True, False, True, False, True, False, True, True, True],
        device=linear.device,
    )
    for path, (steps, frames) in zip((initial, final), trace, strict=True):
        assert steps > 1 and (path.status == 1).all()
        assert path.forces.norm(dim=1).max() < 1e-5
        assert torch.equal(path.neb_fixed_node_mask, fixed)
        assert torch.equal(path.positions[fixed], linear.positions[fixed])
        assert not path.forces[fixed].any() and not path.velocities[fixed].any()
        assert torch.equal(
            frames[:, fixed], linear.positions[fixed].expand(len(frames), -1, -1)
        )
        links = frames[:, ::2].diff(dim=1)
        links = links - 8 * (links / 8).round()
        assert (links[:, :, 0] > 0).all()
        assert (links.norm(dim=-1) < 1).all()
    torch.testing.assert_close(trace[1][1][0], initial.positions)
    assert abs(initial.positions[4, 1].item() - 2**0.5) < 1e-4
    assert abs((final.energy.max() - final.energy[0]).item() - 1) < 1e-8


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

    def timed(trace=None):
        torch.cuda.synchronize()
        start = perf_counter()
        bands = run_band("cuda", args.upstream, trace=trace)
        torch.cuda.synchronize()
        elapsed = (perf_counter() - start) * 1000
        print("ms", elapsed)
        if trace is not None:
            validate(bands, trace)
            for path, (steps, frames) in zip(bands[1:], trace, strict=True):
                fields = (
                    "positions",
                    "forces",
                    "energy",
                    "force_mode",
                    "status",
                    "forward_link_length",
                )
                state = {field: getattr(path, field).tolist() for field in fields}
                print("state", steps, json.dumps(state))
                print("trajectory", steps, json.dumps(frames[:, ::2].tolist()))
        return elapsed

    timed([])
    timed()
    print("warm median ms", median(timed() for _ in range(5)))


if __name__ == "__main__":
    main()
