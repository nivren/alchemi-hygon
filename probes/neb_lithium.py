# SPDX-License-Identifier: Apache-2.0
"""One Li vacancy hop in Li2O using the same MACE checkpoint on both hosts."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import nvalchemi
import nvalchemiops
import torch
from nvalchemi.data import AtomicData, Batch
from nvalchemi.dynamics import LBFGS
from nvalchemi.dynamics.base import DynamicsStage
from nvalchemi.dynamics.mep import (
    NEB,
    ClimbingImageConfig,
    IDPPModel,
    interpolate_paths,
    prepare_idpp_targets,
)
from nvalchemi.hooks import NeighborListHook

DTYPE = torch.float64
IMAGES = 5
MODEL_SHA = "75428afe3a1d7d8062e19bcaabd5c433623cabf308242ec9fb493e38604fb638"


def endpoints(device):
    from ase import Atoms

    # Primitive cell parameters and site order from mp-1960_Li2O.cif.
    primitive = Atoms(
        "Li2O",
        scaled_positions=[[0.75] * 3, [0.25] * 3, [0.0] * 3],
        cell=[
            3.29066929,
            3.29066917,
            3.29066900,
            59.99999165,
            59.99999290,
            59.99999982,
        ],
        pbc=True,
    )
    start = primitive.repeat((2, 2, 2))
    vacancy = start.positions[0].copy()
    del start[0]
    # Put the hopping Li (site 1 in replica 1,0,0) first in both images.
    start.positions[[0, 12]] = start.positions[[12, 0]]
    end = start.copy()
    end.positions[0] = vacancy

    def pack(atoms):
        return Batch.from_data_list([AtomicData.from_atoms(atoms, dtype=DTYPE)]).to(
            device
        )

    return pack(start), pack(end)


def profile(energy):
    energy = energy.flatten()
    if energy.numel() != IMAGES or not energy.isfinite().all():
        raise ValueError("Expected five finite MACE energies")
    peak = int(energy[1:-1].argmax()) + 1
    return peak, float(energy[peak] - energy[0]), float(energy[peak] - energy[-1])


def neighbors(model, options):
    return NeighborListHook(
        model.model_config.neighbor_config,
        skin=0,
        stage=DynamicsStage.BEFORE_COMPUTE,
        **options,
    )


def relax_endpoint(batch, model, options):
    batch.energy = batch.positions.new_zeros(1, 1)
    batch.forces = torch.zeros_like(batch.positions)
    optimizer = LBFGS(model, history_size=6, maxstep=0.1, device_type="cuda", **options)
    optimizer.register_hook(neighbors(model, options))
    for step in range(1, 101):
        optimizer.step(batch)
        fmax = batch.forces.norm(dim=1).max().item()
        if fmax < 0.01:
            return {"steps": step, "fmax": fmax, "energy": batch.energy.item()}
    raise RuntimeError(f"Endpoint failed to converge: {fmax}")


def run(model, options):
    start, end = endpoints("cuda")
    relaxed = [relax_endpoint(b, model, options) for b in (start, end)]
    if abs(relaxed[0]["energy"] - relaxed[1]["energy"]) > 1e-4:
        raise RuntimeError(f"Inequivalent vacancy endpoints: {relaxed}")
    linear = interpolate_paths(start, end, IMAGES)
    fixed = linear.positions.view(IMAGES, -1, 3)[[0, -1]].clone()
    hop = fixed[1, 0] - fixed[0, 0]
    if not 1.8 < hop.norm().item() < 2.4:
        raise RuntimeError("Li left the intended pair of sites during relaxation")

    def optimize(path, potential, threshold, climbing=None):
        path.energy = path.positions.new_zeros((IMAGES, 1))
        path.forces = torch.zeros_like(path.positions)
        path.velocities = torch.zeros_like(path.positions)
        workflow = NEB(
            model=potential,
            neighbor_hooks=[neighbors(model, options)] if climbing else [],
            climbing=climbing,
            spring=1.0,
            fmax=threshold,
            n_steps=250,
            cache_engine=True,
            optimizer_kwargs={"device_type": "cuda"},
            **options,
        )
        result = workflow.run(path)
        fmax = result.forces.norm(dim=1).max().item()
        status = result.status.flatten().tolist()
        steps = workflow._engine.step_count
        if status != [2 if climbing else 1] * IMAGES or not fmax < threshold:
            raise RuntimeError(f"Unconverged band: {steps=} {status=} {fmax=}")
        if not torch.equal(result.positions.view(IMAGES, -1, 3)[[0, -1]], fixed):
            raise RuntimeError("Endpoint drift")
        return result, {"steps": steps, "fmax": fmax, "status": status}

    initial, idpp = optimize(
        prepare_idpp_targets(linear.clone()), IDPPModel().cuda(), 0.005
    )
    linear.positions.copy_(initial.positions)
    band, neb = optimize(linear, model, 0.02, ClimbingImageConfig(regular_fmax=0.05))
    peak, forward, reverse = profile(band.energy)
    modes = band.force_mode.flatten().tolist()
    links = band.forward_link_length.flatten()[:-1]
    if not torch.equal(
        band.atomic_numbers.view(IMAGES, -1), start.atomic_numbers.expand(IMAGES, -1)
    ):
        raise RuntimeError("Image atom ordering changed")
    moving = band.positions.view(IMAGES, -1, 3)[:, 0]
    progress = ((moving - fixed[0, 0]) @ hop) / hop.square().sum()
    if not (progress.diff() > 0).all():
        raise RuntimeError("Li image order reversed")
    if modes != [0, 1, 2, 1, 0] or peak != 2 or min(forward, reverse) <= 0:
        raise RuntimeError(f"Unexpected peak: {modes=} {peak=} {forward=} {reverse=}")
    if not ((links > 0) & links.isfinite()).all():
        raise RuntimeError("Invalid path length")
    torch.testing.assert_close(
        band.energy.flatten()[[0, -1]],
        band.energy.new_tensor([b["energy"] for b in relaxed]),
        atol=1e-8,
        rtol=0,
    )
    return {
        "endpoints": relaxed,
        "idpp": idpp,
        "neb": neb,
        "modes": modes,
        "links": links.tolist(),
        "progress": progress.tolist(),
        "peak": peak,
        "forward": forward,
        "reverse": reverse,
        "energy": band.energy.flatten().tolist(),
        "positions": band.positions.tolist(),
        "forces": band.forces.tolist(),
    }


def periodic_endpoint(endpoint, shift):
    """Translate only the moving Li by a lattice vector of the full supercell."""
    fractional = torch.linalg.solve(endpoint.cell[0].T, shift)
    if not torch.allclose(fractional, fractional.round(), atol=1e-12, rtol=0):
        raise ValueError("Periodic images require integer supercell translations")
    other = endpoint.clone()
    other.positions[0] += shift
    return other


def check_periodic_images(model, options):
    """Separate the choice of periodic representative from endpoint relaxation."""
    start, end = endpoints("cuda")
    cell = end.cell[0]

    def compare(site, initial, final, shifts):
        direct = interpolate_paths(initial, final, IMAGES).positions.view(IMAGES, -1, 3)
        for shift in shifts:
            other = periodic_endpoint(final, shift)
            band = interpolate_paths(initial, other, IMAGES).positions.view_as(direct)
            interior_error = (band[1:-1] - direct[1:-1]).abs().max().item()
            print("interior", site, shift.tolist(), interior_error)
            for trial in range(2):
                image = other.clone()
                before = image.positions.clone()
                result = relax_endpoint(image, model, options)
                drift = (image.positions - before).norm(dim=1).max().item()
                print("endpoint", trial, result, drift)

    zero = cell[0] * 0
    compare(
        "replica",
        start,
        end,
        (zero, -cell[0], cell[0], -cell[1], -cell[2], -cell.sum(0)),
    )

    # Reconstruct the earlier hop from the second Li in the original cell.
    # Keep the vacancy fixed. Half the supercell sum would hit occupied Li 20.
    start.positions[[0, 12]] = start.positions[[12, 0]]
    end = start.clone()
    end.positions[0] = 0.375 * cell.sum(0)
    compare("origin", start, end, (zero, -cell.sum(0), -cell[0], -cell[1], -cell[2]))


def main():
    from nvalchemi.models.mace import MACEWrapper

    parser = argparse.ArgumentParser()
    parser.add_argument("--upstream", action="store_true")
    parser.add_argument("--repeat", type=int, default=2)
    parser.add_argument("--check-images", action="store_true")
    args = parser.parse_args()
    if args.repeat < 0:
        parser.error("--repeat must be nonnegative")
    for package, part, suffix in (
        (nvalchemi, "framework", ""),
        (nvalchemiops, "ops", "-ops"),
    ):
        root = (
            Path.home() / "codes" / f"nvalchemi-toolkit{suffix}-clean-main"
            if args.upstream
            else Path(__file__).resolve().parents[1] / "packages" / part
        )
        path = Path(package.__file__).resolve()
        print(path)
        if not path.is_relative_to(root.resolve()):
            raise RuntimeError(f"Expected {root}")
    if torch.cuda.device_count() != 1 or bool(torch.version.hip) == args.upstream:
        raise RuntimeError("Select one HIP card locally or one CUDA card upstream")
    print(torch.cuda.get_device_name(), torch.__version__, torch.version.hip)
    torch.set_default_dtype(DTYPE)
    checkpoint = Path.home() / ".cache/mace/mace-mpa-0-medium.model"
    if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != MODEL_SHA:
        raise ValueError("MPA-0 checkpoint mismatch")
    t0 = perf_counter()
    raw = torch.load(checkpoint, weights_only=False, map_location="cpu")
    model = MACEWrapper(raw.double()).cuda().eval().requires_grad_(False)
    model.set_config("active_outputs", {"energy", "forces"})
    if any(
        getattr(m, "fast_inference", False)
        or type(m).__module__.startswith("cuequivariance")
        for m in model.modules()
    ):
        raise RuntimeError("Expected ordinary e3nn")
    torch.cuda.synchronize()
    print("model load s", perf_counter() - t0, MODEL_SHA)
    options = {} if args.upstream else {"backend": "torch_reference"}
    if args.check_images:
        check_periodic_images(model, options)
        return
    calls = 0

    def count(module, inputs, output):
        nonlocal calls
        calls += 1

    model.register_forward_hook(count)
    times = []
    for cycle in range(args.repeat + 1):
        calls = 0
        torch.cuda.synchronize()
        start = perf_counter()
        result = run(model, options)
        torch.cuda.synchronize()
        seconds = perf_counter() - start
        result["calls"] = calls
        print(
            "run",
            cycle,
            seconds,
            {k: v for k, v in result.items() if k not in ("positions", "forces")},
        )
        if cycle == 0:
            print("state", json.dumps(result, allow_nan=False))
        else:
            times.append(seconds)
    if times:
        print("warm median s", median(times))


if __name__ == "__main__":
    main()
