# SPDX-License-Identifier: Apache-2.0
"""Forward-only Torch reductions for packed minimum-energy paths."""

import torch


def path_energy_stats(
    image_energies: torch.Tensor,
    path_ptr: torch.Tensor,
    endpoint_reference_energy: torch.Tensor,
    highest_interior_energy: torch.Tensor,
    highest_interior_image_idx: torch.Tensor,
) -> None:
    """Reduce packed paths into independent preallocated output buffers."""
    outputs = (
        endpoint_reference_energy,
        highest_interior_energy,
        highest_interior_image_idx,
    )
    inputs = (image_energies, path_ptr)
    if any(t.requires_grad for t in (*inputs, *outputs)):
        raise ValueError("path energy statistics do not support gradients")
    for i, out in enumerate(outputs):
        start = out.data_ptr()
        end = start + out.nbytes
        for other in (*inputs, *outputs[:i]):
            if start < other.data_ptr() + other.nbytes and other.data_ptr() < end:
                raise ValueError("path energy output buffers must not overlap")

    starts, stops = path_ptr[:-1].long(), path_ptr[1:].long()
    lengths = stops - starts
    n = image_energies.numel()
    valid = (starts[0] == 0) & (stops[-1] == n) & (lengths >= 3).all()
    if not valid:
        raise ValueError("path_ptr must span all images with at least three per path")
    if not torch.isfinite(image_energies).all():
        raise ValueError("image_energies must be finite")

    idx = torch.arange(n, device=image_energies.device)
    group = torch.repeat_interleave(lengths, output_size=n)
    interior = (idx > starts[group]) & (idx < stops[group] - 1)
    torch.minimum(
        image_energies[starts], image_energies[stops - 1], out=endpoint_reference_energy
    )
    highest_interior_energy.scatter_reduce_(
        0,
        group,
        image_energies.masked_fill(~interior, -torch.inf),
        reduce="amax",
        include_self=False,
    )
    # Taking the smallest packed index makes the tie rule independent of lane order.
    peak = interior & (image_energies == highest_interior_energy[group])
    highest_interior_image_idx.scatter_reduce_(
        0,
        group,
        torch.where(peak, idx, n).int(),
        reduce="amin",
        include_self=False,
    )


def neb_forces(
    displacements: torch.Tensor,
    physical_forces: torch.Tensor,
    energies: torch.Tensor,
    spring_constants: torch.Tensor,
    modes: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Improved-tangent NEB on one band with minimum-image forward links.

    Displacements are [images-1, atoms, 3]. Mode 0 passes endpoint forces
    through, 1 projects regular forces and 2 reverses the parallel force.
    The framework applies fixed-atom masks before and after this operation.
    """
    if physical_forces.ndim != 3 or physical_forces.shape[-1] != 3:
        raise ValueError("expected physical forces of shape [images, atoms, 3]")
    images, atoms, _ = physical_forces.shape
    if images < 3 or atoms < 1:
        raise ValueError("NEB requires at least three images and one atom")
    if (
        displacements.shape != (images - 1, atoms, 3)
        or energies.shape != (images,)
        or spring_constants.shape != (images - 1,)
        or modes.shape != (images,)
    ):
        raise ValueError("incompatible NEB image or link shape")
    if modes.dtype not in (torch.int32, torch.int64) or modes.device != energies.device:
        raise ValueError("expected integer modes on the energy device")
    if energies.dtype not in (torch.float32, torch.float64):
        raise ValueError("expected float32 or float64")
    if energies.device.type not in {"cuda", "cpu"}:
        raise ValueError("NEB requires CPU or CUDA/HIP tensors")
    for tensor in (physical_forces, displacements, energies, spring_constants):
        if tensor.dtype != energies.dtype or tensor.device != energies.device:
            raise ValueError("NEB floating inputs must share dtype and device")
        if tensor.requires_grad:
            raise ValueError("NEB forces do not support gradients")
        if not torch.isfinite(tensor).all():
            raise ValueError("NEB inputs must be finite")
    interior = modes[1:-1]
    if not (
        (modes[0] == 0) & (modes[-1] == 0) & ((interior == 1) | (interior == 2)).all()
    ):
        raise ValueError("invalid NEB endpoint or interior mode")

    # Improved tangents use the steeper side at extrema, biased toward
    # the higher energy neighbor. Strict comparisons preserve plateau ties.
    delta = energies.diff()
    forward, backward = delta[1:], delta[:-1]
    rising = (forward > 0) & (backward > 0)
    falling = (forward < 0) & (backward < 0)
    high = torch.maximum(forward.abs(), backward.abs())
    low = torch.minimum(forward.abs(), backward.abs())
    higher_next = energies[2:] > energies[:-2]
    plus = torch.where(
        rising, 1.0, torch.where(falling, 0.0, torch.where(higher_next, high, low))
    )
    minus = torch.where(
        falling, 1.0, torch.where(rising, 0.0, torch.where(higher_next, low, high))
    )

    lengths = torch.linalg.vector_norm(displacements, dim=(1, 2))
    ahead, behind = displacements[1:], displacements[:-1]
    tangent = plus[:, None, None] * ahead + minus[:, None, None] * behind
    norm = torch.linalg.vector_norm(tangent, dim=(1, 2))
    scale = plus * lengths[1:] + minus * lengths[:-1]
    rtol = 1e-6 if energies.dtype == torch.float32 else 1e-12
    longer = torch.where((lengths[1:] >= lengths[:-1])[:, None, None], ahead, behind)
    tangent = torch.where((norm <= rtol * scale)[:, None, None], longer, tangent)
    norm = torch.linalg.vector_norm(tangent, dim=(1, 2), keepdim=True)
    unit = tangent / torch.where(norm > 0, norm, 1.0)

    forces = physical_forces[1:-1]
    parallel = (forces * unit).sum(dim=(1, 2))
    tension = (spring_constants * lengths).diff()
    correction = torch.where(interior == 2, -2 * parallel, tension - parallel)
    result = physical_forces.clone()
    result[1:-1] = torch.where(norm > 0, forces + correction[:, None, None] * unit, 0.0)
    return result, lengths
