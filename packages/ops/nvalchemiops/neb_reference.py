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
