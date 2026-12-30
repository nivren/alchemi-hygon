# SPDX-License-Identifier: Apache-2.0
"""Framework geometry adapter for the Ops improved-tangent reference."""

import torch
from nvalchemiops.backend import resolve_backend
from nvalchemiops.executor import load_entrypoint

from nvalchemi.dynamics.mep._geometry import minimum_image_displacement


# AFTER_COMPUTE can still hold the model's grad-enabled position leaves.
# The projection consumes evaluated physical forces and is forward-only.
@torch.no_grad()
def reference_neb_forces(
    batch, *, spring_constants, path_energy_ref, path_energy_max, mic
):
    """Project each validated path using its own image, atom and spring spans."""
    # Only the two prefix sums are needed on the host for eager slicing.
    # validate_paths checks atom count and element order within each band.
    ptr = batch.group_layout.group_ptr.long()
    bounds = torch.stack((ptr, batch.batch_ptr[ptr]), dim=1).tolist()
    selection = resolve_backend(
        "torch_reference",
        operation="neb_forces",
        device=batch.positions.device,
        dtype=batch.positions.dtype,
    )
    launch = load_entrypoint(selection, "neb_forces")
    effective = torch.empty_like(batch.positions)
    lengths = torch.empty_like(spring_constants)
    energies = batch.energy.flatten()
    for group, (start, finish) in enumerate(zip(bounds, bounds[1:])):
        first, begin = start
        stop, end = finish
        images = stop - first
        positions = batch.positions[begin:end].reshape(images, -1, 3)
        links = positions.diff(dim=0)
        owners = torch.full(
            (links.numel() // 3,), group, dtype=torch.long, device=links.device
        )
        links = minimum_image_displacement(links.reshape(-1, 3), owners, prepared=mic)
        # The packed spring array omits each preceding path's terminal image.
        segments = slice(first - group, stop - group - 1)
        forces, band_lengths = launch(
            links.reshape_as(positions[:-1]),
            batch.physical_forces[begin:end].reshape_as(positions),
            energies[first:stop],
            spring_constants[segments],
            batch.force_mode[first:stop],
        )
        effective[begin:end] = forces.flatten(0, 1)
        lengths[segments] = band_lengths
    return effective, lengths
