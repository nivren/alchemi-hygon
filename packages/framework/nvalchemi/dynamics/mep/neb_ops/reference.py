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
    """Evaluate the improved tangent on one validated band using prepared MIC."""
    if batch.group_layout.num_groups != 1:
        raise ValueError("torch_reference NEB requires a single path")
    selection = resolve_backend(
        "torch_reference",
        operation="neb_forces",
        device=batch.positions.device,
        dtype=batch.positions.dtype,
    )
    positions = batch.positions.reshape(batch.num_graphs, -1, 3)
    links = positions.diff(dim=0)
    path_idx = torch.zeros(links.numel() // 3, dtype=torch.long, device=links.device)
    links = minimum_image_displacement(links.reshape(-1, 3), path_idx, prepared=mic)
    launch = load_entrypoint(selection, "neb_forces")
    effective, lengths = launch(
        links.reshape_as(positions[:-1]),
        batch.physical_forces.reshape_as(positions),
        batch.energy.reshape(-1),
        spring_constants,
        batch.force_mode,
    )
    return effective.reshape_as(batch.positions), lengths
