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
    """Project validated equal-size paths, packing only within-band links."""
    layout = batch.group_layout
    sizes = layout.num_graphs_per_group
    counts = batch.num_nodes_per_graph
    if not (sizes == sizes[0]).all() or not (counts == counts[0]).all():
        raise ValueError("torch_reference requires equal image and atom counts")
    selection = resolve_backend(
        "torch_reference",
        operation="neb_forces",
        device=batch.positions.device,
        dtype=batch.positions.dtype,
    )
    paths = layout.num_groups
    images = batch.num_graphs // paths
    positions = batch.positions.reshape(paths, images, -1, 3)
    links = positions.diff(dim=1)
    path_idx = torch.arange(paths, device=links.device).repeat_interleave(
        (images - 1) * positions.shape[2]
    )
    links = minimum_image_displacement(links.reshape(-1, 3), path_idx, prepared=mic)
    launch = load_entrypoint(selection, "neb_forces")
    # Ops validates endpoint modes and forms tangents for one band per call.
    forces = batch.physical_forces.reshape_as(positions)
    energies = batch.energy.reshape(paths, images)
    springs = spring_constants.reshape(paths, images - 1)
    modes = batch.force_mode.reshape(paths, images)
    effective = torch.empty_like(forces)
    lengths = torch.empty_like(springs)
    for i, band in enumerate(links.reshape_as(positions[:, :-1])):
        effective[i], lengths[i] = launch(
            band, forces[i], energies[i], springs[i], modes[i]
        )
    return effective.reshape_as(batch.positions), lengths.flatten()
