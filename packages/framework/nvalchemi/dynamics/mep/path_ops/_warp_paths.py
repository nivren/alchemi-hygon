# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""PyTorch boundary for per-path energy reductions."""

from __future__ import annotations

import torch
import warp as wp
from nvalchemiops.torch._warp_op_helpers import (
    register_noop_fake,
    scoped_warp_stream,
    torch_custom_op,
)

from .paths import _get_path_energy_stats_overloads

_TORCH_TO_WP_SCALAR = {torch.float32: wp.float32, torch.float64: wp.float64}
_PATH_ENERGY_TILE_DIM = 32


@torch_custom_op(
    "nvalchemiops::path_energy_stats_out",
    mutates_args=(
        "endpoint_reference_energy",
        "highest_interior_energy",
        "highest_interior_image_idx",
    ),
)
def _path_energy_stats_out_op(
    image_energies: torch.Tensor,
    path_ptr: torch.Tensor,
    endpoint_reference_energy: torch.Tensor,
    highest_interior_energy: torch.Tensor,
    highest_interior_image_idx: torch.Tensor,
) -> None:
    """Launch path-energy reductions into caller-provided output buffers."""
    scalar = _TORCH_TO_WP_SCALAR[image_energies.dtype]
    args = [
        wp.from_torch(image_energies, dtype=scalar, requires_grad=False),
        wp.from_torch(path_ptr, dtype=wp.int32, requires_grad=False),
        wp.from_torch(endpoint_reference_energy, dtype=scalar, requires_grad=False),
        wp.from_torch(highest_interior_energy, dtype=scalar, requires_grad=False),
        wp.from_torch(highest_interior_image_idx, dtype=wp.int32, requires_grad=False),
    ]
    num_paths = path_ptr.shape[0] - 1
    if num_paths == 0:
        return
    device = args[0].device
    kernel = _get_path_energy_stats_overloads()[scalar]
    with scoped_warp_stream(image_energies.device):
        wp.launch_tiled(
            kernel,
            dim=num_paths,
            inputs=args,
            block_dim=_PATH_ENERGY_TILE_DIM if device.is_cuda else 1,
            device=device,
        )


register_noop_fake(_path_energy_stats_out_op)
