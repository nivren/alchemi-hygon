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

from importlib.util import find_spec

import torch
from nvalchemiops.backend import BackendSelection, resolve_backend
from nvalchemiops.executor import execute_selected

__all__ = ["path_energy_stats"]


# Register the original custom op before graph capture on Warp installations.
if find_spec("warp") is not None:
    from ._warp_paths import _path_energy_stats_out_op
else:

    def _path_energy_stats_out_op(*args):
        raise ImportError(
            "path_energy_stats requires warp by default. "
            "Select backend='torch_reference' for eager Torch."
        )


def path_energy_stats(
    image_energies: torch.Tensor,
    path_ptr: torch.Tensor,
    endpoint_reference_energy: torch.Tensor,
    highest_interior_energy: torch.Tensor,
    highest_interior_image_idx: torch.Tensor,
    *,
    backend: str | None = None,
    selection: BackendSelection | None = None,
) -> None:
    """Compute per-path endpoint and highest-interior energy statistics in place.

    Parameters
    ----------
    image_energies : torch.Tensor, shape (num_images,)
        Packed scalar image energies in path-major order.
    path_ptr : torch.Tensor, shape (num_paths + 1,), dtype int32
        CSR-style offsets delimiting the image range of every path. Each path
        must contain at least three images.
    endpoint_reference_energy : torch.Tensor, shape (num_paths,)
        Output buffer receiving the smaller endpoint energy of every path.
    highest_interior_energy : torch.Tensor, shape (num_paths,)
        Output buffer receiving the maximum interior-image energy of every path.
    highest_interior_image_idx : torch.Tensor, shape (num_paths,), dtype int32
        Output buffer receiving the packed index of the first interior image
        attaining ``highest_interior_energy``.
    backend : str, optional
        Explicit "torch_reference" selects eager path statistics without Warp.
    selection : BackendSelection, optional
        Choice pre-resolved at admission, mutually exclusive with backend.
    """
    if image_energies.ndim != 1 or path_ptr.ndim != 1:
        raise ValueError("image_energies and path_ptr must be one-dimensional")
    if image_energies.dtype not in (torch.float32, torch.float64):
        raise ValueError("image_energies must have dtype float32 or float64")
    if path_ptr.dtype != torch.int32 or path_ptr.device != image_energies.device:
        raise ValueError("path_ptr must have dtype int32 on the image_energies device")
    if image_energies.device.type not in {"cpu", "cuda"}:
        raise ValueError("path energy statistics require CPU or CUDA tensors")
    if not image_energies.is_contiguous() or not path_ptr.is_contiguous():
        raise ValueError("image_energies and path_ptr must be contiguous")

    num_paths = path_ptr.shape[0] - 1
    if num_paths <= 0:
        raise ValueError("path_ptr must describe at least one path")
    float_outputs = {
        "endpoint_reference_energy": endpoint_reference_energy,
        "highest_interior_energy": highest_interior_energy,
    }
    for name, output in float_outputs.items():
        if output.shape != (num_paths,):
            raise ValueError(f"{name} must have shape ({num_paths},)")
        if (
            output.dtype != image_energies.dtype
            or output.device != image_energies.device
            or not output.is_contiguous()
        ):
            raise ValueError(
                f"{name} must match image_energies in dtype, device, and layout"
            )
    if highest_interior_image_idx.shape != (num_paths,):
        raise ValueError(f"highest_interior_image_idx must have shape ({num_paths},)")
    if (
        highest_interior_image_idx.dtype != torch.int32
        or highest_interior_image_idx.device != image_energies.device
        or not highest_interior_image_idx.is_contiguous()
    ):
        raise ValueError(
            "highest_interior_image_idx must be contiguous int32 on the "
            "image_energies device"
        )

    if selection is None and backend is None:
        # Keep the upstream default trace free of registry resolution.
        return _path_energy_stats_out_op(
            image_energies,
            path_ptr,
            endpoint_reference_energy,
            highest_interior_energy,
            highest_interior_image_idx,
        )
    if selection is None:
        selection = resolve_backend(
            backend,
            operation="path_energy_stats",
            device=image_energies.device,
            dtype=image_energies.dtype,
        )
    elif (
        backend is not None
        or selection.operation != "path_energy_stats"
        or selection.device != image_energies.device.type
        or selection.dtype != str(image_energies.dtype).removeprefix("torch.")
    ):
        raise ValueError("incompatible path_energy_stats selection")

    execute_selected(
        selection,
        "path_energy_stats",
        _path_energy_stats_out_op,
        image_energies,
        path_ptr,
        endpoint_reference_energy,
        highest_interior_energy,
        highest_interior_image_idx,
    )
