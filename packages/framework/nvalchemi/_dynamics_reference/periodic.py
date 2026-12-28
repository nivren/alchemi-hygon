# SPDX-FileCopyrightText: Copyright (c) 2026 alchemi-hygon contributors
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
"""Warp-free periodic coordinate wrapping for the reference backend."""

from __future__ import annotations

import torch

__all__ = ["wrap_positions_into_cell"]


@torch.library.custom_op(
    "nvalchemi::reference_wrap_positions", mutates_args={"positions"}
)
def wrap_positions_into_cell(
    positions: torch.Tensor,
    cell: torch.Tensor,
    pbc: torch.Tensor,
    batch_idx: torch.Tensor,
) -> None:
    """Wrap periodic dimensions of ``positions`` in-place.

    ``cell`` stores lattice vectors as rows.  Fractional coordinates are
    therefore computed as ``positions @ inv(cell)`` for the cell selected by
    each atom's ``batch_idx``.  Only periodic lattice vectors contribute to the shift.
    """
    if positions.ndim != 2 or positions.shape[-1] != 3:
        raise ValueError("positions must have shape [N, 3]")
    if cell.ndim != 3 or cell.shape[-2:] != (3, 3):
        raise ValueError("cell must have shape [B, 3, 3]")
    if pbc.shape != (cell.shape[0], 3):
        raise ValueError("pbc must have shape [B, 3]")
    if batch_idx.ndim != 1 or batch_idx.shape[0] != positions.shape[0]:
        raise ValueError("batch_idx must have shape [N]")
    if batch_idx.device != positions.device or cell.device != positions.device:
        raise ValueError("positions, cell, and batch_idx must share a device")
    if pbc.device != positions.device:
        raise ValueError("pbc must share the positions device")
    if positions.dtype not in (torch.float32, torch.float64):
        raise TypeError("positions must use float32 or float64")

    idx = batch_idx.to(torch.int64)
    if idx.numel() and bool(torch.any(idx < 0)):
        raise ValueError("batch_idx contains a negative system index")
    if idx.numel() and bool(torch.any(idx >= cell.shape[0])):
        raise ValueError("batch_idx contains a system index outside cell")

    if positions.shape[0] == 0:
        return None
    if cell.dtype != positions.dtype or pbc.dtype != torch.bool:
        raise TypeError("cell must match positions dtype and pbc must be bool")
    inv, info = torch.linalg.inv_ex(cell)
    frac = torch.bmm(positions[:, None, :], inv[idx]).squeeze(1)
    valid = (info == 0)[idx, None] & torch.isfinite(frac).all(-1, keepdim=True)
    shifts = torch.where(valid & pbc[idx], frac.floor(), 0)
    wrapped = positions - torch.bmm(shifts[:, None, :], cell[idx]).squeeze(1)
    with torch.no_grad():
        positions.copy_(wrapped)
    return None


@wrap_positions_into_cell.register_fake
def _wrap_positions_into_cell_fake(
    positions: torch.Tensor,
    cell: torch.Tensor,
    pbc: torch.Tensor,
    batch_idx: torch.Tensor,
) -> None:
    return None
