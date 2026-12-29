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
"""
Cell alignment hook for variable-cell optimization.

Provides :class:`AlignCellHook`, which aligns periodic simulation cells to
lower-triangular (right-handed) form before the first optimizer step, and
:func:`_aligned_periodic`, the upstream alignment implementation it shares
with :meth:`~nvalchemi.dynamics.optimizers.lbfgs.LBFGSVariableCell._reference_cells`.
"""

from __future__ import annotations

from enum import Enum

import torch

from nvalchemi._backend import resolve_compute_backend
from nvalchemi.dynamics._ops.cell_align import align_cell, cell_alignment_offenders
from nvalchemi.dynamics.base import DynamicsStage
from nvalchemi.hooks._context import DynamicsContext

__all__ = ["AlignCellHook"]


class AlignCellHook:
    r"""Align periodic cells before the first variable-cell FIRE2 or L-BFGS step.

    Transforms each periodic system's cell matrix to the standard
    lower-triangular (right-handed) form:

    .. math::

       H = \begin{bmatrix}
       a & 0 & 0 \\
       b\cos\gamma & b\sin\gamma & 0 \\
       c_1 & c_2 & c_3
       \end{bmatrix}

    and rotates positions to preserve fractional coordinates.  This
    representation reduces rotational ambiguity (improving optimizer
    stability) and has 6 independent parameters instead of 9.

    ``forces`` and ``stress``, if present on the batch, are rotated by the
    same transform.  This matters because :class:`~nvalchemi.dynamics.base.BaseDynamics`
    primes forces/stress (one model call) before ``BEFORE_STEP`` hooks run,
    so on the first step of a new admission this hook would otherwise rotate
    positions/cell into a new frame while leaving already-computed
    forces/stress in the old one.

    The hook fires at :attr:`~DynamicsStage.BEFORE_STEP` and skips
    non-periodic systems.

    Parameters
    ----------
    frequency : int, optional
        Run every ``frequency`` steps.  Default ``1``.

    Attributes
    ----------
    frequency : int
        Hook execution frequency.
    stage : DynamicsStage
        Always :attr:`DynamicsStage.BEFORE_STEP`.

    Examples
    --------
    >>> from nvalchemi.dynamics.hooks import AlignCellHook
    >>> hook = AlignCellHook()
    >>> optimizer = FIRE2VariableCell(model=model, hooks=[hook])
    """

    def __init__(self, frequency: int = 1, *, backend: str | None = None) -> None:
        self.stage = DynamicsStage.BEFORE_STEP
        self.frequency = frequency
        self.backend = backend
        self._selection = None

    def __call__(self, ctx: DynamicsContext, stage: Enum) -> None:
        """Align the current batch when any periodic cell is not triangular."""
        del stage
        batch = ctx.batch
        workflow = getattr(ctx, "workflow", None)
        # A fused parent may have no backend of its own. Its L-BFGS child
        # can already have pinned this hook when capturing the reference.
        if (
            self.backend is None
            and getattr(workflow, "backend", None) in (None, "warp")
            and self._selection is None
        ):
            self._legacy_align(ctx)
            return

        # The fork's newer context carries active_graph_mask. Keep the locked
        # context/schema: derive its equivalent from existing status/exit_status.
        active = getattr(ctx, "active_graph_mask", None)
        status = getattr(batch, "status", None)
        exit_status = getattr(workflow, "exit_status", None)
        if active is None and status is not None and exit_status is not None:
            active = status.reshape(-1) < exit_status
        self._align(batch, workflow, active, preview=False)

    def _bind(self, batch, workflow) -> None:
        """Resolve cell tools lazily and reuse the request across live updates."""
        if self._selection is not None:
            return
        inherited = getattr(workflow, "_cell_tools_selection", None)
        request = self.backend
        if request is None:
            request = getattr(workflow, "backend", None)
        self._selection = resolve_compute_backend(
            request,
            operation="cell_tools",
            device=batch.positions.device,
            dtype=batch.positions.dtype,
            gradient_order=0,
            features={"row_cell"},
            selection=inherited if self.backend is None else None,
        )

    def _align(self, batch, workflow, active, *, preview: bool) -> torch.Tensor | None:
        """Apply a live rotation or preview just its cells for optimizer admission.

        Both paths use the same periodic subset, coordinate precision and
        selected executor. Preview never changes the batch or cached outputs.
        """
        if not hasattr(batch, "cell") or batch.cell is None:
            return None
        if not hasattr(batch, "pbc") or batch.pbc is None:
            return None

        # Pin an inherited executor during admission, even when only a
        # future replacement will need a rotation. The enclosing FusedStage
        # has no optimizer backend to inherit when the live hook runs.
        if preview:
            self._bind(batch, workflow)

        # Determine which systems are periodic
        pbc = batch.pbc
        if pbc.dim() == 1:
            if pbc.shape[0] == batch.num_graphs:
                periodic_mask = pbc.to(dtype=torch.bool)
            else:
                periodic_mask = pbc.unsqueeze(0).any(dim=-1)
        else:
            periodic_mask = pbc.any(dim=-1)
        if active is not None:
            periodic_mask = periodic_mask & active
        if not periodic_mask.any():
            return None
        # UBF-014: fork b12b54c protects the periodic/active subset. Also
        # rotate cached vectors/tensors, which the fork still leaves unchanged.
        # Alignment is a preprocessing operation, not a repeated optimizer step.
        nonlower = torch.triu(batch.cell, 1).ne(0).any(dim=(-1, -2))
        nonpositive = (batch.cell.diagonal(dim1=-2, dim2=-1) <= 0).any(-1)
        selected_systems = periodic_mask & (nonlower | nonpositive)
        if not selected_systems.any():
            return None
        atom_mask = selected_systems[batch.batch_idx.long()]
        positions = batch.positions[atom_mask].clone()
        cell = batch.cell[selected_systems].clone()
        if positions.dtype not in (torch.float32, torch.float64):
            raise TypeError(
                "Cell alignment only supports float32/float64 positions, got "
                f"{positions.dtype}."
            )
        if not preview:
            self._bind(batch, workflow)
        if cell.dtype != positions.dtype:
            if self._selection.family != "warp":
                raise TypeError("cell must share positions dtype")
            cell = cell.to(dtype=positions.dtype)  # Retain the legacy hook cast.
        state = getattr(workflow, "_state", None)
        for name in ("cell_velocities", "cell_velocity"):
            motion = getattr(state, name, None)
            if motion is not None and bool(motion[selected_systems].ne(0).any()):
                raise ValueError("align cells before initializing cell motion")
        systems = torch.full(
            (batch.num_graphs,), -1, device=positions.device, dtype=torch.int64
        )
        systems[selected_systems] = torch.arange(
            int(selected_systems.sum()), device=positions.device
        )
        batch_idx = systems[batch.batch_idx.long()[atom_mask]].int()
        transform = align_cell(positions, cell, batch_idx, selection=self._selection)
        if preview:
            reference = batch.cell.detach().clone()
            reference[selected_systems] = cell
            return reference

        with torch.no_grad():
            batch.positions[atom_mask] = positions
            batch.cell[selected_systems] = cell
            for name in ("velocities", "forces"):
                field = getattr(batch, name, None)
                if field is not None:
                    field[atom_mask] = torch.bmm(
                        transform[batch_idx.long()], field[atom_mask, :, None]
                    ).squeeze(-1)
            stress = getattr(batch, "stress", None)
            if stress is not None:
                stress[selected_systems] = (
                    transform @ stress[selected_systems] @ transform.mT
                )

        return None

    @staticmethod
    def _legacy_align(ctx: DynamicsContext) -> None:
        aligned = _aligned_periodic(ctx.batch, ctx.active_graph_mask)
        if aligned is not None:
            positions, cell, forces, stress = aligned
            with torch.no_grad():
                ctx.batch.positions.copy_(positions)
                ctx.batch.cell.copy_(cell)
                # BaseDynamics primes forces/stress via a model call before
                # BEFORE_STEP hooks run (base.py), i.e. before this hook
                # rotates positions/cell on the first step of an admission.
                # Rotate them the same way so pre_update doesn't mix a
                # pre-rotation force/stress with post-rotation positions.
                if forces is not None:
                    ctx.batch.forces.copy_(forces)
                if stress is not None:
                    ctx.batch.stress.copy_(stress)


def _aligned_periodic(
    batch, active_graph_mask: torch.Tensor | None = None
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None] | None:
    """Return ``(positions, cell, forces, stress)`` with periodic systems aligned.

    ``forces``/``stress`` are rotated by the same transform as ``positions``/
    ``cell`` (``None`` when *batch* doesn't carry that field) so a caller that
    already has forces/stress computed in the old frame — e.g. because forces
    were primed before this hook ran — can keep them consistent with the
    newly-aligned frame instead of silently mixing the two.  Reads *batch*
    without writing it; other systems keep their values.  Returns ``None``
    when there is nothing to align.

    Shared by :class:`AlignCellHook` (which copies the result back into the
    live batch) and
    :meth:`~nvalchemi.dynamics.optimizers.lbfgs.LBFGSVariableCell._reference_cells`
    (which only needs the aligned cell to validate/seed its reference chart,
    without touching *batch*) — kept standalone rather than inlined into the
    hook so both call sites share one alignment implementation.
    """
    if getattr(batch, "cell", None) is None or getattr(batch, "pbc", None) is None:
        return None
    cell = batch.cell.detach()
    if cell.shape[0] == 0:
        return None

    # Determine which systems are periodic
    pbc = batch.pbc
    if pbc.dim() == 1:
        if pbc.shape[0] == batch.num_graphs:
            periodic_mask = pbc.to(dtype=torch.bool)
        else:
            periodic_mask = pbc.unsqueeze(0).any(dim=-1)
    else:
        periodic_mask = pbc.any(dim=-1)
    if active_graph_mask is not None:
        periodic_mask = periodic_mask & active_graph_mask

    # Skip the clone + kernel launch when nothing needs realigning (the
    # common case after the first step) -- also avoids ULP-level position
    # nudges that would violate L-BFGS's "don't edit positions" contract.
    needs_align = periodic_mask & cell_alignment_offenders(cell)
    # Eager early exit; compiled graphs run branchless (all-False is a no-op).
    if not torch.compiler.is_compiling() and not needs_align.any():
        return None

    positions_dtype = batch.positions.dtype
    if positions_dtype not in (torch.float32, torch.float64):
        raise TypeError(
            "Cell alignment only supports float32/float64 positions, got "
            f"{positions_dtype}."
        )
    positions = batch.positions.detach().contiguous().clone()
    cell = cell.contiguous().clone()
    if cell.dtype != positions_dtype:
        cell = cell.to(dtype=positions_dtype)

    batch_idx = batch.batch_idx.to(dtype=torch.int32).contiguous()
    transform = align_cell(positions, cell, batch_idx)

    # needs_align, not periodic_mask: align_cell recomputed every
    # periodic+active cell above (no per-system skip), so an already-aligned
    # one can differ from the input by a few ULP -- blend those back out.
    aligned_atoms = needs_align[batch.batch_idx].unsqueeze(-1)
    aligned_cells = needs_align[:, None, None]

    forces = None
    batch_forces = getattr(batch, "forces", None)
    if batch_forces is not None:
        rotated = torch.einsum(
            "nij,nj->ni", transform[batch.batch_idx.long()], batch_forces.detach()
        )
        forces = torch.where(aligned_atoms, rotated, batch_forces.detach())

    stress = None
    batch_stress = getattr(batch, "stress", None)
    if batch_stress is not None:
        # Cauchy stress is a rank-2 Cartesian tensor: sigma' = R sigma R^T.
        rotated = torch.einsum(
            "mij,mjk,mlk->mil", transform, batch_stress.detach(), transform
        )
        stress = torch.where(aligned_cells, rotated, batch_stress.detach())

    return (
        torch.where(aligned_atoms, positions, batch.positions.detach()),
        torch.where(aligned_cells, cell, batch.cell.detach()),
        forces,
        stress,
    )
