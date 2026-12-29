# SPDX-License-Identifier: Apache-2.0
"""Torch reference for coupled L-BFGS in a fixed deformation chart."""

import math
from dataclasses import fields

import torch

from nvalchemiops.lbfgs import LBFGSCellState, LBFGSState
from nvalchemiops.lbfgs_reference import (
    _search_direction,
    _step_parameters,
    _valid_ring,
)


def _inverse(matrix):
    """Batched 3x3 adjugates on the current device, without a LAPACK solve."""
    a, b, c = matrix.unbind(1)
    cofactors = torch.stack(
        (torch.linalg.cross(b, c), torch.linalg.cross(c, a), torch.linalg.cross(a, b)),
        dim=2,
    )
    det = (a * cofactors[:, :, 0]).sum(1)
    return cofactors / det[:, None, None], det


def _owners(ptr, size):
    rows = torch.arange(size, device=ptr.device, dtype=torch.int32)
    return torch.searchsorted(ptr[1:], rows, right=True, out_int32=True)


def lbfgs_prepare_cell_state(
    atom_ptr: torch.Tensor,
    cell: torch.Tensor,
    *,
    cell_force_scale: float = 1.0,
    dtype: torch.dtype = torch.float64,
    device: torch.device | str | None = None,
    alignment_atol: float | None = None,
) -> LBFGSCellState:
    """Capture the reference, per-system scale and interleaved packed topology."""
    target = atom_ptr.device if device is None else torch.empty(0, device=device).device
    if atom_ptr.ndim != 1 or atom_ptr.numel() < 2 or atom_ptr.dtype != torch.int32:
        raise ValueError("expected int32 atom_ptr with at least two entries")
    b = atom_ptr.numel() - 1
    if (
        cell.shape != (b, 3, 3)
        or dtype not in (torch.float32, torch.float64)
        or cell.dtype != dtype
    ):
        raise ValueError("expected cell [B,3,3] matching float32 or float64 dtype")
    for tensor in (atom_ptr, cell):
        if (
            tensor.device != target
            or not tensor.is_contiguous()
            or tensor.requires_grad
        ):
            raise ValueError(
                "expected contiguous forward-only inputs on the requested device"
            )
    if not math.isfinite(cell_force_scale) or cell_force_scale <= 0:
        raise ValueError("cell_force_scale must be finite and positive")
    if alignment_atol is None:
        alignment_atol = 1e-4 if dtype == torch.float32 else 1e-8
    if not math.isfinite(alignment_atol) or alignment_atol < 0:
        raise ValueError("alignment_atol must be finite and nonnegative")

    inv, det = _inverse(cell)
    counts = atom_ptr.diff()
    kappa = counts.to(dtype) * cell_force_scale
    valid = (atom_ptr[0] == 0) & (atom_ptr[1:] > atom_ptr[:-1]).all()
    valid &= atom_ptr[-1] <= torch.iinfo(torch.int32).max - 2 * b
    valid &= (torch.isfinite(kappa) & (kappa > 0)).all()
    valid &= torch.isfinite(cell).all() & torch.isfinite(inv).all()
    valid &= (torch.isfinite(det) & (det != 0)).all()
    valid &= (cell.triu(1).abs() <= alignment_atol).all()
    if not valid:
        raise ValueError("invalid atom_ptr, kappa or aligned invertible reference cell")

    # Only the allocation length needs to leave the device.
    ptr = atom_ptr + 2 * torch.arange(b + 1, dtype=torch.int32, device=target)
    p = int(ptr[-1])
    return LBFGSCellState(
        ref_cell=cell.clone(),
        ref_cell_inv=inv,
        kappa=kappa,
        ext_batch_idx=_owners(ptr, p),
        ext_atom_ptr=ptr,
        phi=torch.zeros_like(cell),
        phi_inv=torch.zeros_like(cell),
        d_phi=torch.zeros_like(cell),
        cell_dof_a=cell.new_zeros(b, 3),
        cell_dof_b=cell.new_zeros(b, 3),
        cell_force_a=cell.new_zeros(b, 3),
        cell_force_b=cell.new_zeros(b, 3),
        ext_positions=cell.new_zeros(p, 3),
        ext_forces=cell.new_zeros(p, 3),
    )


def _validate(positions, cell, forces, stress, state, chart, batch_idx):
    """Check both state layouts before any indexed writes or ring updates."""
    if not isinstance(state, LBFGSState) or not isinstance(chart, LBFGSCellState):
        raise ValueError("expected Torch LBFGSState and LBFGSCellState")
    if positions.ndim != 2:
        raise ValueError("expected positions [N,3]")
    n, b = positions.shape[0], state.num_systems
    chart.validate(n)
    if (
        chart.ref_cell.device != state.x_base.device
        or chart.ref_cell.dtype != state.x_base.dtype
        or chart.num_systems != b
        or chart.num_packed_dofs != state.num_dofs
    ):
        raise ValueError(
            "history and cell state must match in device, dtype and packed size"
        )
    dtype = state.x_base.dtype
    for name, value, shape, precision in (
        ("positions", positions, (n, 3), dtype),
        ("forces", forces, (n, 3), dtype),
        ("cell", cell, (b, 3, 3), dtype),
        ("stress", stress, (b, 3, 3), dtype),
        ("batch_idx", batch_idx, (n,), torch.int32),
    ):
        if (
            value.shape != shape
            or value.dtype != precision
            or value.device != state.x_base.device
            or not value.is_contiguous()
        ):
            raise ValueError(
                f"{name} expected contiguous {shape} {precision} on {state.x_base.device}"
            )
    state.validate(
        positions=positions,
        cell=cell,
        forces=forces,
        stress=stress,
        batch_idx=batch_idx,
        **{field.name: getattr(chart, field.name) for field in fields(chart)},
    )
    ptr = chart.ext_atom_ptr
    valid = (ptr[0] == 0) & (ptr[-1] == state.num_dofs)
    valid &= (ptr[1:].long() - ptr[:-1] >= 3).all()
    valid &= (chart.ext_batch_idx == _owners(ptr, state.num_dofs)).all()
    atom_ptr = ptr - 2 * torch.arange(b + 1, dtype=torch.int32, device=ptr.device)
    valid &= (batch_idx == _owners(atom_ptr, n)).all()
    valid &= (torch.isfinite(chart.kappa) & (chart.kappa > 0)).all()
    return valid & _valid_ring(state)


def _transform(matrix, vectors, idx):
    """Apply each column-vector transform to the atoms belonging to its cell."""
    return torch.bmm(matrix[idx], vectors.unsqueeze(-1)).squeeze(-1)


def _pack(chart, atoms, first, positions, forces, stress, idx, volume):
    """Pack atoms followed by the six lower-triangle entries, column by column."""
    k = chart.kappa[:, None, None]
    dof = k * chart.phi
    force = (-volume[:, None, None] / k) * (stress @ chart.phi_inv.mT)
    chart.ext_positions[atoms] = _transform(chart.phi_inv, positions, idx)
    chart.ext_forces[atoms] = _transform(chart.phi.mT, forces, idx)
    for matrix, a, b, packed in (
        (dof, chart.cell_dof_a, chart.cell_dof_b, chart.ext_positions),
        (force, chart.cell_force_a, chart.cell_force_b, chart.ext_forces),
    ):
        a.copy_(matrix[:, :, 0])
        b[:, :2] = matrix[:, 1:, 1]
        b[:, 2] = matrix[:, 2, 2]
        packed[first] = a
        packed[first + 1] = b


def _unpack(packed, first, kappa, matrix):
    """Rebuild a lower triangular deformation or its search increment."""
    a = packed[first] / kappa[:, None]
    b = packed[first + 1] / kappa[:, None]
    matrix.zero_()
    matrix[:, :, 0] = a
    matrix[:, 1:, 1] = b[:, :2]
    matrix[:, 2, 2] = b[:, 2]


def _trust_region(state, chart, atoms, idx, maxstep):
    """Bound both orders of Cartesian movement, including exact linear cancellation."""
    du = state.direction[atoms]
    u = chart.ext_positions[atoms]
    linear = _transform(chart.phi, du, idx) + _transform(chart.d_phi, u, idx)
    quadratic = _transform(chart.d_phi, du, idx)
    for bound, delta in ((state.dmax, linear), (state.dquad, quadratic)):
        bound.zero_().scatter_reduce_(
            0, idx, torch.linalg.vector_norm(delta, dim=1), reduce="amax"
        )
    state.alpha_step.fill_(1)
    if maxstep > 0:
        a, b = state.dmax, state.dquad
        # Rationalized positive root, stable when the quadratic term is tiny.
        denom = a + torch.sqrt(a.square() + 4 * maxstep * b)
        state.alpha_step.copy_((2 * maxstep) / denom.clamp_min(2 * maxstep))


def lbfgs_step_coord_cell(
    positions: torch.Tensor,
    cell: torch.Tensor,
    forces: torch.Tensor,
    stress: torch.Tensor,
    state: LBFGSState,
    cell_state: LBFGSCellState,
    batch_idx: torch.Tensor,
    *,
    maxstep: float = 0.2,
    curvature_eps: float | None = None,
) -> None:
    """Take one coupled step in the reference chart on the current stream."""
    if torch.is_autocast_enabled(positions.device.type):
        raise ValueError("disable autocast to preserve L-BFGS coordinate precision")
    chart = cell_state
    eps = _step_parameters(positions.dtype, maxstep, curvature_eps)
    valid = _validate(positions, cell, forces, stress, state, chart, batch_idx)
    phi = cell @ chart.ref_cell_inv
    inv, det = _inverse(phi)
    volume = (cell[:, 0] * torch.linalg.cross(cell[:, 1], cell[:, 2])).sum(1).abs()
    valid &= torch.isfinite(inv).all() & torch.isfinite(phi).all() & (det != 0).all()
    valid &= (
        torch.isfinite(positions).all()
        & torch.isfinite(forces).all()
        & torch.isfinite(stress).all()
    )
    valid &= (torch.isfinite(volume) & (volume > 0)).all()
    if not valid:
        raise ValueError(
            "invalid packed topology, ring, kappa, geometry, forces or stress"
        )

    idx = batch_idx.long()
    ext_idx = chart.ext_batch_idx.long()
    atoms = torch.arange(len(idx), device=idx.device) + 2 * idx
    first = chart.ext_atom_ptr[1:].long() - 2
    chart.phi.copy_(phi)
    chart.phi_inv.copy_(inv)
    _pack(chart, atoms, first, positions, forces, stress, idx, volume)
    _search_direction(chart.ext_positions, chart.ext_forces, state, ext_idx, eps)
    _unpack(state.direction, first, chart.kappa, chart.d_phi)
    _trust_region(state, chart, atoms, idx, maxstep)
    chart.ext_positions.copy_(
        state.x_base + state.alpha_step[ext_idx, None] * state.direction
    )
    _unpack(chart.ext_positions, first, chart.kappa, chart.phi)
    cell.copy_(chart.phi @ chart.ref_cell)
    positions.copy_(_transform(chart.phi, chart.ext_positions[atoms], idx))
