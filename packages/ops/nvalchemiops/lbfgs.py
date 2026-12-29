# SPDX-License-Identifier: Apache-2.0
"""Backend selection and Torch storage for fixed- and variable-cell L-BFGS."""

from __future__ import annotations

from dataclasses import dataclass, fields

import torch

from nvalchemiops.backend import (
    DEFAULT_IMPLEMENTATION_REGISTRY,
    BackendSelection,
    BackendUnavailableError,
    resolve_backend,
)
from nvalchemiops.executor import execute_selected

_FEATURES = frozenset({"fixed_cell", "batch", "heterogeneous"})
_CELL_FEATURES = frozenset({"variable_cell", "batch", "heterogeneous"})


@dataclass(eq=False)
class LBFGSCellState:
    """Reference chart, extended topology and scratch in upstream buffer order."""

    ref_cell: torch.Tensor
    ref_cell_inv: torch.Tensor
    kappa: torch.Tensor
    ext_batch_idx: torch.Tensor
    ext_atom_ptr: torch.Tensor
    phi: torch.Tensor
    phi_inv: torch.Tensor
    d_phi: torch.Tensor
    cell_dof_a: torch.Tensor
    cell_dof_b: torch.Tensor
    cell_force_a: torch.Tensor
    cell_force_b: torch.Tensor
    ext_positions: torch.Tensor
    ext_forces: torch.Tensor

    @property
    def num_systems(self) -> int:
        """Number of independent reference cells."""
        return self.ref_cell.shape[0]

    @property
    def num_packed_dofs(self) -> int:
        """Atoms plus two three-vector rows per cell."""
        return self.ext_positions.shape[0]

    def validate(self, num_atoms: int | None = None) -> None:
        """Check buffer metadata. The step checks topology values before use."""
        if self.ref_cell.ndim != 3 or self.ext_positions.ndim != 2:
            raise ValueError("invalid cell or packed position rank")
        b, p = self.num_systems, self.num_packed_dofs
        if b < 1 or p < 3 * b or (num_atoms is not None and p != num_atoms + 2 * b):
            raise ValueError("invalid packed size for variable-cell L-BFGS")
        if self.ref_cell.dtype not in (torch.float32, torch.float64):
            raise ValueError("expected float32 or float64 reference cell")
        _check_buffers(
            self,
            self.ref_cell,
            (b, 3, 3),
            "ref_cell",
            "ref_cell_inv",
            "phi",
            "phi_inv",
            "d_phi",
        )
        _check_buffers(
            self,
            self.ref_cell,
            (b, 3),
            "cell_dof_a",
            "cell_dof_b",
            "cell_force_a",
            "cell_force_b",
        )
        _check_buffers(self, self.ref_cell, (b,), "kappa")
        _check_buffers(self, self.ref_cell, (p, 3), "ext_positions", "ext_forces")
        _check_buffers(self, self.ref_cell, (p,), "ext_batch_idx", dtype=torch.int32)
        _check_buffers(self, self.ref_cell, (b + 1,), "ext_atom_ptr", dtype=torch.int32)


def _check_buffers(state, like, shape, *names, dtype=None):
    dtype = dtype or like.dtype
    for name in names:
        value = getattr(state, name)
        if (
            value.shape != shape
            or value.dtype != dtype
            or value.device != like.device
            or not value.is_contiguous()
        ):
            raise ValueError(
                f"{type(state).__name__}.{name} expected contiguous {shape} {dtype} on {like.device}"
            )


@dataclass(eq=False)
class LBFGSState:
    """Torch state in upstream buffer order, with no dependency on Warp."""

    x_base: torch.Tensor
    force_base: torch.Tensor
    direction: torch.Tensor
    s_history: torch.Tensor
    y_history: torch.Tensor
    ys: torch.Tensor
    yy: torch.Tensor
    alpha_hist: torch.Tensor
    beta_hist: torch.Tensor
    ss: torch.Tensor
    gg: torch.Tensor
    d0: torch.Tensor
    dmax: torch.Tensor
    dquad: torch.Tensor
    alpha_step: torch.Tensor
    iteration: torch.Tensor
    end: torch.Tensor
    n_loop: torch.Tensor
    history_count: torch.Tensor

    @property
    def num_dofs(self) -> int:
        """Number of packed three-vector rows."""
        return self.x_base.shape[0]

    @property
    def num_systems(self) -> int:
        """Independent systems, including empty segments."""
        return self.iteration.shape[0]

    @property
    def history_size(self) -> int:
        """Capacity of each history ring."""
        return self.s_history.shape[1]

    def validate(self, **inputs: torch.Tensor) -> None:
        """Check storage metadata without reading values or synchronizing devices."""
        if (
            self.x_base.ndim != 2
            or self.s_history.ndim != 3
            or self.iteration.ndim != 1
        ):
            raise ValueError("invalid L-BFGS coordinate, history or iteration rank")
        p, b, m = self.num_dofs, self.num_systems, self.history_size
        if m < 1 or (p and not b):
            raise ValueError("invalid L-BFGS history or system count")
        dtype = self.x_base.dtype
        if dtype not in (torch.float32, torch.float64):
            raise ValueError("expected float32 or float64 coordinates")

        def check(
            shape: tuple[int, ...], precision: torch.dtype, *buffers: str
        ) -> None:
            _check_buffers(self, self.x_base, shape, *buffers, dtype=precision)

        check((p, 3), dtype, "x_base", "force_base", "direction")
        check((p, m, 3), dtype, "s_history", "y_history")
        check((b, m), dtype, "ys", "yy", "alpha_hist", "beta_hist")
        check((b,), dtype, "ss", "gg", "d0", "dmax", "dquad", "alpha_step")
        check((b,), torch.int32, "iteration", "end", "n_loop", "history_count")

        # Disjoint views into one packed Batch allocation are allowed.
        spans = []
        buffers = [(field.name, getattr(self, field.name)) for field in fields(self)]
        for name, value in [*buffers, *inputs.items()]:
            if value.requires_grad:
                raise ValueError(f"{name} requires gradients on a forward-only path")
            if value.numel():
                start = value.data_ptr()
                spans.append((start, start + value.nbytes, name))
        spans.sort()
        for left, right in zip(spans, spans[1:]):
            if left[1] > right[0]:
                raise ValueError(f"L-BFGS {left[2]} overlaps {right[2]}")


def _legacy_prepare(*args, **kwargs) -> LBFGSState:
    """Defer Warp registration to the original binding."""
    from nvalchemiops.torch.lbfgs import lbfgs_prepare_state as prepare

    return prepare(*args, **kwargs)


def _select(
    operation: str,
    target: torch.device,
    dtype: torch.dtype,
    backend: str | None,
    selection: BackendSelection | None,
    features: frozenset[str] = _FEATURES,
) -> BackendSelection:
    """Validate a pre-resolved choice against this operation and actual tensors."""
    if selection is None:
        selection = resolve_backend(
            backend,
            operation=operation,
            dtype=dtype,
            device=target,
            features=features,
        )
    else:
        impl = DEFAULT_IMPLEMENTATION_REGISTRY.get(selection.implementation_id)
        precision = str(dtype).removeprefix("torch.")
        if backend is not None and backend not in (
            selection.family,
            selection.implementation_id,
        ):
            raise BackendUnavailableError("backend conflicts with L-BFGS selection")
        if (
            selection.operation != operation
            or selection.device not in ("unspecified", target.type)
            or selection.dtype not in (None, precision)
            or selection.gradient_order != 0
            or impl is None
            or impl.family != selection.family
            or impl.strategy != selection.strategy
            or impl.operation not in ("*", operation)
            or (
                impl.operation != "*"
                and not impl.supports(
                    device=target.type,
                    dtype=precision,
                    gradient_order=0,
                    features=features | frozenset(selection.features),
                )
            )
        ):
            raise BackendUnavailableError(
                "L-BFGS selection does not match the requested operation"
            )

    return selection


def lbfgs_prepare_state(
    num_dofs: int,
    num_systems: int,
    *,
    dtype: torch.dtype = torch.float64,
    device: torch.device | str | None = None,
    history_size: int = 6,
    backend: str | None = None,
    selection: BackendSelection | None = None,
) -> LBFGSState:
    """Prepare history storage, preserving the upstream default when omitted.

    Pass backend="torch_reference" or a pre-resolved selection for Warp-free
    allocation. num_dofs counts vector rows, not Cartesian components.
    """
    target = torch.get_default_device() if device is None else torch.device(device)
    selection = _select("lbfgs_prepare_state", target, dtype, backend, selection)
    return execute_selected(
        selection,
        "lbfgs_prepare_state",
        _legacy_prepare,
        num_dofs,
        num_systems,
        dtype=dtype,
        device=device,
        history_size=history_size,
    )


def _legacy_step(*args, **kwargs) -> None:
    """Import the original Torch binding only for the legacy executor."""
    from nvalchemiops.torch.lbfgs import lbfgs_step_coord as step

    step(*args, **kwargs)


def lbfgs_step_coord(
    positions: torch.Tensor,
    forces: torch.Tensor,
    state: LBFGSState,
    batch_idx: torch.Tensor,
    *,
    maxstep: float = 0.2,
    curvature_eps: float | None = None,
    compute_reductions: bool = True,
    backend: str | None = None,
    selection: BackendSelection | None = None,
) -> None:
    """Advance positions and fixed-cell history in place using the current forces.

    Pass backend="torch_reference" or its step selection for device-local Torch.
    Forces and sorted int32 system indices are read only. With compute_reductions
    disabled the caller supplies per-system squared force norms in state.gg.
    """
    selection = _select(
        "lbfgs_step_coord", positions.device, positions.dtype, backend, selection
    )
    execute_selected(
        selection,
        "lbfgs_step_coord",
        _legacy_step,
        positions,
        forces,
        state,
        batch_idx,
        maxstep=maxstep,
        curvature_eps=curvature_eps,
        compute_reductions=compute_reductions,
    )


def _legacy_prepare_cell(*args, **kwargs):
    from nvalchemiops.torch.lbfgs import lbfgs_prepare_cell_state as prepare

    return prepare(*args, **kwargs)


def lbfgs_prepare_cell_state(
    atom_ptr: torch.Tensor,
    cell: torch.Tensor,
    *,
    cell_force_scale: float = 1.0,
    dtype: torch.dtype = torch.float64,
    device: torch.device | str | None = None,
    alignment_atol: float | None = None,
    backend: str | None = None,
    selection: BackendSelection | None = None,
) -> LBFGSCellState:
    """Capture aligned column cells and pack two extra rows per system."""
    target = atom_ptr.device if device is None else torch.device(device)
    selection = _select(
        "lbfgs_prepare_cell_state", target, dtype, backend, selection, _CELL_FEATURES
    )
    return execute_selected(
        selection,
        "lbfgs_prepare_cell_state",
        _legacy_prepare_cell,
        atom_ptr,
        cell,
        cell_force_scale=cell_force_scale,
        dtype=dtype,
        device=device,
        alignment_atol=alignment_atol,
    )


def _legacy_step_cell(*args, **kwargs):
    from nvalchemiops.torch.lbfgs import lbfgs_step_coord_cell as step

    step(*args, **kwargs)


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
    backend: str | None = None,
    selection: BackendSelection | None = None,
) -> None:
    """Update Cartesian positions, aligned column cells and both states in place.

    Stress is tensile-positive Cauchy stress. Allocate history for N + 2B rows.
    Use explicit torch_reference or its pre-resolved selection for Warp-free steps.
    """
    selection = _select(
        "lbfgs_step_coord_cell",
        positions.device,
        positions.dtype,
        backend,
        selection,
        _CELL_FEATURES,
    )
    execute_selected(
        selection,
        "lbfgs_step_coord_cell",
        _legacy_step_cell,
        positions,
        cell,
        forces,
        stress,
        state,
        cell_state,
        batch_idx,
        maxstep=maxstep,
        curvature_eps=curvature_eps,
    )
