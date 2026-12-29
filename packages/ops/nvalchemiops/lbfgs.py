# SPDX-License-Identifier: Apache-2.0
"""Backend selection and Torch storage for fixed-cell L-BFGS."""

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

    def validate(self) -> None:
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
            for name in buffers:
                value = getattr(self, name)
                if (
                    value.shape != shape
                    or value.dtype != precision
                    or value.device != self.x_base.device
                    or not value.is_contiguous()
                ):
                    raise ValueError(
                        f"LBFGSState.{name} expected contiguous {shape} "
                        f"{precision} on {self.x_base.device}"
                    )

        check((p, 3), dtype, "x_base", "force_base", "direction")
        check((p, m, 3), dtype, "s_history", "y_history")
        check((b, m), dtype, "ys", "yy", "alpha_hist", "beta_hist")
        check((b,), dtype, "ss", "gg", "d0", "dmax", "dquad", "alpha_step")
        check((b,), torch.int32, "iteration", "end", "n_loop", "history_count")

        # Disjoint views into one packed Batch allocation are allowed.
        spans = []
        for field in fields(self):
            value = getattr(self, field.name)
            if value.numel():
                start = value.data_ptr()
                spans.append((start, start + value.nbytes, field.name))
        spans.sort()
        for left, right in zip(spans, spans[1:]):
            if left[1] > right[0]:
                raise ValueError(f"LBFGSState.{left[2]} overlaps {right[2]}")


def _legacy_prepare(*args, **kwargs) -> LBFGSState:
    """Defer Warp registration to the original binding."""
    from nvalchemiops.torch.lbfgs import lbfgs_prepare_state as prepare

    return prepare(*args, **kwargs)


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
    """Prepare fixed-cell storage, preserving the upstream default when omitted.

    Pass backend="torch_reference" or a pre-resolved selection for Warp-free
    allocation. num_dofs counts vector rows, not Cartesian components.
    """
    target = torch.get_default_device() if device is None else torch.device(device)
    if selection is None:
        selection = resolve_backend(
            backend,
            operation="lbfgs_prepare_state",
            dtype=dtype,
            device=target,
            features=_FEATURES,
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
            selection.operation != "lbfgs_prepare_state"
            or selection.device not in ("unspecified", target.type)
            or selection.dtype not in (None, precision)
            or selection.gradient_order != 0
            or impl is None
            or impl.family != selection.family
            or impl.strategy != selection.strategy
            or impl.operation not in ("*", "lbfgs_prepare_state")
            or (
                impl.operation != "*"
                and not impl.supports(
                    device=target.type,
                    dtype=precision,
                    gradient_order=0,
                    features=_FEATURES | frozenset(selection.features),
                )
            )
        ):
            raise BackendUnavailableError(
                "L-BFGS selection does not match the requested state"
            )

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
