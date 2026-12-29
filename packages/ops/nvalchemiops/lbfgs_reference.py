# SPDX-License-Identifier: Apache-2.0
"""Device-local Torch allocation for the upstream fixed-cell state ABI."""

import torch

from nvalchemiops.lbfgs import LBFGSState


def lbfgs_prepare_state(
    num_dofs: int,
    num_systems: int,
    *,
    dtype: torch.dtype = torch.float64,
    device: torch.device | str | None = None,
    history_size: int = 6,
) -> LBFGSState:
    """Allocate independent contiguous tensors on the current Torch stream."""
    for name, count in (
        ("num_dofs", num_dofs),
        ("num_systems", num_systems),
        ("history_size", history_size),
    ):
        if isinstance(count, bool) or not isinstance(count, int) or count < 0:
            raise ValueError(f"{name} must be a non-negative integer, got {count!r}")
    if history_size == 0:
        raise ValueError("history_size must be positive")
    if num_dofs and not num_systems:
        raise ValueError("nonempty coordinates require at least one system")
    if dtype not in (torch.float32, torch.float64):
        raise ValueError("L-BFGS coordinates must be float32 or float64")
    if device is not None and torch.device(device).type not in ("cpu", "cuda"):
        raise ValueError("L-BFGS state requires a CPU or CUDA/HIP Torch device")
    i32 = {"dtype": torch.int32, "device": device}
    kw = {"dtype": dtype, "device": device}
    m, n = history_size, num_systems
    state = LBFGSState(
        x_base=torch.zeros(num_dofs, 3, **kw),
        force_base=torch.zeros(num_dofs, 3, **kw),
        direction=torch.zeros(num_dofs, 3, **kw),
        s_history=torch.zeros(num_dofs, m, 3, **kw),
        y_history=torch.zeros(num_dofs, m, 3, **kw),
        ys=torch.zeros(n, m, **kw),
        yy=torch.zeros(n, m, **kw),
        alpha_hist=torch.zeros(n, m, **kw),
        beta_hist=torch.zeros(n, m, **kw),
        ss=torch.zeros(n, **kw),
        gg=torch.zeros(n, **kw),
        d0=torch.zeros(n, **kw),
        dmax=torch.zeros(n, **kw),
        dquad=torch.zeros(n, **kw),
        alpha_step=torch.ones(n, **kw),
        iteration=torch.full((n,), -1, **i32),
        end=torch.zeros(n, **i32),
        n_loop=torch.zeros(n, **i32),
        history_count=torch.zeros(n, **i32),
    )
    state.validate()
    return state
