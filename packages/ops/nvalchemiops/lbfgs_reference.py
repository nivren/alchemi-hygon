# SPDX-License-Identifier: Apache-2.0
"""Device-local Torch allocation for the upstream L-BFGS state ABI."""

import math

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


def _check_inputs(positions, forces, state, batch_idx):
    """Validate the packed geometry before touching positions or the history ring."""
    if not isinstance(state, LBFGSState):
        raise ValueError("expected fixed-cell Torch LBFGSState")
    for name, tensor, shape, dtype in (
        ("positions", positions, state.x_base.shape, state.x_base.dtype),
        ("forces", forces, state.x_base.shape, state.x_base.dtype),
        ("batch_idx", batch_idx, (state.num_dofs,), torch.int32),
    ):
        if (
            tensor.shape != shape
            or tensor.dtype != dtype
            or tensor.device != state.x_base.device
            or not tensor.is_contiguous()
        ):
            raise ValueError(
                f"{name} expected contiguous {shape} {dtype} on {state.x_base.device}"
            )
    state.validate(positions=positions, forces=forces, batch_idx=batch_idx)
    if batch_idx.numel():
        valid = (batch_idx[0] >= 0) & (batch_idx[-1] < state.num_systems)
        valid &= (batch_idx[1:] >= batch_idx[:-1]).all()
        # One scalar check per batch. Reject a damaged cursor before device indexing.
        if not (valid & _valid_ring(state)):
            raise ValueError(
                "invalid batch_idx ordering or range, or history ring bounds"
            )


def _valid_ring(state):
    ring = (state.end >= 0) & (state.end < state.history_size)
    ring &= (state.history_count >= 0) & (state.history_count <= state.history_size)
    return ring.all()


def _dot(a, b, idx, systems):
    """Reduce a Cartesian inner product independently for each system."""
    return a.new_zeros(systems).index_add_(0, idx, (a * b).sum(dim=1))


def _record(state, positions, forces, idx, eps):
    """Overwrite the pending slot before deciding whether to advance the ring."""
    m = state.history_size
    systems = torch.arange(state.num_systems, device=idx.device)
    rows = torch.arange(state.num_dofs, device=idx.device)
    pending = state.iteration >= 0
    state.iteration.add_(1).clamp_min_(0)
    slot = state.end.long()
    dest = (rows, slot[idx])
    s = positions - state.x_base
    y = state.force_base - forces
    write = pending[idx, None]
    state.s_history[dest] = torch.where(write, s, state.s_history[dest])
    state.y_history[dest] = torch.where(write, y, state.y_history[dest])
    state.x_base.copy_(positions)
    state.force_base.copy_(forces)

    ss = _dot(s, s, idx, state.num_systems)
    ys = _dot(y, s, idx, state.num_systems)
    yy = _dot(y, y, idx, state.num_systems)
    key = (systems, slot)
    state.ss.copy_(torch.where(pending, ss, state.ss))
    state.ys[key] = torch.where(pending, ys, state.ys[key])
    state.yy[key] = torch.where(pending, yy, state.yy[key])
    accepted = pending & (ys > eps * torch.sqrt(ss * yy))
    # A rejection on a full ring loses the oldest pair already overwritten.
    state.history_count.copy_(
        torch.where(
            accepted,
            (state.history_count + 1).clamp_max(m),
            state.history_count.clamp_max(m - 1),
        )
    )
    state.end.add_(accepted.int()).remainder_(m)


def _two_loop(state, forces, idx):
    """Apply the inverse Hessian to F, with fixed loop bounds for the whole batch."""
    m = state.history_size
    systems = torch.arange(state.num_systems, device=idx.device)
    rows = torch.arange(state.num_dofs, device=idx.device)
    state.alpha_hist.zero_()
    state.beta_hist.zero_()

    def pair(age):
        slot = (state.end.long() - 1 - age) % m
        key = (systems, slot)
        atom_key = (rows, slot[idx])
        return key, state.s_history[atom_key], state.y_history[atom_key]

    # Store the numerators in the upstream workspaces. Mask invalid denominators
    # before division, including rejected pairs and unused slots of empty systems.
    q = forces
    for age in range(m):
        key, s, y = pair(age)
        used = state.history_count > age
        alpha = torch.where(used, _dot(s, q, idx, state.num_systems), 0)
        state.alpha_hist[key] = alpha
        coeff = alpha / torch.where(used, state.ys[key], 1)
        q = q - coeff[idx, None] * y

    latest = (systems, (state.end.long() - 1) % m)
    active = state.history_count > 0
    gamma = state.ys[latest] / torch.where(active, state.yy[latest], 1)
    direction = gamma[idx, None] * q
    for age in reversed(range(m)):
        key, s, y = pair(age)
        used = state.history_count > age
        beta = torch.where(used, _dot(y, direction, idx, state.num_systems), 0)
        state.beta_hist[key] = beta
        coeff = (state.alpha_hist[key] - beta) / torch.where(used, state.ys[key], 1)
        direction = direction + coeff[idx, None] * s

    slope = -_dot(forces, direction, idx, state.num_systems)
    restart = ~active | (slope >= 0)
    norm = state.gg.sqrt()
    seed = forces / torch.where(norm > 0, norm, 1)[idx, None]
    state.direction.copy_(torch.where(restart[idx, None], seed, direction))
    state.d0.copy_(torch.where(restart, -norm, slope))
    state.history_count.masked_fill_(restart, 0)
    state.end.masked_fill_(restart, 0)
    state.n_loop.copy_(torch.where(restart, -1, state.history_count + 1))


def _step_parameters(dtype, maxstep, curvature_eps):
    if curvature_eps is None:
        curvature_eps = 1e-6 if dtype == torch.float32 else 1e-10
    if not math.isfinite(curvature_eps) or curvature_eps < 0:
        raise ValueError("curvature_eps must be finite and nonnegative")
    if not math.isfinite(maxstep):
        raise ValueError("maxstep must be finite")
    return curvature_eps


def _search_direction(
    positions, forces, state, idx, curvature_eps, compute_reductions=True
):
    """Update the ring and direction on either Cartesian or packed chart rows."""
    if compute_reductions:
        state.gg.copy_(_dot(forces, forces, idx, state.num_systems))
    _record(state, positions, forces, idx, curvature_eps)
    _two_loop(state, forces, idx)


def lbfgs_step_coord(
    positions: torch.Tensor,
    forces: torch.Tensor,
    state: LBFGSState,
    batch_idx: torch.Tensor,
    *,
    maxstep: float = 0.2,
    curvature_eps: float | None = None,
    compute_reductions: bool = True,
) -> None:
    """Take one forward-only fixed-cell step on the caller's current stream."""
    _check_inputs(positions, forces, state, batch_idx)
    curvature_eps = _step_parameters(positions.dtype, maxstep, curvature_eps)
    if not positions.numel():
        state.gg.zero_()
        return

    idx = batch_idx.long()
    _search_direction(positions, forces, state, idx, curvature_eps, compute_reductions)

    # Cap the largest atom displacement with one shared multiplier per system.
    state.dquad.zero_()
    state.dmax.zero_().scatter_reduce_(
        0, idx, torch.linalg.vector_norm(state.direction, dim=1), reduce="amax"
    )
    state.alpha_step.fill_(1)
    if maxstep > 0:
        state.alpha_step.copy_(maxstep / state.dmax.clamp_min(maxstep))
    positions.copy_(state.x_base + state.alpha_step[idx, None] * state.direction)
