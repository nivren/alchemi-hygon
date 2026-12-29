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
"""Fixed-cell step versus the independent dense inverse and upstream edge cases."""

import importlib.util

import numpy as np
import pytest
import torch
from test_lbfgs_oracle import DenseLBFGSOracle

from nvalchemiops import lbfgs
from nvalchemiops.backend import BackendUnavailableError, resolve_backend

REFERENCE = "torch_reference"


def prepare(n, b, **kwargs):
    """Allocate through the public dispatcher."""
    return lbfgs.lbfgs_prepare_state(n, b, backend=REFERENCE, **kwargs)


def advance(*args, **kwargs):
    """Run one explicit reference step."""
    return lbfgs.lbfgs_step_coord(*args, backend=REFERENCE, **kwargs)


def compare_trajectory(dtype, m, device):
    """Compare every system and live pair for two full turns of a ragged ring."""
    counts = [1, 0, 4, 2]
    eps = 1e-6 if dtype == torch.float32 else 1e-10
    atol, rtol = (2e-6, 2e-5) if dtype == torch.float32 else (1e-12, 1e-11)
    refs = [DenseLBFGSOracle(m, eps) for _ in counts]
    idx = torch.tensor(
        np.repeat(np.arange(len(counts)), counts), device=device, dtype=torch.int32
    )
    x = torch.linspace(-1, 2, len(idx) * 3, dtype=dtype, device=device).view(-1, 3)
    stiffness = torch.tensor([1, 2, 4], dtype=dtype, device=device)
    state = prepare(len(idx), len(counts), dtype=dtype, device=device, history_size=m)
    selection = resolve_backend(
        REFERENCE, operation="lbfgs_step_coord", device=device, dtype=dtype
    )
    errors = {"positions": 0.0, "direction": 0.0, "alpha_step": 0.0}

    def check(name, actual, expected):
        value = actual.cpu().numpy()
        np.testing.assert_allclose(value, expected, atol=atol, rtol=rtol, err_msg=name)
        if name in errors:
            errors[name] = max(
                errors[name], float(np.max(np.abs(value - expected), initial=0))
            )

    for step in range(2 * m + 3):
        force = -stiffness * x
        saved = force.clone()
        before = x.clone()
        assert (
            lbfgs.lbfgs_step_coord(
                x, force, state, idx, maxstep=0.035, selection=selection
            )
            is None
        )
        torch.testing.assert_close(force, saved, rtol=0, atol=0)
        torch.testing.assert_close(state.x_base, before, rtol=0, atol=0)
        torch.testing.assert_close(state.force_base, saved, rtol=0, atol=0)
        start = 0
        for system, (n, ref) in enumerate(zip(counts, refs, strict=True)):
            rows = slice(start, start + n)
            start += n
            expected = ref.step(
                before[rows].cpu().numpy(), saved[rows].cpu().numpy(), maxstep=0.035
            )
            check("positions", x[rows], expected)
            check("direction", state.direction[rows], ref.direction)
            check("alpha_step", state.alpha_step[system], ref.alpha_step)
            check(
                "displacement", x[rows] - before[rows], ref.alpha_step * ref.direction
            )
            check(
                "d0",
                state.d0[system],
                -np.sum(ref.direction * saved[rows].cpu().numpy()),
            )
            assert state.iteration[system] == ref.iteration == step
            assert state.end[system] == ref.end
            depth = len(ref.history)
            assert state.history_count[system] == depth
            assert state.n_loop[system] == (depth + 1 if depth else -1)
            for offset, (s, y) in enumerate(reversed(ref.history), 1):
                slot = (ref.end - offset) % m
                check("s", state.s_history[rows, slot].flatten(), s)
                check("y", state.y_history[rows, slot].flatten(), y)
                check("ys", state.ys[system, slot], s @ y)
                check("yy", state.yy[system, slot], y @ y)
    print(dtype, device, m, "max absolute errors", errors)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("m", [1, 2, 6])
def test_trajectory(dtype, m):
    compare_trajectory(dtype, m, "cpu")


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires a visible accelerator"
)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_step_on_current_stream(dtype):
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        compare_trajectory(dtype, 2, stream.device)


def test_quadratic_and_zero_force_restart():
    x = torch.zeros(1, 3, dtype=torch.float64)
    idx = torch.zeros(1, dtype=torch.int32)
    state = prepare(1, 1, history_size=2)
    h = x.new_tensor([[1, 1, 0], [1, 4, 0], [0, 0, 1]])
    for target in ([1, 0, 0], [1.5, -0.5, 0], [4 / 3, -1 / 3, 0]):
        advance(x, x.new_tensor([1, 0, 0]) - x @ h, state, idx, maxstep=0)
        torch.testing.assert_close(x, x.new_tensor([target]), rtol=0, atol=1e-12)
    before = x.clone()
    advance(x, torch.zeros_like(x), state, idx)
    assert state.history_count.item() == state.end.item() == 0
    assert state.n_loop.item() == -1 and state.alpha_step.item() == 1
    assert torch.equal(x, before)


@pytest.mark.parametrize("m", [1, 2])
def test_rejection_on_full_ring(m):
    state = prepare(1, 1, history_size=m)
    idx = torch.zeros(1, dtype=torch.int32)
    for i, force in enumerate([8, 6, 2, 3]):
        x = torch.tensor([[i, 0, 0]], dtype=torch.float64)
        advance(x, x.new_tensor([[force, 0, 0]]), state, idx)
    assert state.history_count.item() == m - 1 and state.end.item() == 0
    assert state.ys[0, 0] == -1
    assert state.direction[0, 0] == pytest.approx(0.75 if m == 2 else 1)


@pytest.mark.parametrize(
    "dtype,accepted", [(torch.float32, False), (torch.float64, True)]
)
def test_dtype_curvature_floor(dtype, accepted):
    state = prepare(1, 1, dtype=dtype)
    idx = torch.zeros(1, dtype=torch.int32)
    x = torch.zeros(1, 3, dtype=dtype)
    advance(x, x.new_tensor([[1e-8, 2, 0]]), state, idx)
    x.copy_(x.new_tensor([[1, 0, 0]]))
    advance(x, x.new_tensor([[0, 1, 0]]), state, idx)
    assert state.history_count.item() == int(accepted)


def test_strict_threshold_and_external_reduction():
    state = prepare(1, 1)
    idx = torch.zeros(1, dtype=torch.int32)
    x = torch.zeros(1, 3, dtype=torch.float64)
    state.gg.fill_(25)
    advance(
        x, x.new_tensor([[4, 4, 0]]), state, idx, compute_reductions=False, maxstep=-1
    )
    assert state.d0.item() == -5
    torch.testing.assert_close(x, x.new_tensor([[0.8, 0.8, 0]]))
    x.copy_(x.new_tensor([[1, 0, 0]]))
    advance(x, x.new_tensor([[1, 0, 0]]), state, idx, curvature_eps=0.6)
    assert state.history_count.item() == 0 and state.gg.item() == 1


@pytest.mark.parametrize("systems", [0, 3])
def test_empty_step(systems):
    state = prepare(0, systems)
    state.gg.fill_(1)
    x = torch.empty(0, 3, dtype=torch.float64)
    advance(x, x.clone(), state, torch.empty(0, dtype=torch.int32))
    assert (state.gg == 0).all() and (state.iteration == -1).all()


def test_invalid_inputs_are_rejected_before_writes():
    state = prepare(2, 2)
    x = torch.ones(2, 3, dtype=torch.float64)
    f = -x
    idx = torch.arange(2, dtype=torch.int32)
    for bad in (idx.long(), idx.flip(0), idx - 1, idx + 1, idx[:1], idx[:, None]):
        with pytest.raises(ValueError, match="batch_idx"):
            advance(x, f, state, bad)
    for bad in (
        x,
        state.direction,
        f.float(),
        f[:1],
        f.T,
        f.clone().requires_grad_(),
        torch.empty_like(f, device="meta"),
        torch.zeros(2, 6, dtype=f.dtype)[:, ::2],
    ):
        with pytest.raises(ValueError):
            advance(x, bad, state, idx)
    for opts in ({"curvature_eps": -1}, {"maxstep": float("nan")}):
        with pytest.raises(ValueError):
            advance(x, f, state, idx, **opts)
    assert torch.all(x == 1) and torch.all(state.iteration == -1)


def test_selection_and_default(monkeypatch):
    x = torch.ones(1, 3, dtype=torch.float64)
    state = prepare(1, 1)
    args = (x, -x, state, torch.tensor([0], dtype=torch.int32))
    if importlib.util.find_spec("warp") is None:
        for backend in (None, "warp"):
            with pytest.raises(ModuleNotFoundError, match="warp"):
                lbfgs.lbfgs_step_coord(*args, backend=backend)
    for backend in ("hip", "triton", "auto", "unknown"):
        with pytest.raises(BackendUnavailableError):
            lbfgs.lbfgs_step_coord(*args, backend=backend)
    prepare_sel = resolve_backend(REFERENCE, operation="lbfgs_prepare_state")
    with pytest.raises(BackendUnavailableError):
        lbfgs.lbfgs_step_coord(*args, selection=prepare_sel)
    step = resolve_backend(REFERENCE, operation="lbfgs_step_coord")
    with pytest.raises(BackendUnavailableError):
        lbfgs.lbfgs_step_coord(*args, selection=step, backend="hip")
    monkeypatch.setattr(
        lbfgs, "resolve_backend", lambda *a, **kw: pytest.fail("re-resolved")
    )
    lbfgs.lbfgs_step_coord(*args, selection=step)
    assert state.iteration.item() == 0


def test_mixed_ring_decisions_are_local():
    """A full ring, a rejected candidate and a restart can coexist in one batch."""
    idx = torch.arange(3, dtype=torch.int32)
    state = prepare(3, 3, history_size=2)
    x = torch.zeros(3, 3, dtype=torch.float64)
    for i, values in enumerate(([8, 8, 8], [6, 6, 6], [2, 2, 2], [1, 3, 0])):
        x[:, 0] = i
        force = torch.zeros_like(x)
        force[:, 0] = x.new_tensor(values)
        advance(x, force, state, idx)
    assert state.history_count.tolist() == [2, 1, 0]
    assert state.end.tolist() == [1, 0, 0]
    assert state.n_loop.tolist() == [3, 2, -1]
    torch.testing.assert_close(state.direction[:, 0], x.new_tensor([1, 0.75, 0]))
    torch.testing.assert_close(x[:, 0], x.new_tensor([3.2, 3.2, 3]))


def test_uphill_model_restarts_before_application():
    """Inject an inconsistent scale to exercise the non-descent safeguard."""
    state = prepare(1, 1, history_size=2)
    idx = torch.zeros(1, dtype=torch.int32)
    x = torch.zeros(1, 3, dtype=torch.float64)
    advance(x, x.new_tensor([[2, 0, 0]]), state, idx)
    advance(x, x.new_tensor([[1, 0, 0]]), state, idx)
    assert state.history_count.item() == 1
    state.yy[0, 0] = -1
    before = x.clone()
    # Orthogonal force makes the corrupted initial inverse scale control the step.
    advance(x, x.new_tensor([[0, 3, 0]]), state, idx, curvature_eps=1)
    assert state.history_count.item() == state.end.item() == 0
    assert state.n_loop.item() == -1 and state.d0.item() == -3
    torch.testing.assert_close(x - before, x.new_tensor([[0, 0.2, 0]]))


def test_bad_cursor_is_rejected_before_writes():
    state = prepare(1, 1, history_size=2)
    state.end.fill_(2)
    x = torch.zeros(1, 3, dtype=torch.float64)
    with pytest.raises(ValueError, match="history ring"):
        advance(x, torch.ones_like(x), state, torch.zeros(1, dtype=torch.int32))
    assert state.iteration.item() == -1 and state.gg.item() == 0
