# SPDX-License-Identifier: Apache-2.0
"""CPU FP64 fixed-cell examples, independent of the Warp and Torch implementations."""

from collections import deque

import numpy as np
import pytest


class DenseLBFGSOracle:
    """One small system. Rebuild a dense inverse from the surviving pairs."""

    def __init__(self, history_size=6, curvature_eps=1e-10):
        if history_size < 1:
            raise ValueError("history_size must be positive")
        self.history = deque(maxlen=history_size)
        self.curvature_eps = curvature_eps
        self.base = None
        self.end = 0
        self.iteration = -1

    def _record(self, x, force):
        x_base, force_base = self.base
        s = x - x_base
        y = force_base - force
        # The upstream candidate overwrites the next ring slot before acceptance.
        if len(self.history) == self.history.maxlen:
            self.history.popleft()
        if s @ y > self.curvature_eps * np.sqrt((s @ s) * (y @ y)):
            self.history.append((s, y))
            self.end = (self.end + 1) % self.history.maxlen

    def _direction(self, force):
        if self.history:
            s, y = self.history[-1]
            identity = np.eye(force.size)
            inverse = identity * ((s @ y) / (y @ y))
            for s, y in self.history:
                rho = 1 / (s @ y)
                v = identity - rho * np.outer(s, y)
                inverse = v @ inverse @ v.T + rho * np.outer(s, s)
            direction = inverse @ force
            if force @ direction > 0:
                return direction
            self.history.clear()
            self.end = 0

        norm = np.linalg.norm(force)
        return force / norm if norm else np.zeros_like(force)

    def step(self, positions, forces, *, maxstep=0.2):
        """Return updated positions without modifying the force evaluation point."""
        x = np.asarray(positions, dtype=np.float64)
        f = np.asarray(forces, dtype=np.float64)
        if x.ndim != 2 or x.shape[1] != 3 or f.shape != x.shape:
            raise ValueError("positions and forces must both have shape (N, 3)")
        if self.base is not None:
            if x.size != self.base[0].size:
                raise ValueError("atom count changed without resetting the state")
            self._record(x.ravel(), f.ravel())
        self.base = x.flatten(), f.flatten()
        self.iteration += 1
        self.direction = self._direction(f.ravel()).reshape(x.shape)
        dmax = np.linalg.norm(self.direction, axis=1).max(initial=0.0)
        self.alpha_step = min(1.0, maxstep / dmax) if maxstep > 0 and dmax > 0 else 1.0
        return x + self.alpha_step * self.direction


def test_restart_normalizes_per_system_and_limits_per_atom():
    ref = DenseLBFGSOracle()
    x = np.zeros((2, 3))
    f = np.array([[3.0, 0, 0], [0, 4.0, 0]])
    moved = ref.step(x, f)
    np.testing.assert_allclose(moved, [[0.15, 0, 0], [0, 0.2, 0]], atol=1e-15, rtol=0)
    assert ref.alpha_step == pytest.approx(0.25)
    assert ref.iteration == 0 and not ref.history
    np.testing.assert_array_equal(x, 0)
    np.testing.assert_array_equal(f, [[3, 0, 0], [0, 4, 0]])


def test_coupled_quadratic_with_two_pairs():
    # E = (x² + 2xy + 4y² + z²)/2 - x. Exact minimum at (4/3, -1/3, 0).
    hessian = np.array([[1, 1, 0], [1, 4, 0], [0, 0, 1]])
    x = np.zeros((1, 3))
    ref = DenseLBFGSOracle(history_size=2)
    expected = [[1, 0, 0], [1.5, -0.5, 0], [4 / 3, -1 / 3, 0]]
    for i, target in enumerate(expected):
        force = [1, 0, 0] - x @ hessian
        displacement = np.asarray(target) - x[0]
        x = ref.step(x, force, maxstep=0)
        np.testing.assert_allclose(ref.direction[0], displacement, atol=1e-14, rtol=0)
        assert ref.alpha_step == 1
        np.testing.assert_allclose(x[0], target, atol=1e-14, rtol=0)
        assert ref.iteration == i and len(ref.history) == i and ref.end == i % 2
    np.testing.assert_allclose(x @ hessian, [[1, 0, 0]], atol=1e-14, rtol=0)


def test_rejection_overwrites_oldest_and_preserves_latest_scale():
    ref = DenseLBFGSOracle(history_size=2)
    # Prescribe evaluated points to isolate the ring from step clipping.
    for i, force in enumerate([8, 6, 2, 3]):
        ref.step([[i, 0, 0]], [[force, 0, 0]])
    assert len(ref.history) == 1 and ref.end == 0
    np.testing.assert_array_equal(ref.history[0][1], [4, 0, 0])
    np.testing.assert_allclose(ref.direction, [[0.75, 0, 0]], atol=1e-15, rtol=0)
    assert ref.alpha_step == pytest.approx(0.2 / 0.75)


def test_curvature_equality_is_rejected():
    ref = DenseLBFGSOracle(curvature_eps=0.6)
    ref.step([[0, 0, 0]], [[4, 4, 0]])
    ref.step([[1, 0, 0]], [[1, 0, 0]])  # s.y = 3, eps * |s| * |y| = 3
    assert not ref.history and ref.end == 0
    np.testing.assert_array_equal(ref.direction, [[1, 0, 0]])


def test_zero_force_restarts_and_clears_history():
    ref = DenseLBFGSOracle()
    x = ref.step([[0, 0, 0]], [[1, 0, 0]])
    np.testing.assert_array_equal(ref.step(x, [[0, 0, 0]]), x)
    assert not ref.history and ref.end == 0 and ref.alpha_step == 1


def test_empty_fixed_cell():
    empty = np.empty((0, 3))
    assert DenseLBFGSOracle().step(empty, empty).shape == (0, 3)


def test_invalid_history_or_geometry():
    with pytest.raises(ValueError, match="history_size"):
        DenseLBFGSOracle(history_size=0)
    ref = DenseLBFGSOracle()
    with pytest.raises(ValueError, match="shape"):
        ref.step(np.zeros((2, 3)), np.zeros((1, 3)))
    ref.step(np.ones((1, 3)), np.ones((1, 3)))
    with pytest.raises(ValueError, match="atom count"):
        ref.step(np.ones((2, 3)), np.ones((2, 3)))
    assert ref.iteration == 0
