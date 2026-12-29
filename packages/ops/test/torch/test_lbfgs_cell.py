# SPDX-License-Identifier: Apache-2.0
"""Variable-cell L-BFGS versus an independent per-system dense FP64 step."""

import sys
from dataclasses import replace
from types import ModuleType

import numpy as np
import pytest
import torch
from test_lbfgs_oracle import DenseLBFGSOracle

from nvalchemiops import backend as registry
from nvalchemiops import lbfgs
from nvalchemiops.backend import BackendUnavailableError, resolve_backend

TORCH = "torch_reference"
LOWER = np.triu_indices(3)[::-1]  # Lower triangle in column order.


def dense_step(ref, h0, h, x, f, stress, scale, limit):
    """Solve in NumPy row storage and bisect the Cartesian trust-region bound."""
    k = scale * len(x)
    phi = np.linalg.solve(h0.T, h.T).T
    u = np.linalg.solve(phi, x.T).T
    conjugate = np.linalg.solve(phi, stress.T).T * (-abs(np.linalg.det(h)) / k)
    packed = np.vstack((u, (k * phi)[LOWER].reshape(2, 3)))
    force = np.vstack((f @ phi, conjugate[LOWER].reshape(2, 3)))
    ref.step(packed, force, maxstep=0)
    du = ref.direction[:-2]
    delta = np.zeros((3, 3))
    delta[LOWER] = ref.direction[-2:].ravel() / k
    a = np.linalg.norm(du @ phi.T + u @ delta.T, axis=1).max()
    b = np.linalg.norm(du @ delta.T, axis=1).max()
    lo, hi = 0.0, 1.0
    if limit > 0 and a + b > limit:
        for _ in range(60):
            mid = (lo + hi) / 2
            if mid * a + mid**2 * b <= limit:
                lo = mid
            else:
                hi = mid
    updated = phi + hi * delta
    return (u + hi * du) @ updated.T, updated @ h0, a, b, hi


def geometry(dtype=torch.float64, device="cpu"):
    """An aligned, skew batch with unequal sizes and a deformed starting chart."""
    ptr = torch.tensor([0, 1, 4], dtype=torch.int32, device=device)
    idx = torch.tensor([0, 1, 1, 1], dtype=torch.int32, device=device)
    h0 = torch.tensor(
        [
            [[3, 0, 0], [0.6, 4, 0], [-0.4, 0.7, 5]],
            [[4, 0, 0], [-0.2, 3, 0], [0.4, -0.1, 3.5]],
        ],
        dtype=dtype,
        device=device,
    )
    phi = h0.new_tensor([[1.1, 0, 0], [-0.2, 0.9, 0], [0.1, 0.05, 1.05]])
    x = h0.new_tensor([[1, 2, -0.4], [0.2, 0.3, 1.4], [1, -1, 0.5], [-0.2, 1.5, 2]])
    return ptr, idx, h0, phi @ h0, x


def compare_cell(dtype, device):
    """Check the coupled search, packed ring and realized Cartesian motion."""
    ptr, idx, h0, h, x = geometry(dtype, device)
    scale, limit = 1.3, 0.05
    kw = dict(dtype=dtype, device=device)
    state = lbfgs.lbfgs_prepare_state(8, 2, history_size=2, backend=TORCH, **kw)
    chart = lbfgs.lbfgs_prepare_cell_state(
        ptr, h0, cell_force_scale=scale, backend=TORCH, **kw
    )
    step = resolve_backend(TORCH, operation="lbfgs_step_coord_cell", **kw)
    eps = 1e-6 if dtype == torch.float32 else 1e-10
    refs = [DenseLBFGSOracle(2, eps) for _ in range(2)]
    packed_refs = [DenseLBFGSOracle(2, eps) for _ in range(2)]
    atol, rtol = (2e-6, 2e-5) if dtype == torch.float32 else (1e-12, 1e-11)
    errors = {}

    def check(name, actual, expected):
        value = actual.cpu().numpy()
        # Successive packed bases differ by O(limit). Rounding each before
        # subtraction amplifies FP32 error in *unscaled* search quantities.
        unscaled = name in {"direction", "linear", "quadratic"}
        budget = 3e-5 if dtype == torch.float32 and unscaled else atol
        np.testing.assert_allclose(
            value, expected, atol=budget, rtol=rtol, err_msg=name
        )
        errors[name] = max(errors.get(name, 0), float(np.abs(value - expected).max()))

    for iteration in range(7):
        before = x.clone()
        old = h.clone()
        f = -x * x.new_tensor([1, 2, 3])
        stress = h.new_tensor(
            [[0.03, -0.01, 0.02], [-0.01, 0.01, 0.005], [0.02, 0.005, -0.02]]
        )
        stress = stress.repeat(2, 1, 1)
        saved = (f.clone(), stress.clone())
        assert (
            lbfgs.lbfgs_step_coord_cell(
                x, h, f, stress, state, chart, idx, maxstep=limit, selection=step
            )
            is None
        )
        assert torch.equal(f, saved[0]) and torch.equal(stress, saved[1])
        assert torch.equal(chart.ref_cell, h0)
        for s, ref in enumerate(refs):
            atoms = (slice(0, 1), slice(1, 4))[s]
            rows = (slice(0, 3), slice(3, 8))[s]
            inputs = (h0[s], old[s], before[atoms], f[atoms], stress[s])
            r, cell, a, b, alpha = dense_step(
                ref, *(v.cpu().double().numpy() for v in inputs), scale, limit
            )
            check("positions", x[atoms], r)
            check("cell", h[s], cell)
            # Isolate two-loop accuracy from chart rounding at the saved bases.
            packed_ref = packed_refs[s]
            packed_ref.step(
                state.x_base[rows].cpu().numpy(), state.force_base[rows].cpu().numpy()
            )
            check("two_loop", state.direction[rows], packed_ref.direction)
            check("direction", state.direction[rows], ref.direction)
            check(
                "packed_step",
                state.alpha_step[s] * state.direction[rows],
                alpha * ref.direction,
            )
            check("packed", state.x_base[rows].flatten(), ref.base[0])
            check("force", state.force_base[rows].flatten(), ref.base[1])
            check("linear", state.dmax[s], a)
            check("quadratic", state.dquad[s], b)
            check("alpha", state.alpha_step[s], alpha)
            assert state.iteration[s] == iteration
            assert state.history_count[s] == len(ref.history)
            assert state.end[s] == ref.end
            assert (x[atoms] - before[atoms]).norm(dim=1).max() <= limit + atol
    assert state.history_count.tolist() == [2, 2]
    print(dtype, device, "variable-cell max absolute errors", errors)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_ragged_trajectory(dtype):
    compare_cell(dtype, "cpu")


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires a visible accelerator"
)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_cell_on_current_stream(dtype):
    with torch.cuda.stream(torch.cuda.Stream()):
        compare_cell(dtype, "cuda")


@pytest.mark.parametrize("limit", [0.08, 0.0])
def test_linear_cancellation_still_limits_quadratic_motion(limit):
    # u=1, du=-1/sqrt(2), dPhi_xx=1/sqrt(2) gives dr_x=-alpha²/2.
    x = torch.tensor([[1.0, 0, 0]], dtype=torch.float64)
    h = torch.eye(3, dtype=x.dtype)[None]
    stress = torch.zeros_like(h)
    stress[0, 0, 0] = -1
    idx = torch.zeros(1, dtype=torch.int32)
    chart = lbfgs.lbfgs_prepare_cell_state(
        torch.tensor([0, 1], dtype=torch.int32), h, backend=TORCH
    )
    state = lbfgs.lbfgs_prepare_state(3, 1, backend=TORCH)
    lbfgs.lbfgs_step_coord_cell(
        x, h, -x, stress, state, chart, idx, maxstep=limit, backend=TORCH
    )
    assert state.dmax.item() == 0
    assert state.dquad.item() == pytest.approx(0.5)
    assert state.alpha_step.item() == pytest.approx(0.4 if limit else 1)
    assert x[0, 0] == pytest.approx(0.92 if limit else 0.5)


def inputs():
    ptr, idx, h0, h, x = geometry()
    state = lbfgs.lbfgs_prepare_state(8, 2, backend=TORCH)
    chart = lbfgs.lbfgs_prepare_cell_state(ptr, h0, backend=TORCH)
    return dict(
        positions=x,
        cell=h,
        forces=-x,
        stress=torch.zeros_like(h),
        state=state,
        cell_state=chart,
        batch_idx=idx,
    )


def test_cell_force_by_virtual_work():
    """Compare six chart forces with energy differences at fixed chart atoms."""
    args = inputs()
    h = args["cell"].numpy().copy()
    x = args["positions"].numpy().copy()
    chart = args["cell_state"]
    # E = sum |r|² / 2 + sum |H|² / 2. Differentiate under left strain.
    for s, rows in enumerate((slice(0, 1), slice(1, 4))):
        virial = x[rows].T @ x[rows] + h[s] @ h[s].T
        args["stress"][s] = torch.from_numpy(virial / abs(np.linalg.det(h[s])))
    lbfgs.lbfgs_step_coord_cell(**args, backend=TORCH)
    for s, rows in enumerate((slice(0, 1), slice(1, 4))):
        h0 = chart.ref_cell[s].numpy()
        phi = h[s] @ np.linalg.inv(h0)
        u = np.linalg.solve(phi, x[rows].T)
        k = len(x[rows])

        def energy(delta):
            deformation = phi + delta / k
            return (
                np.sum((deformation @ u) ** 2) + np.sum((deformation @ h0) ** 2)
            ) / 2

        predicted = torch.cat((chart.cell_force_a[s], chart.cell_force_b[s]))
        for component, (i, j) in enumerate(zip(*LOWER, strict=True)):
            delta = np.zeros((3, 3))
            delta[i, j] = 1e-5
            actual = (energy(-delta) - energy(delta)) / 2e-5
            assert predicted[component].item() == pytest.approx(
                actual, abs=2e-9, rel=1e-9
            )


def test_reference_capture_topology_and_zero_step():
    ptr, idx, h0, h, x = geometry()
    original = h0.clone()
    chart = lbfgs.lbfgs_prepare_cell_state(ptr, h0, backend=TORCH)
    assert chart.ext_atom_ptr.tolist() == [0, 3, 8]
    assert chart.ext_batch_idx.tolist() == [0] * 3 + [1] * 5
    assert chart.kappa.tolist() == [1.0, 3.0]
    h0.zero_()
    ptr.zero_()
    torch.testing.assert_close(chart.ref_cell, original)
    torch.testing.assert_close(chart.ref_cell_inv, torch.linalg.inv(original))
    state = lbfgs.lbfgs_prepare_state(8, 2, backend=TORCH)
    saved = x.clone(), h.clone()
    lbfgs.lbfgs_step_coord_cell(
        x, h, torch.zeros_like(x), torch.zeros_like(h), state, chart, idx, backend=TORCH
    )
    torch.testing.assert_close(x, saved[0], atol=1e-12, rtol=0)
    torch.testing.assert_close(h, saved[1], atol=1e-12, rtol=0)
    assert state.alpha_step.tolist() == [1, 1]


@pytest.mark.parametrize(
    "ptr", [[], [0], [1, 2], [0, 0], [0, 2, 2], [0, 3, 1], [0, 2147483647]]
)
def test_bad_topology_before_allocation(ptr):
    h = torch.eye(3, dtype=torch.float64).repeat(max(len(ptr) - 1, 0), 1, 1)
    with pytest.raises(ValueError, match="atom_ptr"):
        lbfgs.lbfgs_prepare_cell_state(
            torch.tensor(ptr, dtype=torch.int32), h, backend=TORCH
        )


@pytest.mark.parametrize(
    "case",
    ["index", "device", "dtype", "alignment", "singular", "nonfinite", "grad", "view"],
)
def test_bad_reference(case):
    ptr, _, h, _, _ = geometry()
    kw = {}
    if case == "index":
        ptr = ptr.long()
    if case == "device":
        kw["device"] = "meta"
    if case == "dtype":
        h = h.float()
    if case == "alignment":
        h[0, 0, 2] = 2e-8
    if case == "singular":
        h[1, 2, 2] = 0
    if case == "nonfinite":
        h[0, 0, 0] = torch.inf
    if case == "grad":
        h.requires_grad_()
    if case == "view":
        h = h.mT
    with pytest.raises((ValueError, BackendUnavailableError)):
        lbfgs.lbfgs_prepare_cell_state(ptr, h, backend=TORCH, **kw)


@pytest.mark.parametrize("scale", [-1, 0, 1e-50, float("inf"), float("nan")])
def test_scale_must_be_positive_and_representable(scale):
    ptr, _, h, _, _ = geometry(torch.float32)
    with pytest.raises(ValueError):
        lbfgs.lbfgs_prepare_cell_state(
            ptr, h, dtype=h.dtype, cell_force_scale=scale, backend=TORCH
        )


@pytest.mark.parametrize(
    "case",
    [
        "topology",
        "ptr",
        "batch",
        "width",
        "kappa",
        "history",
        "cell",
        "state",
        "alias",
        "overlap",
        "scratch",
        "grad",
        "dtype",
        "stress",
        "layout",
        "nonfinite",
    ],
)
def test_bad_step_is_atomic(case):
    args = inputs()
    chart = args["cell_state"]
    if case == "topology":
        chart.ext_batch_idx[1] = 1
    if case == "ptr":
        chart.ext_atom_ptr[1] = -1
    if case == "batch":
        args["batch_idx"][1] = 0
    if case == "width":
        args["batch_idx"] = args["batch_idx"].long()
    if case == "kappa":
        chart.kappa[1] = 0
    if case == "history":
        args["state"].end[1] = 6
    if case == "cell":
        args["cell"][1].zero_()
    if case == "state":
        args["state"] = lbfgs.lbfgs_prepare_state(4, 2, backend=TORCH)
    if case == "alias":
        args["forces"] = args["positions"]
    if case == "overlap":
        args["cell"] = chart.ref_cell
    if case == "scratch":
        chart.ext_forces = chart.ext_forces[:-1]
    if case == "grad":
        args["stress"].requires_grad_()
    if case == "dtype":
        args["forces"] = args["forces"].float()
    if case == "stress":
        args["stress"] = args["stress"][:1]
    if case == "nonfinite":
        args["stress"][1, 0, 0] = torch.inf
    if case == "layout":
        args["cell"] = args["cell"].mT
    tensors = [
        args["positions"],
        args["cell"],
        *vars(chart).values(),
        *vars(args["state"]).values(),
    ]
    saved = [t.clone() for t in tensors]
    with pytest.raises(ValueError):
        lbfgs.lbfgs_step_coord_cell(**args, backend=TORCH)
    for tensor, original in zip(tensors, saved, strict=True):
        assert torch.equal(tensor, original)


@pytest.mark.parametrize("backend", [None, "warp", "auto", "hip", "triton", "missing"])
def test_backend_boundary(backend, monkeypatch):
    monkeypatch.setitem(sys.modules, "nvalchemiops.torch.lbfgs", None)
    ptr, _, h, _, _ = geometry()
    error = (
        ModuleNotFoundError if backend in (None, "warp") else BackendUnavailableError
    )
    with pytest.raises(error):
        lbfgs.lbfgs_prepare_cell_state(ptr, h, backend=backend)
    with pytest.raises(error):
        lbfgs.lbfgs_step_coord_cell(**inputs(), backend=backend)


def test_resolved_selections_and_wrong_operation(monkeypatch):
    ptr, _, h, _, _ = geometry()
    args = inputs()
    setup = resolve_backend(
        TORCH, operation="lbfgs_prepare_cell_state", features={"variable_cell"}
    )
    step = resolve_backend(
        TORCH, operation="lbfgs_step_coord_cell", features={"variable_cell"}
    )
    fixed = resolve_backend(TORCH, operation="lbfgs_step_coord")
    monkeypatch.setattr(
        lbfgs, "resolve_backend", lambda *a, **k: pytest.fail("resolved twice")
    )
    with pytest.raises(BackendUnavailableError):
        lbfgs.lbfgs_prepare_cell_state(ptr, h, selection=step)
    with pytest.raises(BackendUnavailableError):
        lbfgs.lbfgs_step_coord_cell(**args, selection=fixed)
    with pytest.raises(BackendUnavailableError):
        lbfgs.lbfgs_step_coord_cell(**args, selection=step, backend="warp")
    args["cell_state"] = lbfgs.lbfgs_prepare_cell_state(ptr, h, selection=setup)
    lbfgs.lbfgs_step_coord_cell(**args, selection=step)
    assert args["state"].iteration.tolist() == [0, 0]


def test_autocast_cannot_narrow_chart():
    ptr, idx, h0, h, x = geometry(torch.float32)
    chart = lbfgs.lbfgs_prepare_cell_state(ptr, h0, dtype=x.dtype, backend=TORCH)
    state = lbfgs.lbfgs_prepare_state(8, 2, dtype=x.dtype, backend=TORCH)
    with torch.autocast("cpu"), pytest.raises(ValueError, match="autocast"):
        lbfgs.lbfgs_step_coord_cell(
            x, h, -x, torch.zeros_like(h), state, chart, idx, backend=TORCH
        )


def test_alternate_registered_executor(monkeypatch):
    """A separate strategy can serve both ABIs solely via executor metadata."""
    args = inputs()
    ptr, _, h0, _, _ = geometry()
    module = ModuleType("nvalchemiops.test_alternate_lbfgs_cell")
    monkeypatch.setitem(sys.modules, module.__name__, module)
    seen = []

    def setup(atom_ptr, cell, **kwargs):
        seen.append(("setup", kwargs["cell_force_scale"]))
        return args["cell_state"]

    def step(positions, cell, forces, stress, state, chart, idx, **kwargs):
        assert chart is args["cell_state"] and positions is args["positions"]
        seen.append(("step", kwargs["maxstep"]))

    module.lbfgs_prepare_cell_state = setup
    module.lbfgs_step_coord_cell = step
    registry_copy = registry.ImplementationRegistry(registry.backend_capabilities())
    monkeypatch.setattr(registry, "DEFAULT_IMPLEMENTATION_REGISTRY", registry_copy)
    monkeypatch.setattr(lbfgs, "DEFAULT_IMPLEMENTATION_REGISTRY", registry_copy)
    for name in ("lbfgs_prepare_cell_state", "lbfgs_step_coord_cell"):
        entry = next(i for i in registry.backend_capabilities() if i.operation == name)
        registry_copy.register(
            replace(
                entry,
                implementation_id=f"test.{name}",
                executor=module.__name__,
                strategy="alternate",
                default_strategy=False,
            )
        )
    args["cell_state"] = lbfgs.lbfgs_prepare_cell_state(
        ptr, h0, backend="test.lbfgs_prepare_cell_state", cell_force_scale=1.7
    )
    lbfgs.lbfgs_step_coord_cell(
        **args, backend="test.lbfgs_step_coord_cell", maxstep=0.15
    )
    assert seen == [("setup", 1.7), ("step", 0.15)]
