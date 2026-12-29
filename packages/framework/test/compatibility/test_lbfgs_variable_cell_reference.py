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
"""Variable-cell L-BFGS chart, row convention and FIRE2 transition."""

import importlib.util

import pytest
import torch
from nvalchemiops.backend import BackendUnavailableError

from nvalchemi.data import Batch
from nvalchemi.dynamics import FIRE2VariableCell, FusedStage, LBFGSVariableCell
from nvalchemi.dynamics.hooks.cell_align import AlignCellHook
from nvalchemi.dynamics.sampler import SizeAwareSampler
from test.compatibility.test_lbfgs_reference import DEVICES, check_snapshot, snapshot
from test.compatibility.test_variable_cell_fire_reference import CellHarmonic, batch
from test.compatibility.test_variable_cell_workflow import Dataset, convergence

TORCH = "torch_reference"


class ElasticTrap(CellHarmonic):
    """E = (sum |x|² + |H|²)/2 - 4 log V, with tensile-positive stress."""

    def __call__(self, batch):
        h, x = batch.cell, batch.positions
        w = h.mT @ h
        w.index_add_(0, batch.batch_idx.long(), x.unsqueeze(-1) * x.unsqueeze(-2))
        vol = torch.linalg.det(h).abs()
        energy = 0.5 * w.diagonal(dim1=-2, dim2=-1).sum(1) - 4 * vol.log()
        return {
            "energy": energy,
            "forces": -x,
            "stress": (w - 4 * torch.eye(3, dtype=x.dtype, device=x.device))
            / vol[:, None, None],
        }


def optimizer(**kwargs):
    kwargs.setdefault("device_type", "cpu")
    return LBFGSVariableCell(ElasticTrap(), history_size=3, backend=TORCH, **kwargs)


def check_outputs(b):
    for name, value in ElasticTrap()(b).items():
        torch.testing.assert_close(getattr(b, name).reshape_as(value), value)


def test_first_packed_force_is_negative_energy_derivative():
    """Differentiate a row-cell deformation without using the Ops force map."""
    b = batch()
    d = optimizer(cell_force_scale=1.7)
    x, h = b.positions.clone(), b.cell.clone()
    d.step(b)
    check_outputs(b)
    assert d._state.iteration.tolist() == [0, 0]
    assert d._state.history_count.tolist() == [0, 0]
    torch.testing.assert_close(d._state.ref_cell, h.mT.flip((-1, -2)))
    for i, rows in enumerate((slice(0, 2), slice(2, 5))):
        k = 1.7 * len(x[rows])
        assert d._state.kappa[i] == pytest.approx(k)
        saved = snapshot(d, i)
        packed = saved["force_base"]
        torch.testing.assert_close(packed[:-2], -x[rows].flip(1))
        # Row-space H @ (I + delta/k)^T, x @ (I + delta/k)^T.
        strain = torch.zeros(3, 3, dtype=h.dtype, requires_grad=True)
        right = torch.eye(3, dtype=h.dtype) + strain.mT / k
        trial = h[i] @ right
        e = (
            (x[rows] @ right).square().sum() + trial.square().sum()
        ) / 2 - 4 * torch.linalg.det(trial).log()
        negative = -torch.autograd.grad(e, strain)[0]
        expected = negative[[2, 1, 0, 1, 0, 0], [2, 2, 2, 1, 1, 0]]
        torch.testing.assert_close(
            packed[-2:].flatten(), expected, atol=1e-12, rtol=1e-11
        )
    assert not torch.equal(h, b.cell)
    assert not torch.equal(x, b.positions)
    assert not torch.triu(b.cell, 1).any()


@pytest.mark.parametrize("backend", [None, "warp"])
def test_variable_legacy_binding(backend):
    if importlib.util.find_spec("warp") is None:
        with pytest.raises(ModuleNotFoundError, match="warp"):
            LBFGSVariableCell(ElasticTrap(), backend=backend).step(batch())


@pytest.mark.parametrize("backend", ["auto", "hip", "triton", "unknown"])
def test_backend_fails_before_allocation(backend):
    b = batch()
    d = LBFGSVariableCell(ElasticTrap(), backend=backend)
    with pytest.raises(BackendUnavailableError):
        d.step(b)
    assert getattr(d, "_state", None) is None


def fire(steps, device="cpu"):
    return FIRE2VariableCell(
        ElasticTrap(), dt=0.05, n_steps=steps, backend=TORCH, device_type=device
    )


def rotate_batch(b):
    """Produce skew periodic input without changing the underlying lattice."""
    q = b.cell.new_tensor([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    b.positions.copy_(b.positions @ q)
    b.cell.copy_(b.cell @ q)
    return b


@pytest.mark.parametrize("skew", [False, True])
def test_admission_is_read_only_and_dispatch_pinned(monkeypatch, skew):
    import nvalchemiops.lbfgs as ops

    import nvalchemi._backend as dispatch
    import nvalchemi.dynamics._ops.lbfgs as bridge

    hook = AlignCellHook()
    b = batch()
    expected = b.cell.clone()
    if skew:
        rotate_batch(b)
    old = b.clone()
    d = optimizer(hooks=[hook])
    monkeypatch.setattr(bridge, "find_spec", lambda name: object())
    d._ensure_state_initialized(b)
    assert d._backend_selection.operation == "lbfgs_step_coord_cell"
    assert d._prepare_selection.operation == "lbfgs_prepare_state"
    assert d._cell_selection.operation == "lbfgs_prepare_cell_state"
    assert torch.equal(old.cell, b.cell) and torch.equal(old.positions, b.positions)
    torch.testing.assert_close(d._state.ref_cell, expected.mT.flip((-1, -2)))
    assert hook._selection.family == TORCH

    def fail(*a, **kw):
        pytest.fail("re-resolved during step or arrival")

    monkeypatch.setattr(ops, "resolve_backend", fail)
    monkeypatch.setattr(dispatch, "resolve_backend", fail)
    d.backend = "hip"
    d.step(b)
    d.step(b)
    check_outputs(b)
    if not skew:
        rotate_batch(old)
    new = d._make_new_state(1, old)
    torch.testing.assert_close(new.ref_cell, expected[1:].mT.flip((-1, -2)))
    assert d._state.history_count.tolist() == [1, 1]
    assert new.iteration.item() == -1


def test_alignment_and_group_rejections():
    skew = rotate_batch(batch())
    with pytest.raises(ValueError, match="AlignCellHook"):
        optimizer().step(skew)
    with pytest.raises(ValueError, match="frequency=1"):
        optimizer(hooks=[AlignCellHook(frequency=2)]).step(skew)
    skew.pbc[1].zero_()
    with pytest.raises(ValueError, match=r"\[1\]"):
        optimizer(hooks=[AlignCellHook()]).step(skew)
    with pytest.raises(NotImplementedError, match="by_group"):
        optimizer(by_group=True)


def test_enclosing_alignment_agrees_with_prealigned_start():
    """Preview the enclosing hook without an upstream Warp import."""
    initial = batch()
    warm = fire(3)
    refine = optimizer(n_steps=3)
    stage = FusedStage(
        [(0, warm), (1, refine)], device_type="cpu", hooks=[AlignCellHook()]
    )
    result = stage.run(rotate_batch(batch()), n_steps=6)
    baseline = optimizer(n_steps=3)
    independent = FusedStage([(0, fire(3)), (1, baseline)], device_type="cpu")
    reference = independent.run(initial, n_steps=6)
    torch.testing.assert_close(refine._state.ref_cell, baseline._state.ref_cell)
    for key in ("positions", "cell", "stress", "forces", "energy"):
        torch.testing.assert_close(getattr(result, key), getattr(reference, key))


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_fire2_handoff(dtype, device):
    """Replay both stages independently while holding the admitted chart fixed."""
    if device == "cuda":
        with torch.cuda.stream(torch.cuda.Stream()):
            replay_handoff(dtype, device)
    else:
        replay_handoff(dtype, device)


def replay_handoff(dtype, device):
    b = batch(dtype, device)
    control = batch(dtype, device)
    chart = b.cell.clone()
    warm = fire(3, device)
    refine = optimizer(n_steps=5, maxstep=0.09, device_type=device)
    stage = FusedStage([(0, warm), (1, refine)], device_type=device)
    solo_fire = fire(3, device)
    solo_lbfgs = optimizer(maxstep=0.09, device_type=device)
    solo_lbfgs._ensure_state_initialized(control)
    inactive = [snapshot(solo_lbfgs, i) for i in range(2)]
    errors = {}
    atol, rtol = (2e-6, 2e-5) if dtype == torch.float32 else (1e-12, 1e-11)

    def check(key, got, expected):
        torch.testing.assert_close(got, expected, atol=atol, rtol=rtol, msg=key)
        errors[key] = max(errors.get(key, 0), (got - expected).abs().max().item())

    for i in range(8):
        before = b.positions.clone()
        stage.step(b)
        if i < 3:
            solo_fire.step(control)
            for s in range(2):
                check_snapshot(refine, s, inactive[s])
            if i == 2:
                assert not torch.equal(chart, b.cell)
                handoff = b.clone()
                saved = {k: v.clone() for k, v in warm._state}
        else:
            solo_lbfgs.step(control)
            for key, value in saved.items():
                assert torch.equal(warm._state[key], value), key
            assert refine._state.iteration.tolist() == [i - 3] * 2
            assert (b.positions - before).norm(dim=1).max() <= 0.09 + atol
            for key, expected in solo_lbfgs._state:
                value = refine._state[key]
                if value.is_floating_point():
                    torch.testing.assert_close(
                        value, expected, atol=atol, rtol=rtol, msg=key
                    )
                else:
                    assert torch.equal(value, expected), key
            if i == 3:
                assert refine._state.history_count.tolist() == [0, 0]
                assert not refine._state.s_history.any()
                assert not refine._state.y_history.any()
                # At entry Phi is measured from the admission cell, not identity.
                phi = torch.linalg.solve(chart, handoff.cell).mT
                check(
                    "entry_phi_inv",
                    refine._state.phi_inv,
                    torch.linalg.inv(phi).flip((-1, -2)),
                )
                for s, (atoms, packed) in enumerate(
                    ((slice(0, 2), slice(0, 2)), (slice(2, 5), slice(4, 7)))
                ):
                    check(
                        "entry_force",
                        refine._state.force_base[packed],
                        (handoff.forces[atoms] @ phi[s]).flip(-1),
                    )
        check_outputs(b)
        for key in ("positions", "cell", "forces", "stress"):
            check(key, getattr(b, key), getattr(control, key))
    assert b.status.flatten().tolist() == [2, 2]
    assert warm._state.cell_velocities.abs().max() > 0
    assert refine._state.history_count.tolist() == [3, 3]
    print(dtype, device, "FIRE2 3 + LBFGS 5", errors)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_analytic_relaxation(dtype, device):
    """Stop two ragged systems on the native joint force and stress criterion."""
    b = batch(dtype, device)
    d = optimizer(
        device_type=device, convergence_hook=convergence(fmax=1e-4, stress=1e-4)
    )
    stage = FusedStage([(0, fire(3, device)), (1, d)], device_type=device)
    result = stage.run(b, n_steps=50)
    assert result.status.flatten().tolist() == [2, 2]
    assert stage.step_count < 50
    check_outputs(result)
    fmax = result.forces.norm(dim=1).max().item()
    smax = result.stress.abs().max().item()
    print(dtype, device, "updates, max force, stress", stage.step_count, fmax, smax)
    assert fmax < 1e-4 and smax < 1e-4
    torch.testing.assert_close(
        result.cell,
        2 * torch.eye(3, dtype=dtype, device=device).expand_as(result.cell),
        atol=3e-4,
        rtol=0,
    )


def test_mixed_stage_ownership():
    """One system can enter L-BFGS while its neighbor is still moving in FIRE2."""
    b = batch()
    warm, refine = fire(6), optimizer(n_steps=6)
    stage = FusedStage([(0, warm), (1, refine)], device_type="cpu")
    stage.step(b)
    waiting = snapshot(refine, 1)
    frozen = {key: value[0].clone() for key, value in warm._state}
    b.status[0] = 1
    stage.step(b)
    assert refine._state.iteration.tolist() == [0, -1]
    check_snapshot(refine, 1, waiting)
    for key, value in frozen.items():
        assert torch.equal(warm._state[key][0], value)
    saved = snapshot(refine, 0)
    saved_cell = b.cell[0].clone()
    b.status[0] = 2
    b.status[1] = 1
    stage.step(b)
    assert refine._state.iteration.tolist() == [0, 0]
    check_snapshot(refine, 0, saved)
    assert torch.equal(saved_cell, b.cell[0])
    check_outputs(b)


def test_cell_restart_and_ragged_permutation():
    """The reference, its two packed rows and live pairs move with each graph."""
    b = batch()
    d = optimizer()
    for _ in range(4):
        d.step(b)
    order = torch.tensor([1, 0])
    resumed = optimizer()
    restored = b.clone()
    resumed._ensure_state_initialized(restored)
    resumed.load_state_dict(d.state_dict())
    restored = restored.index_select(order)
    resumed.redistribute_state(order)
    for i in range(2):
        check_snapshot(resumed, i, snapshot(d, 1 - i))
    for _ in range(2):
        d.step(b)
        resumed.step(restored)
        for key in ("cell", "positions", "forces", "stress"):
            torch.testing.assert_close(
                getattr(restored, key), getattr(b.index_select(order), key)
            )
        for i in range(2):
            check_snapshot(resumed, i, snapshot(d, 1 - i))


def test_refill_rebuilds_packed_segments_and_forgets_old_reference():
    dataset = Dataset()
    # The third graph has a different cell and a different number of atoms
    # than the first. Its chart must be independent of the surviving graph.
    sampler = SizeAwareSampler(dataset, max_atoms=6, max_batch_size=2)
    d = optimizer(cell_force_scale=1.25, sampler=sampler)
    b = sampler.build_initial_batch()
    for _ in range(4):
        d.step(b)
    survivor = snapshot(d, 1)
    b.status = torch.tensor([[1], [0]])
    updated = d.refill_check(b, 1)
    assert updated.source_index.flatten().tolist() == [1, 2]
    check_snapshot(d, 0, survivor)
    assert d._state.iteration.tolist() == [3, -1]
    assert d._state.history_count.tolist() == [3, 0]
    assert d._state.kappa.tolist() == [3.75, 3.75]
    assert not d._state.s_history[5:].any()
    assert not d._state.y_history[5:].any()
    torch.testing.assert_close(d._state.ref_cell[1], updated.cell[1].mT.flip((-1, -2)))
    one = Batch.from_data_list([updated.to_data_list()[1].clone()])
    independent = optimizer(cell_force_scale=1.25)
    independent.step(one)
    for _ in range(2):
        d.step(updated)
        if d._state.iteration[1].item() == 0:
            break
    check_snapshot(d, 1, snapshot(independent, 0))
    torch.testing.assert_close(updated.positions[3:], one.positions)
    torch.testing.assert_close(updated.cell[1:], one.cell)
    check_outputs(updated)


@pytest.mark.skipif(
    not (torch.version.hip and torch.cuda.is_available()),
    reason="requires a visible DCU",
)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_cross_device_handoff(dtype):
    """Independent CPU and DCU trajectories including ring wrap and stage exit."""
    atol, rtol = (3e-6, 3e-5) if dtype == torch.float32 else (1e-12, 1e-11)
    errors = {}
    stages = []
    with torch.cuda.stream(torch.cuda.Stream()):
        for device in ("cpu", "cuda"):
            refine = optimizer(n_steps=5, maxstep=0.09, device_type=device)
            stages.append(
                (
                    FusedStage([(0, fire(3, device)), (1, refine)], device_type=device),
                    refine,
                    batch(dtype, device),
                )
            )
        (ref, first, cpu), (actual, second, gpu) = stages
        for _ in range(8):
            ref.step(cpu)
            actual.step(gpu)
            assert torch.equal(cpu.status, gpu.status.cpu())
            for name in ("iteration", "end", "history_count", "n_loop"):
                assert torch.equal(first._state[name], second._state[name].cpu())
            for a, b, names in (
                (cpu, gpu, ("cell", "positions", "forces", "stress")),
                (first._state, second._state, ("ref_cell", "direction", "alpha_step")),
            ):
                for name in names:
                    left, right = getattr(a, name), getattr(b, name).cpu()
                    torch.testing.assert_close(
                        left, right, atol=atol, rtol=rtol, msg=name
                    )
                    errors[name] = max(
                        errors.get(name, 0), (left - right).abs().max().item()
                    )
    print(dtype, "CPU vs DCU", errors)
