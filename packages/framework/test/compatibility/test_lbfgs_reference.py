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
"""Public fixed-cell L-BFGS dispatch and segmented history lifecycle."""

import importlib.util

import pytest
import torch
from nvalchemiops.backend import BackendUnavailableError

from nvalchemi.data import AtomicData, Batch
from nvalchemi.dynamics import LBFGS, FusedStage, LBFGSVariableCell
from nvalchemi.dynamics.base import ConvergenceHook
from nvalchemi.dynamics.hooks import FreezeAtomsHook
from nvalchemi.dynamics.optimizers.lbfgs import _DOF_LEVEL
from nvalchemi.dynamics.sampler import SizeAwareSampler
from nvalchemi.dynamics.sinks import HostMemory
from nvalchemi.models.base import BaseModelMixin, ModelConfig

DEVICES = [
    "cpu",
    pytest.param(
        "cuda",
        marks=pytest.mark.skipif(
            not (torch.version.hip and torch.cuda.is_available()),
            reason="requires visible accelerator",
        ),
    ),
]


class Harmonic(BaseModelMixin):
    """Independent anisotropic wells with an analytic minimum at the origin."""

    def __init__(self):
        self.model_config = ModelConfig(outputs=frozenset({"energy", "forces"}))

    @property
    def embedding_shapes(self):
        return {}

    def compute_embeddings(self, data, **kwargs):
        return data

    def __call__(self, batch):
        x = batch.positions
        gradient = x * x.new_tensor([1, 2, 3])
        energy = x.new_zeros(batch.num_graphs)
        energy.index_add_(0, batch.batch_idx.long(), (gradient * x).sum(1) * 0.5)
        return {"forces": -gradient, "energy": energy}


def geometry(counts=(1, 4, 2), dtype=torch.float64, device="cpu"):
    rows = []
    for i, n in enumerate(counts):
        x = torch.arange(1, n * 3 + 1, dtype=dtype).reshape(n, 3) / 13 + 0.08 * i
        row = AtomicData(
            positions=x,
            atomic_numbers=torch.ones(n, dtype=torch.long),
            forces=torch.zeros_like(x),
            energy=torch.zeros(1, 1, dtype=dtype),
            cell=(torch.eye(3, dtype=dtype) * 5)[None],
            pbc=torch.ones(1, 3, dtype=torch.bool),
        )
        row.add_system_property("source_index", torch.tensor([[i]]))
        rows.append(row)
    return Batch.from_data_list(rows).to(device)


def optimizer(**kwargs):
    return LBFGS(Harmonic(), history_size=3, backend="torch_reference", **kwargs)


def snapshot(d, i):
    """Capture all system rows and the corresponding ragged atom rows."""
    state = d._state
    a, b = state.level_ptr(_DOF_LEVEL)[i : i + 2].tolist()
    return {
        k: (v[a:b] if k in state.level_keys[_DOF_LEVEL] else v[i]).clone()
        for k, v in state
    }


def check_snapshot(d, i, saved):
    current = snapshot(d, i)
    assert current.keys() == saved.keys()
    for key, value in saved.items():
        assert torch.equal(current[key], value), key


def test_public_dispatch_is_pinned_even_with_warp_present(monkeypatch):
    import nvalchemiops.lbfgs as ops

    import nvalchemi.dynamics._ops.lbfgs as bridge

    b = geometry()
    d = optimizer()
    monkeypatch.setattr(bridge, "find_spec", lambda name: object())
    d.step(b)
    assert d._backend_selection.operation == "lbfgs_step_coord"
    assert d._prepare_selection.operation == "lbfgs_prepare_state"
    assert (
        d._backend_selection.family == d._prepare_selection.family == "torch_reference"
    )
    monkeypatch.setattr(
        ops, "resolve_backend", lambda *a, **kw: pytest.fail("re-resolved")
    )
    # A subsequent mutation of the requested backend cannot switch a live ring.
    d.backend = "hip"
    d.step(b)
    new = d._make_new_state(1, b)
    assert new.iteration.tolist() == [-1]
    assert d._state.history_count.tolist() == [1, 1, 1]


@pytest.mark.parametrize("backend", ["auto", "hip", "triton", "missing"])
def test_explicit_failure_precedes_allocation(backend):
    d = LBFGS(model=Harmonic(), backend=backend)
    b = geometry()
    before = b.positions.clone()
    with pytest.raises(BackendUnavailableError):
        d.step(b)
    assert getattr(d, "_state", None) is None
    assert torch.equal(b.positions, before)


@pytest.mark.parametrize("backend", [None, "warp"])
def test_legacy_and_variable_cell_boundary(backend):
    if importlib.util.find_spec("warp") is None:
        with pytest.raises(ModuleNotFoundError, match="warp"):
            LBFGS(Harmonic(), backend=backend).step(geometry())
    with pytest.raises(NotImplementedError, match="fixed"):
        LBFGSVariableCell(Harmonic(), backend="torch_reference")


def test_grouped_trajectory_matches_joined_atoms_and_freezes_whole_group():
    b = geometry((1, 2, 4, 3))
    joined = geometry((3, 7))
    joined.positions.copy_(b.positions)
    b.set_group_layout(torch.tensor([0, 0, 1, 1]))
    grouped, ordinary = optimizer(by_group=True), optimizer()
    for _ in range(5):
        grouped.step(b)
        ordinary.step(joined)
        torch.testing.assert_close(b.positions, joined.positions)
        for k, v in grouped._state:
            torch.testing.assert_close(v, ordinary._state[k])
    frozen = snapshot(grouped, 1)
    x = b.positions.clone()
    grouped._masked_pre_update(b, torch.tensor([True, True, False, False]))
    check_snapshot(grouped, 1, frozen)
    assert torch.equal(b.positions[3:], x[3:])
    assert not torch.equal(b.positions[:3], x[:3])


def test_frozen_atoms_and_graduated_history():
    b = geometry()
    fixed = torch.arange(b.num_nodes) == 2
    b["atom_categories"] = fixed.long()
    d = optimizer(hooks=[FreezeAtomsHook(freeze_category=1)])
    before = b.positions.clone()
    for _ in range(4):
        d.step(b)
    assert torch.equal(b.positions[fixed], before[fixed])
    assert not torch.equal(b.positions[~fixed], before[~fixed])
    saved = snapshot(d, 1)
    x = b.positions.clone()
    b.status = torch.tensor([[0], [1], [0]])
    d.step(b)
    check_snapshot(d, 1, saved)
    assert torch.equal(x[1:5], b.positions[1:5])
    assert d._state.iteration.tolist() == [4, 3, 4]


def test_ragged_restart_and_permutation_follow_source_ids():
    b = geometry()
    d = optimizer()
    for _ in range(5):
        d.step(b)
    resumed = optimizer()
    restored = b.clone()
    resumed._ensure_state_initialized(restored)
    resumed.load_state_dict(d.state_dict())
    order = torch.tensor([2, 0, 1])
    saved = [snapshot(d, i) for i in range(3)]
    restored = restored.index_select(order)
    with pytest.raises(ValueError, match="permutation"):
        resumed.redistribute_state(torch.tensor([0, 0, 1]))
    resumed.redistribute_state(order)
    for i, source in enumerate(restored.source_index.flatten().tolist()):
        check_snapshot(resumed, i, saved[source])
    for _ in range(3):
        d.step(b)
        resumed.step(restored)
        expected = b.index_select(order)
        torch.testing.assert_close(restored.positions, expected.positions)
        for i, source in enumerate(expected.source_index.flatten().tolist()):
            check_snapshot(resumed, i, snapshot(d, source))


class Samples:
    def __init__(self, counts=(2, 3, 4)):
        self.rows = geometry(counts).to_data_list()

    def __len__(self):
        return len(self.rows)

    def get_metadata(self, i):
        return self.rows[i].num_nodes, 0

    def __getitem__(self, i):
        return self.rows[i].clone(), {}


def test_native_refill_preserves_history_and_primes_replacement():
    sampler = SizeAwareSampler(Samples(), max_atoms=7, max_batch_size=2)
    d = optimizer(sampler=sampler)
    b = sampler.build_initial_batch()
    for _ in range(4):
        d.step(b)
    saved = snapshot(d, 1)
    ids = b.system_id.flatten().tolist()
    b.status = torch.tensor([[1], [0]])
    updated = d.refill_check(b, 1)
    assert updated.source_index.flatten().tolist() == [1, 2]
    assert int(updated.system_id[0]) == ids[1] and int(updated.system_id[1]) not in ids
    check_snapshot(d, 0, saved)
    assert d._state.iteration.tolist() == [3, -1]
    assert d._state.history_count.tolist() == [3, 0]
    assert not d._state.s_history[3:].any()
    assert not d._state.y_history[3:].any()
    assert d._state.level_ptr(_DOF_LEVEL).tolist() == [0, 3, 7]
    # First update of the arrival must use its own freshly evaluated forces.
    single = Batch.from_data_list([updated.to_data_list()[1].clone()])
    solo = optimizer()
    solo.step(single)
    for _ in range(2):
        d.step(updated)
        if int(d._state.iteration[1]) == 0:
            break
    check_snapshot(d, 1, snapshot(solo, 0))
    torch.testing.assert_close(updated.positions[3:], single.positions)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("device", DEVICES)
def test_batched_relaxation(dtype, device):
    """Run the public optimizer through the framework convergence hook."""
    b = geometry((1, 4, 2), dtype=dtype, device=device)
    cell = b.cell.clone()
    hook = ConvergenceHook(
        criteria=[dict(key="forces", threshold=1e-4, reduce_op="norm", reduce_dims=-1)],
        source_status=0,
        target_status=1,
    )
    d = optimizer(hooks=[hook], convergence_hook=hook, device_type=device)
    stage = FusedStage(sub_stages=[(0, d)], device_type=device)
    result = stage.run(b, n_steps=60)
    maximum = result.forces.norm(dim=-1).max().item()
    print(device, dtype, "updates", stage.step_count, "max force", maximum)
    assert result.status.flatten().tolist() == [1, 1, 1]
    assert stage.step_count < 60 and maximum <= 1e-4
    assert torch.equal(cell, result.cell)
    assert result.source_index.flatten().tolist() == [0, 1, 2]
    torch.testing.assert_close(result.forces, d.model(result)["forces"])
    assert float(result.positions.norm(dim=-1).max()) <= 1e-4


def test_fused_handoff_uses_current_force_and_starts_a_new_ring():
    """The second stage takes its first step at the first stage's final point."""
    batch = geometry()
    model = Harmonic()
    first = LBFGS(model, n_steps=3, backend="torch_reference")
    second = LBFGS(model, n_steps=2, backend="torch_reference")
    stage = FusedStage([(0, first), (1, second)], device_type="cpu")
    result = stage.run(batch, n_steps=5)
    assert first._state.iteration.tolist() == [2, 2, 2]
    assert second._state.iteration.tolist() == [1, 1, 1]
    assert result.status.flatten().tolist() == [2, 2, 2]
    independent = geometry()
    LBFGS(model, backend="torch_reference").run(independent, n_steps=3)
    fresh = LBFGS(model, backend="torch_reference")
    fresh.run(independent, n_steps=2)
    torch.testing.assert_close(independent.positions, result.positions)
    for key, value in fresh._state:
        torch.testing.assert_close(second._state[key], value)


@pytest.mark.parametrize("device", DEVICES)
def test_repeated_admission_exits_once_per_source(device):
    """Verify actual source identities at the sink across consecutive refills."""
    samples = Samples((2, 3, 4, 1, 2, 3))
    sink = HostMemory(capacity=len(samples))
    sampler = SizeAwareSampler(samples, max_atoms=7, max_batch_size=2)
    d = optimizer(n_steps=4, device_type=device)
    stage = FusedStage(
        [(0, d)],
        sampler=sampler,
        sinks=[sink],
        refill_frequency=1,
        device_type=device,
    )
    initial = sampler.build_initial_batch().to(device)
    assert stage.run(batch=initial, n_steps=30) is None
    saved = sink.read()
    assert sorted(saved.source_index.flatten().tolist()) == list(range(len(samples)))
    assert len(set(saved.system_id.flatten().tolist())) == len(samples)
    assert (saved.status == 1).all()
    for row in saved.to_data_list():
        single = Batch.from_data_list([samples.rows[int(row.source_index)].clone()])
        optimizer(device_type="cpu").run(single, n_steps=4)
        torch.testing.assert_close(
            row.positions.cpu(), single.positions, atol=1e-12, rtol=1e-11
        )


@pytest.mark.skipif(
    not (torch.version.hip and torch.cuda.is_available()),
    reason="requires Hygon Torch device",
)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_single_card_trajectory_against_cpu(dtype):
    """Compare a wrapped ring and the public model outputs on the caller stream."""
    cpu = geometry(dtype=dtype)
    reference = optimizer(device_type="cpu")
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        gpu = geometry(dtype=dtype, device=stream.device)
        candidate = optimizer(device_type="cuda")
        errors = {"positions": 0.0, "forces": 0.0, "direction": 0.0}
        atol, rtol = (2e-6, 2e-5) if dtype == torch.float32 else (1e-12, 1e-11)
        for _ in range(7):
            reference.step(cpu)
            candidate.step(gpu)
            for name in errors:
                left, right = (
                    (cpu, gpu)
                    if name != "direction"
                    else (reference._state, candidate._state)
                )
                expected, actual = left[name], right[name].cpu()
                torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)
                errors[name] = max(errors[name], float((actual - expected).abs().max()))
            for key in ("iteration", "end", "history_count", "n_loop"):
                assert torch.equal(
                    candidate._state[key].cpu(), reference._state[key]
                ), key
        torch.testing.assert_close(gpu.cell.cpu(), cpu.cell, atol=0, rtol=0)
        print(dtype, "7 steps, max absolute errors", errors)
