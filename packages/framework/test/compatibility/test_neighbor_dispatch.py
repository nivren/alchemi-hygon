# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

import pytest
import torch

from nvalchemi.data import AtomicData, Batch
from nvalchemi.hooks import NeighborListHook, HookContext
from nvalchemi.models.base import NeighborConfig, NeighborListFormat
from nvalchemi.neighbors import compute_neighbors
from nvalchemiops.dispatch import dispatch_neighbor_list

DEVICES = ["cpu"] + (["cuda:0"] if torch.cuda.is_available() else [])


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("method", ["dense", "cell_list"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_periodic_geometry(device, method, dtype):
    x = torch.tensor(
        [[0.125, 0, 0], [1.875, 0, 0]], device=device, dtype=dtype, requires_grad=True
    )
    cell = (2 * torch.eye(3, device=device, dtype=dtype)).requires_grad_()
    pbc = torch.tensor([True, False, False], device=device)
    pairs, ptr, shifts, distances, vectors = dispatch_neighbor_list(
        x,
        0.5,
        cell=cell,
        pbc=pbc,
        method=method,
        return_neighbor_list=True,
        return_distances=True,
        return_vectors=True,
    )
    assert ptr.dtype == torch.int32
    assert ptr.tolist() == [0, 1, 2]
    assert pairs.tolist() == [[0, 1], [1, 0]]
    assert shifts.tolist() == [[-1, 0, 0], [1, 0, 0]]
    expected = x[1] - x[0] - cell[0]
    torch.testing.assert_close(vectors, torch.stack([expected, -expected]))
    torch.testing.assert_close(distances, expected.norm().expand(2))
    if method == "cell_list":

        def derivatives(value):
            first = torch.autograd.grad(value, (x, cell), create_graph=True)
            second = torch.autograd.grad(
                sum(g.square().sum() for g in first), (x, cell)
            )
            return first, second

        torch.testing.assert_close(
            derivatives(distances.square().sum() + vectors[0, 0]),
            derivatives(2 * expected.square().sum() + expected[0]),
        )


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("method", ["dense", "cell_list"])
def test_batch_and_admission(device, method):
    from nvalchemi.dynamics import DynamicsStage

    batch = Batch.from_data_list(
        [
            AtomicData(
                positions=torch.tensor([[0.125, 0.0, 0.0], [1.875, 0.0, 0.0]]),
                atomic_numbers=torch.ones(2, dtype=torch.long),
                cell=2 * torch.eye(3).unsqueeze(0),
                pbc=torch.tensor([[True, False, False]]),
            )
            for _ in range(2)
        ],
        device=device,
    )
    config = NeighborConfig(cutoff=0.5, format=NeighborListFormat.COO)
    compute_neighbors(batch, config=config, backend="torch_reference", method=method)
    assert batch.neighbor_list.tolist() == [[0, 1], [1, 0], [2, 3], [3, 2]]
    assert batch.level_ptr("edges").tolist() == [0, 2, 4]
    hook = NeighborListHook(config, skin=0.2, backend="torch_reference", method=method)
    ctx = HookContext(batch=batch)
    hook(ctx, None)
    batch.positions[1, 0] = 1.0
    hook(ctx, DynamicsStage.ON_ADMISSION)
    hook(ctx, None)
    assert batch.neighbor_list.tolist() == [[2, 3], [3, 2]]
    assert batch.level_ptr("edges").tolist() == [0, 0, 2]


def test_explicit_admission_and_model_factory():
    from types import SimpleNamespace
    from nvalchemi.models.base import BaseModelMixin
    from nvalchemiops.backend import BackendUnavailableError

    model = SimpleNamespace(
        model_config=SimpleNamespace(neighbor_config=NeighborConfig(cutoff=1.0))
    )
    (hook,) = BaseModelMixin.make_neighbor_hooks(
        model, neighbor_list_method="cell_list", backend="torch_reference"
    )
    assert (hook.backend, hook.method) == ("torch_reference", "cell_list")
    with pytest.raises(BackendUnavailableError):
        dispatch_neighbor_list(torch.zeros(1, 3), 1.0, backend="auto")


@pytest.mark.parametrize("method", ["dense", "cell_list"])
def test_empty_and_invalid_cutoff(method):
    x = torch.empty(0, 3)
    matrix, counts = dispatch_neighbor_list(x, 1.0, method=method)
    assert matrix.shape == (0, 0) and counts.shape == (0,)
    with pytest.raises(ValueError):
        dispatch_neighbor_list(x, float("nan"), method=method)


@pytest.mark.parametrize("device", DEVICES)
def test_half_periodic_image_and_capacity(device):
    from nvalchemiops.torch_reference import NeighborOverflowError

    x = torch.zeros((1, 3), device=device, dtype=torch.float64)
    options = dict(
        cell=torch.eye(3, device=device, dtype=x.dtype),
        pbc=torch.tensor([True, False, False], device=device),
        method="cell_list",
    )
    matrix, counts, shifts = dispatch_neighbor_list(x, 1.1, half_fill=True, **options)
    assert matrix.tolist() == [[0]] and counts.tolist() == [1]
    assert shifts.abs().tolist() == [[[1, 0, 0]]]
    with pytest.raises(NeighborOverflowError):
        dispatch_neighbor_list(x, 1.1, max_neighbors=1, **options)


def test_dense_periodic_empty_segment():
    matrix, counts, shifts = dispatch_neighbor_list(
        torch.empty(0, 3), 1.0, cell=torch.eye(3), pbc=torch.ones(3, dtype=torch.bool)
    )
    assert matrix.shape == (0, 0) and counts.numel() == 0 and shifts.shape == (0, 0, 3)


@pytest.mark.parametrize("device", DEVICES)
def test_disable_periodicity_clears_cached_matrix_shifts(device):
    batch = Batch.from_data_list(
        [
            AtomicData(
                positions=torch.tensor([[0.125, 0.0, 0.0], [1.875, 0.0, 0.0]]),
                atomic_numbers=torch.ones(2, dtype=torch.long),
                cell=2 * torch.eye(3).unsqueeze(0),
                pbc=torch.tensor([[True, False, False]]),
            )
        ],
        device=device,
    )
    hook = NeighborListHook(
        NeighborConfig(cutoff=0.5, format=NeighborListFormat.MATRIX),
        skin=0.2,
        backend="torch_reference",
    )
    ctx = HookContext(batch=batch)
    hook(ctx, None)
    assert batch.neighbor_matrix_shifts[0, 0].tolist() == [-1, 0, 0]
    batch.pbc.zero_()
    hook(ctx, None)
    assert batch.num_neighbors.tolist() == [0, 0]
    assert "neighbor_matrix_shifts" not in batch._atoms_group


def test_host_memory_rebuilds_periodic_neighbors_in_saved_order():
    from nvalchemi.dynamics.sinks import HostMemory

    batch = Batch.from_data_list(
        [
            AtomicData(
                positions=torch.tensor([[0.125, 0, 0], [1.875, 0, 0]]),
                atomic_numbers=torch.tensor([1, 8]),
                cell=(2 * torch.eye(3)).unsqueeze(0),
                pbc=torch.tensor([[True, False, False]]),
            )
            for _ in range(2)
        ],
        device="cpu",
    )

    batch.add_key("system_id", [torch.tensor([7]), torch.tensor([3])], level="system")

    def build(data):
        compute_neighbors(
            data, cutoff=0.5, format=NeighborListFormat.COO, backend="torch_reference"
        )
        return data.neighbor_list.clone(), data.neighbor_list_shifts.clone()

    edges, shifts = build(batch)
    assert len(edges) == 4 and shifts.any()
    sink = HostMemory(capacity=2)
    sink.write(batch)
    restored = sink.read()
    assert "neighbor_list" not in restored
    assert torch.equal(batch.neighbor_list, edges)
    assert restored.system_id.flatten().tolist() == [7, 3]
    actual_edges, actual_shifts = build(restored)
    torch.testing.assert_close(actual_edges, edges)
    torch.testing.assert_close(actual_shifts, shifts)
