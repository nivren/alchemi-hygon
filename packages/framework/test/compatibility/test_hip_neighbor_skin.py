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
"""Verlet cache integration with the HIP snapshot executor and a dense oracle."""

from collections import Counter

import pytest
import torch
from nvalchemiops.torch_reference import neighbor_list as dense_neighbors

from nvalchemi.data import AtomicData, Batch
from nvalchemi.hooks import NeighborListHook
from nvalchemi.hooks import neighbor_list as hook_module
from nvalchemi.hooks._context import HookContext
from nvalchemi.models.base import NeighborConfig, NeighborListFormat
from nvalchemi.neighbors import _neighbor_matrix_to_coo, compute_neighbors


@pytest.fixture(params=["cpu", "cuda"])
def tracked_dispatch(request, monkeypatch):
    device = request.param
    calls = []
    dispatch = hook_module.dispatch_neighbor_list
    resolve = hook_module.resolve_neighbor_list_backend
    if device == "cuda":
        if not torch.version.hip or not torch.cuda.is_available():
            pytest.skip("requires a visible HIP device")
    else:
        # Exercise the public Hook's HIP lifecycle with a CPU snapshot oracle.
        def resolve_for_test(backend, **kwargs):
            return resolve(backend, **{**kwargs, "device": "cuda"})

        monkeypatch.setattr(
            hook_module, "resolve_neighbor_list_backend", resolve_for_test
        )

    def dispatch_for_test(**kwargs):
        assert kwargs["selection"].implementation_id == "hip.neighbor.cell_list-v1"
        calls.append((kwargs["batch_ptr"].numel() - 1, kwargs["cutoff"]))
        if device == "cpu":
            kwargs.pop("selection")
            return dense_neighbors(**kwargs)
        return dispatch(**kwargs)

    monkeypatch.setattr(hook_module, "dispatch_neighbor_list", dispatch_for_test)
    return device, calls


def _batch(device, dtype, coordinates):
    data = []
    for xs in coordinates:
        positions = torch.zeros((len(xs), 3), dtype=dtype, device=device)
        positions[:, 0] = positions.new_tensor(xs)
        data.append(
            AtomicData(
                positions=positions,
                atomic_numbers=torch.ones(len(xs), dtype=torch.long, device=device),
                cell=8 * torch.eye(3, dtype=dtype, device=device)[None],
                pbc=torch.ones((1, 3), dtype=torch.bool, device=device),
            )
        )
    return Batch.from_data_list(data, device=device)


def _edges(batch, fmt):
    if fmt == NeighborListFormat.COO:
        edges, shifts = batch.neighbor_list, batch.neighbor_list_shifts
    else:
        matrix = batch.neighbor_matrix
        padding = (
            torch.arange(matrix.shape[1], device=batch.device)
            >= batch.num_neighbors[:, None]
        )
        assert bool((matrix[padding] == batch.num_nodes).all())
        assert bool((batch.neighbor_matrix_shifts[padding] == 0).all())
        indices, shifts = _neighbor_matrix_to_coo(
            matrix, batch.num_neighbors, batch.neighbor_matrix_shifts
        )
        edges = indices.T
    return Counter(map(tuple, torch.cat((edges, shifts), dim=1).tolist()))


@pytest.mark.parametrize(
    "dtype,fmt",
    [
        (torch.float32, NeighborListFormat.MATRIX),
        (torch.float64, NeighborListFormat.COO),
    ],
)
def test_hip_skin_selectively_rebuilds_periodic_batch(tracked_dispatch, dtype, fmt):
    device, calls = tracked_dispatch
    coordinates = ([0.125, 2.25], [0.125, 2.25, 7.75], [0.125, 2.25])
    batch = _batch(device, dtype, coordinates)
    oracle = _batch(device, dtype, coordinates)
    hook = NeighborListHook(
        NeighborConfig(cutoff=2.0, format=fmt), backend="hip", skin=0.5
    )

    def update(expected_calls):
        calls.clear()
        with torch.compiler.set_stance("force_eager"):
            hook(HookContext(batch=batch), None)
        assert set(calls) == expected_calls

    def compare_oracle():
        compute_neighbors(oracle, cutoff=2.5, format=fmt, backend="torch_reference")
        assert _edges(batch, fmt) == _edges(oracle, fmt)
        assert batch._neighbor_list_cutoff == 2.0

    update({(3, 2.5)})
    compare_oracle()
    initial_capacity = hook._max_neighbors
    assert _edges(batch, fmt)[(0, 1, 0, 0, 0)] == 1  # Candidate outside r_max.

    batch.positions[0, 0] += 0.25  # Exactly skin / 2, still use the cache.
    update(set())
    compare_oracle()

    batch.positions[0, 0] += 0.125
    batch.cell[2, 0, 0] = 0.21875  # More images than the initial capacity.
    oracle.positions[0].copy_(batch.positions[0])
    oracle.cell[2].copy_(batch.cell[2])
    update({(2, 2.5)})  # The stale graphs are non-contiguous in the full Batch.
    compare_oracle()
    assert hook._max_neighbors > initial_capacity

    batch.pbc[1, 0] = False
    oracle.pbc[1].copy_(batch.pbc[1])
    update({(1, 2.5)})
    compare_oracle()
    assert (2, 4, -1, 0, 0) not in _edges(batch, fmt)


def test_hip_skin_refreshes_empty_cache_and_replaced_system(tracked_dispatch):
    device, calls = tracked_dispatch
    batch = _batch(device, torch.float64, ([0, 3.5], [0, 3.5]))
    batch.system_id = torch.tensor([[10], [11]], device=device)
    hook = NeighborListHook(
        NeighborConfig(cutoff=2, format=NeighborListFormat.MATRIX),
        backend="hip",
        skin=0.5,
    )

    with torch.compiler.set_stance("force_eager"):
        hook(HookContext(batch=batch), None)
        assert not _edges(batch, NeighborListFormat.MATRIX)

        calls.clear()
        batch.system_id[1] = 12
        hook(HookContext(batch=batch), None)
        assert set(calls) == {(1, 2.5)}
        assert not _edges(batch, NeighborListFormat.MATRIX)

        calls.clear()
        batch.positions[3, 0] = 1.0
        hook(HookContext(batch=batch), None)
        assert set(calls) == {(1, 2.5)}
        assert _edges(batch, NeighborListFormat.MATRIX) == {
            (2, 3, 0, 0, 0): 1,
            (3, 2, 0, 0, 0): 1,
        }

        calls.clear()
        replacement = _batch(device, torch.float64, ([0], [0, 1, 3.5]))
        replacement.system_id = batch.system_id.clone()
        hook(HookContext(batch=replacement), None)
        assert set(calls) == {(2, 2.5)}
        assert _edges(replacement, NeighborListFormat.MATRIX) == {
            (1, 2, 0, 0, 0): 1,
            (2, 1, 0, 0, 0): 1,
        }


def test_skin_invalidates_on_selection_change(tracked_dispatch, monkeypatch):
    from dataclasses import replace

    device, calls = tracked_dispatch
    batch = _batch(device, torch.float64, [[0.125, 2.25]])
    hook = NeighborListHook(
        NeighborConfig(cutoff=2.0, format=NeighborListFormat.MATRIX),
        backend="hip",
        skin=0.5,
    )
    ctx = HookContext(batch=batch)
    resolve = hook_module.resolve_neighbor_list_backend

    def changed_selection(*args, **kwargs):
        return replace(resolve(*args, **kwargs), reason="changed resolution")

    with torch.compiler.set_stance("force_eager"):
        hook(ctx, None)
        hook(ctx, None)
        assert calls == [(1, 2.5)]
        monkeypatch.setattr(hook_module, "resolve_neighbor_list_backend", changed_selection)
        hook(ctx, None)
        hook(ctx, None)
        assert calls == [(1, 2.5)] * 2


def test_admission_invalidates_same_shape_snapshot(tracked_dispatch):
    from nvalchemi.dynamics import DynamicsStage

    device, calls = tracked_dispatch
    batch = _batch(device, torch.float64, [[0.125, 2.25]])
    hook = NeighborListHook(
        NeighborConfig(cutoff=2.0, format=NeighborListFormat.MATRIX),
        backend="hip",
        skin=0.5,
    )
    ctx = HookContext(batch=batch)
    hook(ctx, None)
    hook(ctx, None)
    assert calls == [(1, 2.5)]
    hook(ctx, DynamicsStage.ON_ADMISSION)
    assert len(calls) == 1
    hook(ctx, None)
    assert calls == [(1, 2.5)] * 2
