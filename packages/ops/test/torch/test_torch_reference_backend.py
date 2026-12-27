# SPDX-FileCopyrightText: Copyright (c) 2025 - 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

"""Correctness tests for the Warp-independent Torch reference backend."""

from __future__ import annotations

import os
import subprocess
import sys
from types import ModuleType
from pathlib import Path

import pytest
import torch


def test_import_does_not_load_warp():
    """Torch reference operators must be usable without importing Warp."""
    package_root = Path(__file__).resolve().parents[2]
    script = (
        "import sys; import nvalchemiops; "
        "assert 'warp' not in sys.modules; "
        "from nvalchemiops.torch_reference import neighbor_list; "
        "assert callable(neighbor_list); assert 'warp' not in sys.modules"
    )
    environment = dict(os.environ)
    environment["PYTHONPATH"] = str(package_root)
    subprocess.run(
        [sys.executable, "-c", script],
        env=environment,
        check=True,
        capture_output=True,
        text=True,
    )


def test_neighbor_list_batch_full_half_and_coo():
    """Full and half lists preserve batches and expose consistent COO data."""
    from nvalchemiops.torch_reference import neighbor_list  # noqa: PLC0415

    positions = torch.tensor(
        [[0.0, 0.0, 0.0], [1.1, 0.0, 0.0], [0.0, 2.0, 0.0], [10.0, 0.0, 0.0]],
        dtype=torch.float64,
    )
    batch_ptr = torch.tensor([0, 2, 4], dtype=torch.int64)

    full, full_count = neighbor_list(positions, 2.0, batch_ptr=batch_ptr)
    half, half_count = neighbor_list(
        positions, 2.0, batch_ptr=batch_ptr, half_fill=True
    )
    assert full.tolist() == [[1], [0], [4], [4]]
    assert full_count.tolist() == [1, 1, 0, 0]
    assert half.tolist() == [[1], [4], [4], [4]]
    assert half_count.tolist() == [1, 0, 0, 0]

    coo, ptr, distances, vectors = neighbor_list(
        positions,
        2.0,
        batch_ptr=batch_ptr,
        return_neighbor_list=True,
        return_distances=True,
        return_vectors=True,
    )
    assert coo.tolist() == [[0, 1], [1, 0]]
    assert ptr.tolist() == [0, 1, 2, 2, 2]
    assert torch.allclose(distances, torch.tensor([1.1, 1.1], dtype=torch.float64))
    assert torch.allclose(
        vectors,
        torch.tensor([[1.1, 0.0, 0.0], [-1.1, 0.0, 0.0]], dtype=torch.float64),
    )


def test_no_pbc_vectorized_assembly_preserves_row_order_and_error_contract():
    """Tier-1 no-PBC assembly keeps the former matrix/COO semantics exactly."""
    from nvalchemiops.torch_reference import NeighborOverflowError, neighbor_list

    positions = torch.tensor(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [10.0, 0.0, 0.0]],
        dtype=torch.float64,
    )
    matrix, counts, distances, vectors = neighbor_list(
        positions,
        1.5,
        batch_ptr=torch.tensor([0, 3, 4]),
        return_distances=True,
        return_vectors=True,
    )
    assert matrix.tolist() == [[1, 4], [0, 2], [1, 4], [4, 4]]
    assert counts.tolist() == [1, 2, 1, 0]
    assert distances.tolist() == [[1.0, 0.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]]
    assert vectors[:, 0].tolist() == [
        [1.0, 0.0, 0.0],
        [-1.0, 0.0, 0.0],
        [-1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0],
    ]
    with pytest.raises(NeighborOverflowError, match="row 1 count 2"):
        neighbor_list(positions, 1.5, batch_ptr=torch.tensor([0, 3, 4]), max_neighbors=1)
    with pytest.raises(ValueError, match="overlapping active pair"):
        neighbor_list(torch.zeros(2, 3), 1.0)


def test_neighbor_capacity_and_unsupported_features_are_explicit():
    """The reference backend never truncates neighbors or silently ignores limits."""
    from nvalchemiops.torch_reference import (  # noqa: PLC0415
        NeighborOverflowError,
        neighbor_list,
    )

    positions = torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    with pytest.raises(NeighborOverflowError):
        neighbor_list(positions, 2.0, max_neighbors=0)
    with pytest.raises(ValueError, match="cell and pbc"):
        neighbor_list(positions, 2.0, pbc=torch.ones(3, dtype=torch.bool))
    with pytest.raises(NotImplementedError, match="half_fill=False"):
        neighbor_list(
            positions,
            2.0,
            cell=torch.eye(3),
            pbc=torch.ones(3, dtype=torch.bool),
            half_fill=True,
        )


def test_periodic_full_list_returns_integer_image_shifts():
    """Periodic full lists include the nearest image and its signed shift."""
    from nvalchemiops.torch_reference import neighbor_list  # noqa: PLC0415

    positions = torch.tensor(
        [[0.1, 0.0, 0.0], [1.9, 0.0, 0.0]], dtype=torch.float64
    )
    matrix, counts, shifts = neighbor_list(
        positions,
        0.5,
        cell=torch.diag(torch.tensor([2.0, 10.0, 10.0], dtype=torch.float64)),
        pbc=torch.tensor([True, False, False]),
    )
    assert matrix.tolist() == [[1], [0]]
    assert counts.tolist() == [1, 1]
    assert shifts.tolist() == [[[-1, 0, 0]], [[1, 0, 0]]]

    edges, ptr, coo_shifts = neighbor_list(
        positions,
        0.5,
        cell=torch.diag(torch.tensor([2.0, 10.0, 10.0], dtype=torch.float64)),
        pbc=torch.tensor([True, False, False]),
        return_neighbor_list=True,
    )
    assert edges.tolist() == [[0, 1], [1, 0]]
    assert ptr.tolist() == [0, 1, 2]
    assert coo_shifts.tolist() == [[-1, 0, 0], [1, 0, 0]]


def test_periodic_triclinic_cell_preserves_shift_contract():
    """The reference shift calculation also handles a non-orthogonal cell."""
    from nvalchemiops.torch_reference import neighbor_list  # noqa: PLC0415

    positions = torch.tensor(
        [[0.1, 0.1, 0.0], [0.55, 1.9, 0.0]], dtype=torch.float64
    )
    cell = torch.tensor(
        [[2.0, 0.0, 0.0], [0.5, 2.0, 0.0], [0.0, 0.0, 10.0]],
        dtype=torch.float64,
    )
    matrix, counts, shifts = neighbor_list(
        positions,
        0.5,
        cell=cell,
        pbc=torch.ones(3, dtype=torch.bool),
    )
    assert matrix.tolist() == [[1], [0]]
    assert counts.tolist() == [1, 1]
    assert shifts.tolist() == [[[0, -1, 0]], [[0, 1, 0]]]


def test_periodic_neighbor_contract_covers_images_batches_and_boundaries():
    """Periodic topology keeps all valid images and rejects invalid rows."""
    from nvalchemiops.torch_reference import (  # noqa: PLC0415
        NeighborOverflowError,
        neighbor_list,
    )

    single_atom = torch.zeros((1, 3), dtype=torch.float64)
    matrix, counts, shifts = neighbor_list(
        single_atom,
        1.1,
        cell=torch.eye(3, dtype=torch.float64),
        pbc=torch.tensor([True, False, False]),
    )
    assert matrix.tolist() == [[0, 0]]
    assert counts.tolist() == [2]
    assert {tuple(shift) for shift in shifts[0].tolist()} == {(-1, 0, 0), (1, 0, 0)}

    positions = torch.tensor(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
        dtype=torch.float64,
    )
    matrix, counts, shifts = neighbor_list(
        positions,
        1.0,
        cell=torch.stack((torch.eye(3), torch.eye(3))).to(torch.float64) * 10.0,
        pbc=torch.tensor([[True, False, False], [False, False, False]]),
        batch_ptr=torch.tensor([0, 2, 3]),
    )
    assert counts.tolist() == [0, 0, 0]
    assert matrix.shape == (3, 0)
    assert shifts.shape == (3, 0, 3)

    with pytest.raises(NeighborOverflowError):
        neighbor_list(
            single_atom,
            1.1,
            cell=torch.eye(3, dtype=single_atom.dtype),
            pbc=torch.tensor([True, False, False]),
            max_neighbors=1,
        )
    with pytest.raises(ValueError, match="overlapping active pair"):
        neighbor_list(
            torch.zeros((2, 3)),
            1.0,
            cell=torch.eye(3),
            pbc=torch.tensor([True, False, False]),
        )


def test_single_atom_zero_capacity_is_valid():
    """An isolated one-atom system has a valid zero-width neighbor matrix."""
    from nvalchemiops.torch_reference import neighbor_list  # noqa: PLC0415

    matrix, counts = neighbor_list(torch.zeros((1, 3)), 2.0)
    assert matrix.shape == (1, 0)
    assert counts.tolist() == [0]


def test_neighbor_dispatcher_accepts_a_pre_resolved_selection(monkeypatch):
    """A framework-resolved selection is not resolved a second time."""
    import nvalchemiops.dispatch as torch_backend_module  # noqa: PLC0415

    from nvalchemiops.backend import resolve_backend  # noqa: PLC0415

    positions = torch.tensor(
        [[0.0, 0.0, 0.0], [1.1, 0.0, 0.0]],
        dtype=torch.float64,
    )
    selection = resolve_backend(
        "torch_reference",
        operation="neighbor_list",
        device=positions.device,
        dtype=positions.dtype,
        features={"no_pbc", "full", "matrix"},
    )

    def fail_if_resolved_again(*args, **kwargs):
        raise AssertionError("pre-resolved selection must bypass registry resolution")

    monkeypatch.setattr(torch_backend_module, "resolve_backend", fail_if_resolved_again)
    (matrix, counts), returned = torch_backend_module.dispatch_neighbor_list(
        positions,
        2.0,
        selection=selection,
        return_backend=True,
    )
    assert returned is selection
    assert matrix.tolist() == [[1], [0]]
    assert counts.tolist() == [1, 1]


def test_dispatcher_executes_a_second_registered_implementation_without_new_branch(
    monkeypatch,
):
    """A new implementation is executable through the unchanged dispatcher."""
    import nvalchemiops.backend as backend_module  # noqa: PLC0415
    from nvalchemiops.backend import (  # noqa: PLC0415
        BackendSelection,
        Implementation,
        ImplementationRegistry,
    )
    from nvalchemiops.dispatch import dispatch_neighbor_list  # noqa: PLC0415

    module_name = "nvalchemiops_test_second_neighbor_executor"
    calls = []
    module = ModuleType(module_name)

    def neighbor_list(positions, cutoff, **kwargs):
        calls.append((positions, cutoff, kwargs))
        return torch.tensor([[1], [0]], dtype=torch.int32), torch.tensor(
            [1, 1], dtype=torch.int32
        )

    module.neighbor_list = neighbor_list
    monkeypatch.setitem(sys.modules, module_name, module)
    implementation = Implementation(
        implementation_id="test.neighbor.second-v1",
        operation="neighbor_list",
        family="test",
        strategy="dense",
        executor=module_name,
        entrypoints=("neighbor_list",),
        executor_owner="ops",
        features=frozenset({"no_pbc", "full", "matrix"}),
        default_strategy=True,
    )
    registry = ImplementationRegistry([implementation])
    monkeypatch.setattr(backend_module, "DEFAULT_IMPLEMENTATION_REGISTRY", registry)
    selection = BackendSelection(
        requested=implementation.implementation_id,
        implementation_id=implementation.implementation_id,
        family=implementation.family,
        strategy=implementation.strategy,
        operation=implementation.operation,
        device="cpu",
        dtype="float32",
        gradient_order=0,
        features=("full", "matrix", "no_pbc"),
        reason="second implementation contract test",
    )

    matrix, counts = dispatch_neighbor_list(
        torch.zeros((2, 3)),
        2.0,
        selection=selection,
    )

    assert len(calls) == 1
    assert matrix.tolist() == [[1], [0]]
    assert counts.tolist() == [1, 1]
