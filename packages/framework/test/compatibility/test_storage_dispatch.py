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
from nvalchemiops.backend import BackendUnavailableError, resolve_backend
from nvalchemi.data import AtomicData, Batch, storage_backend
from nvalchemi.data.storage_backend import current_storage_backend


def test_scoped_selection():
    previous = current_storage_backend()
    with storage_backend("torch_reference") as selected:
        assert current_storage_backend() is selected
        assert selected.family == "torch_reference"
        with storage_backend(None):
            assert current_storage_backend().family == "warp"
        assert current_storage_backend() is selected
        with pytest.raises(BackendUnavailableError):
            with storage_backend("unknown"):
                pass
    assert current_storage_backend() is previous


@pytest.mark.parametrize("request_name", ["hip", "triton", "auto", "missing"])
def test_unavailable(request_name):
    with pytest.raises(BackendUnavailableError):
        resolve_backend(request_name, operation="storage")


@pytest.mark.parametrize(
    "options",
    [
        {"gradient_order": 1},
        {"dtype": torch.float16},
        {"device": "meta"},
        {"features": ["unregistered"]},
        {"operation": "unregistered_operation"},
    ],
)
def test_capability_filter(options):
    with pytest.raises(BackendUnavailableError):
        resolve_backend("torch_reference", **{"operation": "storage", **options})


def test_grouped_storage():
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    with storage_backend("torch_reference"):
        src = Batch.from_data_list(
            [
                AtomicData(
                    positions=torch.full((n, 3), float(i), dtype=torch.float64),
                    atomic_numbers=torch.full((n,), i + 1, dtype=torch.long),
                )
                for i, n in enumerate([1, 2, 1, 3, 2])
            ],
            device=device,
        )
        src.set_group_layout(torch.tensor([0, 0, 1, 1, 1], device=device))
        buf = Batch.empty(
            num_systems=5, num_nodes=8, num_edges=0, template=src, device=device
        )
        buf.put(src, torch.ones(5, dtype=torch.bool, device=device))
        assert src._copied_mask.tolist() == [True, True, False, False, False]
        assert buf.positions.device == device
        assert buf.positions.dtype == torch.float64
        assert buf.positions[:3, 0].tolist() == [0, 1, 1]
        assert buf.atomic_numbers[:3].tolist() == [1, 2, 2]
        src.defrag()
        assert src.positions[:6, 0].tolist() == [2, 3, 3, 3, 4, 4]
        assert src.group_idx[:3].tolist() == [0, 0, 0]


def test_defrag_rebases_edges():
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    with storage_backend("torch_reference"):
        src = Batch.from_data_list(
            [
                AtomicData(
                    positions=torch.ones(n, 3),
                    atomic_numbers=torch.ones(n, dtype=torch.long),
                    neighbor_list=torch.tensor([[0, n - 1]], dtype=torch.int64),
                )
                for n in (2, 3, 4)
            ],
            device=device,
        )
        src.defrag(torch.tensor([False, True, False], device=device))
        assert src.neighbor_list[:2].tolist() == [[0, 1], [2, 5]]


def test_executor_contract():
    from nvalchemiops.executor import load_entrypoint
    from nvalchemiops.backend import ImplementationRegistry, backend_capabilities

    impl = next(item for item in backend_capabilities() if item.operation == "storage")
    registry = ImplementationRegistry([impl])
    with pytest.raises(ValueError, match="duplicate"):
        registry.register(impl)
    selection = resolve_backend(impl.implementation_id, operation="storage")
    for name in impl.entrypoints:
        assert callable(load_entrypoint(selection, name))
    with pytest.raises(BackendUnavailableError):
        load_entrypoint(selection, "unknown")


def test_auto_requires_unique_admission():
    from dataclasses import replace
    from nvalchemiops.backend import (
        BackendAutoSelectionWarning,
        ImplementationRegistry,
        backend_capabilities,
    )

    impl = next(item for item in backend_capabilities() if item.operation == "storage")
    first = replace(impl, operation="fixture", auto_enabled=True)
    registry = ImplementationRegistry([first])
    with pytest.warns(BackendAutoSelectionWarning):
        assert (
            registry.resolve("auto", operation="fixture").implementation_id
            == first.implementation_id
        )
    registry.register(replace(first, implementation_id="fixture.second"))
    with pytest.raises(BackendUnavailableError):
        registry.resolve("auto", operation="fixture")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires one accelerator")
def test_storage_device_parity():
    def transfer(device):
        with storage_backend("torch_reference"):
            src = Batch.from_data_list(
                [
                    AtomicData(
                        positions=torch.arange(n * 3, dtype=torch.float64).view(n, 3)
                        + 10 * i,
                        atomic_numbers=torch.full((n,), i + 1, dtype=torch.long),
                        neighbor_list=torch.tensor([[0, n - 1]], dtype=torch.int32),
                    )
                    for i, n in enumerate((2, 3, 4, 1))
                ],
                device=device,
            )
            src.set_group_layout(torch.tensor([0, 0, 1, 1], device=device))
            dst = Batch.empty(
                num_systems=4, num_nodes=5, num_edges=4, template=src, device=device
            )
            dst.put(src, torch.ones(4, dtype=torch.bool, device=device))
            mask = src._copied_mask.clone()
            src.defrag()
            result = [mask]
            for batch in (src, dst):
                result.extend(
                    [
                        batch.positions[:5],
                        batch.atomic_numbers[:5],
                        batch.neighbor_list[:2],
                        batch.batch_ptr[:3],
                        batch.level_ptr("edges")[:3],
                        batch.group_idx[:2],
                    ]
                )
            assert all(t.device == torch.device(device) for t in result)
            return result

    for cpu, accelerator in zip(transfer("cpu"), transfer("cuda:0"), strict=True):
        torch.testing.assert_close(cpu, accelerator.cpu(), rtol=0, atol=0)
