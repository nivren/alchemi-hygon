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


@pytest.mark.parametrize("request_name", ["triton", "auto", "missing"])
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


@pytest.mark.parametrize("family", ["torch_reference", "hip"])
def test_grouped_storage(family):
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if family == "hip" and (
        device.type != "cuda" or not getattr(torch.version, "__hcu_version__", None)
    ):
        pytest.skip("requires Hygon HIP device")
    with storage_backend(family):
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


@pytest.mark.parametrize("family", ["torch_reference", "hip"])
def test_defrag_rebases_edges(family):
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if family == "hip" and (
        device.type != "cuda" or not getattr(torch.version, "__hcu_version__", None)
    ):
        pytest.skip("requires Hygon HIP device")
    with storage_backend(family):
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
    from nvalchemiops.backend import ImplementationRegistry, backend_capabilities
    from nvalchemiops.executor import load_entrypoint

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
@pytest.mark.parametrize("backend", ["torch_reference", "hip"])
def test_storage_device_parity(backend):
    if backend == "hip" and not getattr(torch.version, "__hcu_version__", None):
        pytest.skip("requires Hygon Torch")

    def transfer(device):
        with storage_backend(
            backend if device.startswith("cuda") else "torch_reference"
        ):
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


@pytest.mark.parametrize("index_dtype", [torch.int32, torch.int64])
def test_expand_segments_contract(index_dtype):
    from nvalchemi.data.storage_backend import storage_kernel

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    with storage_backend("torch_reference"):
        expand = storage_kernel("expand_segments")
        ptr = torch.tensor([0, 2, 2, 5], device=device, dtype=torch.int32)
        ids = torch.tensor([2, 1, 0, 2], device=device, dtype=index_dtype)
        rows = expand(ids, ptr)
        assert rows.device == device and rows.dtype == torch.int64
        assert rows.tolist() == [2, 3, 4, 0, 1, 2, 3, 4]
        for empty in (ids[:0], ids[1:2]):
            result = expand(empty, ptr)
            assert result.shape == (0,) and result.device == device
        large = torch.tensor([0, 2**30], device=device, dtype=torch.int32)
        with pytest.raises(OverflowError):
            expand(ids[2:3].repeat(2), large)


def test_segment_selection_uses_registered_kernel(monkeypatch):
    from nvalchemiops import executor

    from nvalchemi.data.level_storage import SegmentedLevelStorage

    calls = []
    load = executor.load_entrypoint

    def track(selection, name):
        calls.append((selection.implementation_id, name))
        return load(selection, name)

    monkeypatch.setattr(executor, "load_entrypoint", track)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    level = SegmentedLevelStorage(
        data={"x": torch.arange(5, device=device)},
        segment_lengths=[2, 0, 3],
        device=device,
    )
    with storage_backend("torch_reference") as selection:
        assert level._expand_idx([2, 1, 0]).tolist() == [2, 3, 4, 0, 1]
        assert calls == [(selection.implementation_id, "expand_segments")]
        with storage_backend(None):
            if device.type == "cpu":
                assert level._expand_idx([0, 2]).tolist() == list(range(5))
        assert current_storage_backend() is selection


@pytest.mark.parametrize(
    "dtype", [torch.bool, torch.int32, torch.int64, torch.float32, torch.float64]
)
def test_registered_storage_field_types(dtype):
    from nvalchemi.data.storage_backend import storage_kernel

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    selection = resolve_backend(
        "torch_reference", operation="storage", dtype=dtype, device=device
    )
    with storage_backend(selection.implementation_id):
        values = torch.tensor([1, 0, 1], dtype=dtype, device=device)
        mask = torch.tensor([False, True, False], device=device)
        storage_kernel("defrag_per_system")(values, mask)
        torch.testing.assert_close(values, values.new_tensor([1, 1, 0]))
        assert mask.tolist() == [False, False, True]


def test_storage_build_profile():
    from nvalchemi.data.storage_backend import _default_storage_backend

    assert _default_storage_backend(None).family == "warp"
    assert _default_storage_backend("2.13+dtk").family == "torch_reference"
    expected = (
        "torch_reference" if getattr(torch.version, "__hcu_version__", None) else "warp"
    )
    initial = current_storage_backend()
    assert initial.family == expected
    with pytest.raises(RuntimeError, match="deliberate"):
        with storage_backend("warp"):
            assert current_storage_backend().family == "warp"
            with storage_backend("torch_reference"):
                raise RuntimeError("deliberate")
    assert current_storage_backend() is initial


@pytest.mark.parametrize("request_name", [None, "torch_reference", "hip"])
def test_storage_refill_and_capacity(request_name):
    from contextlib import nullcontext

    if request_name is None and not getattr(torch.version, "__hcu_version__", None):
        pytest.skip("Hygon project default requires HCU Torch")
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if request_name == "hip" and not (
        getattr(torch.version, "__hcu_version__", None) and torch.cuda.is_available()
    ):
        pytest.skip("requires HCU")
    scope = nullcontext() if request_name is None else storage_backend(request_name)
    with scope:
        assert current_storage_backend().family == (request_name or "torch_reference")
        src = Batch.from_data_list(
            [
                AtomicData(
                    positions=torch.full((n, 3), float(i)),
                    atomic_numbers=torch.full((n,), i + 1, dtype=torch.long),
                    neighbor_list=torch.tensor([[0, n - 1]], dtype=torch.int64),
                )
                for i, n in enumerate((2, 3, 1))
            ],
            device=device,
        )
        dst = Batch.empty(
            num_systems=3, num_nodes=5, num_edges=3, template=src, device=device
        )
        for initial, accepted in [
            ([False] * 3, [False] * 3),
            ([True] * 3, [True, True, False]),
        ]:
            mask = torch.tensor(initial, device=device)
            dst.put(src, mask, copied_mask=mask)
            assert mask.tolist() == accepted
        dst.defrag(torch.tensor([True, False], device=device))
        dst.put(src, torch.tensor([False, False, True], device=device))
        assert dst.positions.device == device
        assert dst.batch_ptr[:3].tolist() == [0, 3, 4]
        assert dst.positions[:4, 0].tolist() == [1, 1, 1, 2]
        assert dst.neighbor_list[:2].tolist() == [[0, 2], [3, 3]]
        assert dst.index_select(
            torch.tensor([1, 0], device=device)
        ).batch_ptr.tolist() == [0, 1, 4]


def test_hip_storage_explicit_only():
    with pytest.raises(BackendUnavailableError):
        resolve_backend("hip", operation="storage", device="cpu")
    with pytest.raises(BackendUnavailableError):
        resolve_backend("hip", operation="storage", dtype=torch.float16)
    with storage_backend("hip") as selected:
        from nvalchemi.data.storage_backend import storage_kernel

        assert selected.implementation_id == "hip.storage-v1"
        with pytest.raises(BackendUnavailableError):
            storage_kernel("expand_segments")(torch.tensor([0]), torch.tensor([0, 2]))


@pytest.mark.skipif(
    not getattr(torch.version, "__hcu_version__", None)
    or not torch.cuda.is_available(),
    reason="HCU device",
)
@pytest.mark.parametrize(
    "dtype", [torch.int32, torch.int64, torch.float32, torch.float64, torch.bool]
)
def test_hip_storage_parity(dtype):
    from nvalchemi.data.storage_backend import storage_kernel

    def exercise(family, device, holes):
        def field(rows):
            return (
                (torch.arange(rows * 6, device=device) % 17)
                .reshape(rows, 6)
                .to(dtype)[:, ::2]
            )

        with storage_backend(family):
            mask = torch.tensor(holes, device=device, dtype=torch.bool)
            n = len(mask)
            ptr = torch.tensor([0, 0, 3, 4, 4, 7], device=device, dtype=torch.int32)
            result = []
            for width in (torch.int32, torch.int64):
                ids = torch.tensor([4, 1, 3, 1, 0], device=device, dtype=width)
                result.append(storage_kernel("expand_segments")(ids, ptr))
                result.append(storage_kernel("expand_segments")(ids[:0], ptr))
            src = field(9)
            dest = torch.zeros((12, 3), device=device, dtype=dtype)
            out_ptr = torch.full((8,), -1, device=device, dtype=torch.int32)
            out_ptr[:2] = torch.tensor([0, 2], device=device)
            written = mask.clone()
            count = storage_kernel("put_masked_segmented")(
                src, ptr, written, dest, out_ptr, 1, written
            )
            result.extend([dest, out_ptr, written, count])
            atom_ptr = torch.tensor(
                [0, 1, 4, 5, 8, 10], device=device, dtype=torch.int32
            )
            edges = torch.arange(24, device=device, dtype=torch.int64).reshape(12, 2)
            storage_kernel("shift_put_segments")(
                edges, ptr, atom_ptr, out_ptr, out_ptr, mask, 1, len(src)
            )
            kept = storage_kernel("defrag_segmented")(src, ptr, mask)
            result.extend([edges, kept, src, ptr])
            system = field(n)
            occupied = torch.tensor([True, False, True], device=device)
            target = torch.zeros((3, 3), device=device, dtype=dtype)
            fit = torch.zeros_like(mask)
            storage_kernel("compute_put_fit_mask_per_system")(mask, occupied, fit)
            storage_kernel("put_masked_per_system")(
                system, mask, target, occupied, mask
            )
            storage_kernel("defrag_per_system")(system, mask)
            return result + [fit, target, occupied, mask, system]

    stream = torch.cuda.Stream()
    for holes in ([True] * 5, [False] * 5, [True, False, True, False, True]):
        reference = exercise("torch_reference", "cpu", holes)
        with torch.cuda.stream(stream):
            actual = exercise("hip", "cuda", holes)
            for tensor, expected in zip(actual, reference, strict=True):
                assert tensor.is_cuda
                torch.testing.assert_close(tensor.cpu(), expected, rtol=0, atol=0)
    stream.synchronize()


@pytest.mark.skipif(
    not getattr(torch.version, "__hcu_version__", None)
    or not torch.cuda.is_available(),
    reason="HCU device",
)
def test_storage_hip_dynamic_bounds_and_validation():
    from nvalchemiops import storage_hip

    from nvalchemi.data.storage_backend import storage_kernel

    with storage_backend("hip.storage-v1"):
        ptr = torch.tensor([0, 2**30], device="cuda", dtype=torch.int32)
        ids = torch.zeros(2, device="cuda", dtype=torch.int64)
        expand = storage_kernel("expand_segments")
        with pytest.raises(OverflowError):
            expand(ids, ptr)
        with pytest.raises(ValueError):
            expand(ids, ptr.cpu())
        with pytest.raises(ValueError):
            expand(ids.float(), ptr)
        with pytest.raises(BackendUnavailableError):
            storage_kernel("defrag_per_system")(
                ids.float().requires_grad_(), ids.bool()
            )
        empty = torch.empty((0, 2), device="cuda")
        bounds = torch.zeros(4, device="cuda", dtype=torch.int32)
        count = storage_kernel("defrag_segmented")(empty, bounds, ids[:0].bool())
        assert count.tolist() == [0] and bounds.tolist() == [0] * 4
        copied = torch.tensor([False, True, False], device="cuda")
        bounds = torch.tensor([0, 1, 2, 5, 5], dtype=torch.int32, device="cuda")
        payload = torch.tensor([[0.0], [1.0], [2.0], [3.0], [4.0]], device="cuda")
        with torch.no_grad():
            count = storage_kernel("defrag_segmented")(payload, bounds, copied)
        assert payload.flatten().tolist() == [0, 2, 3, 4, 0]
        assert bounds.tolist() == [0, 1, 4, 4, 4] and count.item() == 2

        ptr = torch.tensor([0, 1, 2], dtype=torch.int32, device="cuda")
        ids = torch.tensor([1, 0], dtype=torch.int64, device="cuda")
        ranks = torch.tensor([1, 2], dtype=torch.int32, device="cuda")
        values = torch.zeros((2, 2), dtype=torch.float32, device="cuda")
        for op, args in [
            (storage_hip._expand, (ptr, ids, ranks.long(), ids.clone())),
            (
                storage_hip._copy,
                (
                    values,
                    ptr,
                    ranks,
                    ranks.clone(),
                    values.clone(),
                    ptr.clone(),
                    0,
                    False,
                ),
            ),
            (
                storage_hip._shift,
                (ids.clone(), ptr, ptr.clone(), ptr.clone(), ptr.clone(), ranks, 0),
            ),
        ]:
            torch.library.opcheck(
                op, args, test_utils=("test_schema", "test_faketensor")
            )
