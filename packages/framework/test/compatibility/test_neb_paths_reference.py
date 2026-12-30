# SPDX-License-Identifier: Apache-2.0
"""S10.0: path energy reductions independent of the Warp force kernel."""

import sys
from dataclasses import replace
from types import ModuleType

import nvalchemiops.backend as registry
import pytest
import torch
from nvalchemiops.backend import (
    BackendUnavailableError,
    ImplementationRegistry,
    resolve_backend,
)
from nvalchemiops.executor import clear_entrypoint_cache

from nvalchemi.data import AtomicData, Batch
from nvalchemi.dynamics import DynamicsStage
from nvalchemi.dynamics.mep import NEB, NEBMethod, interpolate_paths, validate_paths
from nvalchemi.dynamics.mep.hooks import PathEnergyStatsHook
from nvalchemi.dynamics.mep.path_ops.torch_paths import path_energy_stats
from nvalchemi.hooks import DynamicsContext


def buffers(energies, count):
    return (
        energies.new_empty(count),
        energies.new_empty(count),
        energies.new_empty(count, dtype=torch.int32),
    )


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_packed_paths(device, dtype):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires a visible accelerator")
    # Endpoints can exceed all interior energies. Tied maxima span tile lanes.
    e = torch.full((43,), -9.0, dtype=dtype, device=device)
    e[:7] = e.new_tensor([10, -3, 7, 1, 4, 4, 2])
    e[38:40] = -2
    e[-1] = -6
    ptr = torch.tensor([0, 3, 7, 43], dtype=torch.int32, device=device)
    original = e.clone(), ptr.clone()
    out = buffers(e, 3)
    assert path_energy_stats(e, ptr, *out, backend="torch_reference") is None
    for tensor, values in zip(out, ([7, 1, -9], [-3, 4, -2], [1, 4, 38]), strict=True):
        torch.testing.assert_close(tensor, tensor.new_tensor(values), rtol=0, atol=0)
    assert torch.equal(original[0], e) and torch.equal(original[1], ptr)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_double_well_hook(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires a visible accelerator")

    # V(x) = (x²-1)² has a unit barrier at x=0.
    def endpoint(x):
        return Batch.from_data_list(
            [
                AtomicData(
                    atomic_numbers=torch.tensor([3]),
                    positions=torch.tensor([[x, 0.0, 0.0]], dtype=torch.float64),
                )
            ]
        ).to(device)

    batch = interpolate_paths(endpoint(-1.0), endpoint(1.0), num_images=5)
    validate_paths(batch)
    x = batch.positions[:, :1]
    batch.energy = (x.square() - 1).square()
    ctx = DynamicsContext(
        batch=batch,
        active_graph_mask=torch.ones(5, dtype=torch.bool, device=device),
        step_count=0,
    )
    hook = PathEnergyStatsHook(backend="torch_reference")
    hook(ctx, DynamicsStage.ON_ADMISSION)
    hook(ctx, DynamicsStage.AFTER_COMPUTE)
    stats = hook.get_stats(ctx)
    assert stats.highest_interior_image_idx.item() == 2
    assert (stats.highest_interior_energy - stats.endpoint_reference_energy).item() == 1
    batch.energy[1] = 3
    with pytest.raises(RuntimeError):
        hook.get_stats(ctx)
    hook(ctx, DynamicsStage.AFTER_COMPUTE)
    assert hook.get_stats(ctx).highest_interior_image_idx.item() == 1


@pytest.mark.parametrize("offsets", [[1, 4], [0, 3], [0, 2, 4], [0, 5, 4]])
def test_invalid_offsets(offsets):
    e = torch.zeros(4)
    ptr = torch.tensor(offsets, dtype=torch.int32)
    with pytest.raises(ValueError, match="path_ptr"):
        path_energy_stats(
            e, ptr, *buffers(e, len(offsets) - 1), backend="torch_reference"
        )


def test_explicit_backend_and_buffer_contract():
    e = torch.tensor([2.0, 3.0, 4.0])
    ptr = torch.tensor([0, 3], dtype=torch.int32)
    out = buffers(e, 1)
    with pytest.raises(BackendUnavailableError):
        path_energy_stats(e, ptr, *out, backend="hip")
    with pytest.raises(ValueError, match="overlap"):
        path_energy_stats(e, ptr, e[:1], *out[1:], backend="torch_reference")
    with pytest.raises(ValueError, match="gradient"):
        path_energy_stats(e.requires_grad_(), ptr, *out, backend="torch_reference")


def test_legacy_default_requires_warp():
    import importlib.util

    if importlib.util.find_spec("warp") is not None:
        pytest.skip("requires a Warp-free interpreter")
    assert NEB.__name__ == "NEB"
    with pytest.raises(ImportError, match="warp"):
        NEBMethod()
    e = torch.ones(3)
    with pytest.raises(ImportError, match="warp"):
        path_energy_stats(e, torch.tensor([0, 3], dtype=torch.int32), *buffers(e, 1))


def test_second_registered_path_backend(monkeypatch):
    """A second executor enters via metadata alone."""
    module = ModuleType("test_neb_executor")

    def fill(energy, ptr, reference, peak, image):
        reference.fill_(1)
        peak.fill_(3)
        image.fill_(1)

    module.path_energy_stats = fill
    monkeypatch.setitem(sys.modules, module.__name__, module)
    base = registry.DEFAULT_IMPLEMENTATION_REGISTRY.get(
        "torch_reference.path-energy-stats-v1"
    )
    second = replace(
        base,
        implementation_id="test.path-stats-v1",
        family="test",
        executor=module.__name__,
    )
    monkeypatch.setattr(
        registry,
        "DEFAULT_IMPLEMENTATION_REGISTRY",
        ImplementationRegistry([base, second]),
    )
    e = torch.tensor([1.0, 3.0, 4.0])
    ptr = torch.tensor([0, 3], dtype=torch.int32)
    out = buffers(e, 1)
    try:
        path_energy_stats(e, ptr, *out, backend="test")
        assert [t.item() for t in out] == [1, 3, 1]
    finally:
        clear_entrypoint_cache()


def test_selection_must_match_operation_and_precision():
    e = torch.ones(3)
    ptr = torch.tensor([0, 3], dtype=torch.int32)
    selected = resolve_backend(
        "torch_reference", operation="path_energy_stats", device="cpu", dtype=e.dtype
    )
    for invalid in (
        replace(selected, dtype="float64"),
        replace(selected, operation="other"),
    ):
        with pytest.raises(ValueError, match="selection"):
            path_energy_stats(e, ptr, *buffers(e, 1), selection=invalid)


def test_nonfinite_and_aliased_outputs_fail_before_writes():
    e = torch.tensor([0.0, float("nan"), 3.0])
    ptr = torch.tensor([0, 3], dtype=torch.int32)
    out = buffers(e, 1)
    with pytest.raises(ValueError, match="finite"):
        path_energy_stats(e, ptr, *out, backend="torch_reference")
    e[1] = 1
    with pytest.raises(ValueError, match="overlap"):
        path_energy_stats(e, ptr, out[0], out[0], out[2], backend="torch_reference")
