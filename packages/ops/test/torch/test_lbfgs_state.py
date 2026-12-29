# SPDX-License-Identifier: Apache-2.0
"""Fixed-cell L-BFGS state ABI, backend selection and error boundaries."""

import dataclasses
import importlib.util

import pytest
import torch

from nvalchemiops.backend import BackendUnavailableError, resolve_backend
from nvalchemiops.lbfgs import LBFGSState, lbfgs_prepare_state

FIELDS = (
    "x_base",
    "force_base",
    "direction",
    "s_history",
    "y_history",
    "ys",
    "yy",
    "alpha_hist",
    "beta_hist",
    "ss",
    "gg",
    "d0",
    "dmax",
    "dquad",
    "alpha_step",
    "iteration",
    "end",
    "n_loop",
    "history_count",
)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("atoms", [(1, 4, 2), (0, 3, 0), (0,), ()])
@pytest.mark.parametrize("history_size", [1, 6])
def test_state_layout(atoms, dtype, history_size):
    """Exercise CPU state for a range of independent batch sizes."""
    _check_layout(atoms, dtype, history_size, "cpu")


def _check_layout(atoms, dtype, history_size, device):
    """Check shapes, order, precision, initial values and independent storage."""
    n, b, m = sum(atoms), len(atoms), history_size
    state = lbfgs_prepare_state(
        n, b, dtype=dtype, device=device, history_size=m, backend="torch_reference"
    )
    assert isinstance(state, LBFGSState)
    assert (state.num_dofs, state.num_systems, state.history_size) == (n, b, m)
    assert tuple(f.name for f in dataclasses.fields(state)) == FIELDS
    shapes = [(n, 3)] * 3 + [(n, m, 3)] * 2 + [(b, m)] * 4 + [(b,)] * 10
    seen = set()
    for i, (name, shape) in enumerate(zip(FIELDS, shapes, strict=True)):
        tensor = getattr(state, name)
        assert tensor.shape == shape and tensor.is_contiguous()
        assert tensor.device == torch.device(device)
        assert tensor.dtype == (torch.int32 if i >= 15 else dtype)
        assert not tensor.requires_grad
        if tensor.numel():
            assert tensor.data_ptr() not in seen
            seen.add(tensor.data_ptr())
        value = {14: 1, 15: -1}.get(i, 0)
        torch.testing.assert_close(
            tensor, torch.full_like(tensor, value), rtol=0, atol=0
        )


def test_heterogeneous_state_and_reset():
    """Write one system and one slot, and verify isolation and fresh allocations."""
    selected = resolve_backend(
        "torch_reference",
        operation="lbfgs_prepare_state",
        device="cpu",
        dtype=torch.float64,
        features={"fixed_cell", "batch", "heterogeneous"},
    )
    a = lbfgs_prepare_state(7, 3, selection=selected, device="cpu")
    b = lbfgs_prepare_state(7, 3, backend=selected.implementation_id, device="cpu")
    a.s_history[1:5, 1].fill_(1)
    a.iteration[1] = 3
    assert a.s_history.sum() == 12
    assert a.iteration.tolist() == [-1, 3, -1]
    assert b.s_history.count_nonzero() == 0
    assert b.iteration.tolist() == [-1, -1, -1]
    a.validate()


@pytest.mark.parametrize(
    "backend", ["hip", "triton", "auto", "unknown", "torch_reference.bfgs-ase-v1"]
)
def test_unsupported_request(backend):
    """Reject unavailable or unrelated executors."""
    with pytest.raises(BackendUnavailableError):
        lbfgs_prepare_state(2, 1, backend=backend)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"num_dofs": -1},
        {"num_systems": -1},
        {"num_systems": 0},
        {"history_size": 0},
        {"history_size": True},
        {"num_dofs": False},
        {"num_systems": 1.5},
        {"dtype": torch.float16},
        {"device": "meta"},
    ],
)
def test_invalid_allocation(kwargs):
    """Reject invalid metadata before allocating."""
    args = {"num_dofs": 3, "num_systems": 1, "backend": "torch_reference"}
    with pytest.raises((ValueError, BackendUnavailableError)):
        lbfgs_prepare_state(**(args | kwargs))


def test_selection_contract():
    """Reject mismatches and unregistered capabilities."""
    resolve_backend("torch_reference", operation="lbfgs_prepare_state", features={"variable_cell"})
    with pytest.raises(BackendUnavailableError):
        resolve_backend("torch_reference", operation="lbfgs_step_coord", features={"variable_cell"})
    for kwargs in ({"features": {"line_search"}}, {"gradient_order": 1}):
        with pytest.raises(BackendUnavailableError):
            resolve_backend(
                "torch_reference", operation="lbfgs_prepare_state", **kwargs
            )
    sel = resolve_backend(
        "torch_reference",
        operation="lbfgs_prepare_state",
        device="cpu",
        dtype=torch.float64,
    )
    for bad in ({"dtype": torch.float32}, {"device": "cuda"}, {"backend": "hip"}):
        with pytest.raises(BackendUnavailableError):
            lbfgs_prepare_state(3, 2, selection=sel, **bad)
    other = resolve_backend("torch_reference", operation="storage")
    with pytest.raises(BackendUnavailableError):
        lbfgs_prepare_state(3, 2, selection=other)


@pytest.mark.parametrize("backend", [None, "warp"])
def test_legacy_is_explicitly_preserved(backend):
    """Default and Warp requests use the upstream binding."""
    if importlib.util.find_spec("warp") is None:
        with pytest.raises(ModuleNotFoundError, match="warp"):
            lbfgs_prepare_state(1, 1, backend=backend)
        return

    from nvalchemiops.torch import lbfgs as upstream

    legacy = lbfgs_prepare_state(7, 3, backend=backend, device="cpu")
    assert isinstance(legacy, upstream.LBFGSState)
    reference = lbfgs_prepare_state(7, 3, backend="torch_reference", device="cpu")
    for name in FIELDS:
        torch.testing.assert_close(
            getattr(reference, name), getattr(legacy, name), rtol=0, atol=0
        )


@pytest.mark.parametrize("field", ["force_base", "s_history", "iteration"])
def test_reassigned_tensor_is_checked(field):
    """Detect invalid state before a future step can write through a bad view."""
    state = lbfgs_prepare_state(3, 2, backend="torch_reference")
    bad = {
        "force_base": torch.zeros(3, 2, dtype=torch.float64),
        "s_history": torch.zeros(3, 6, 3, dtype=torch.float32),
        "iteration": torch.zeros(2, dtype=torch.int64),
    }
    setattr(state, field, bad[field])
    with pytest.raises(ValueError, match=field):
        state.validate()


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires visible Torch accelerator"
)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_state_on_current_stream(dtype):
    """Verify device state for ragged and empty input on a caller-owned stream."""
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        for counts in ((1, 4, 2), (0, 3, 0), ()):
            _check_layout(counts, dtype, 6, device=stream.device)


def test_registry_binds_only_state_constructor(monkeypatch):
    """A preselected decision must reach the executor without another lookup."""
    from nvalchemiops import lbfgs
    from nvalchemiops.executor import load_entrypoint

    selected = resolve_backend("torch_reference", operation="lbfgs_prepare_state")
    with pytest.raises(BackendUnavailableError):
        load_entrypoint(selected, "lbfgs_step_coord")
    with pytest.raises(BackendUnavailableError):
        load_entrypoint(selected, "lbfgs_prepare_cell_state")

    def unexpected(*args, **kwargs):
        raise AssertionError("pre-resolved selection was resolved again")

    monkeypatch.setattr(lbfgs, "resolve_backend", unexpected)
    state = lbfgs_prepare_state(2, 1, selection=selected)
    assert state.num_dofs == 2


def test_writable_views_must_be_disjoint():
    """Allow distinct views of one packed buffer while rejecting overlap."""
    state = lbfgs_prepare_state(3, 2, backend="torch_reference")
    buf = torch.zeros(6, 3, dtype=torch.float64)
    state.x_base, state.force_base = buf[:3], buf[3:]
    state.validate()
    state.force_base = buf[2:5]
    with pytest.raises(ValueError, match="overlap"):
        state.validate()
