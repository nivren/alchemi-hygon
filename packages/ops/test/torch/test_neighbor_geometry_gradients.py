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
"""Analytic periodic-pair oracle for the Ops 0.6 differentiable outputs."""

import pytest
import torch

from nvalchemiops.backend import BackendUnavailableError, resolve_backend
from nvalchemiops.dispatch import dispatch_neighbor_list


@pytest.fixture(params=["torch_reference", "hip"])
def route(request):
    if request.param == "hip":
        if not torch.version.hip or not torch.cuda.is_available():
            pytest.skip("requires HIP")
        return "cuda", dict(backend="hip", method="cell_list_torch_geometry")
    return "cpu", dict(backend="torch_reference", method="cell_list")


def test_hybrid_capabilities():
    opts = dict(
        operation="neighbor_list",
        device="cuda",
        dtype=torch.float64,
        strategy="cell_list_torch_geometry",
        features={"periodic", "full", "coo", "distances", "vectors"},
    )
    selection = resolve_backend("hip", gradient_order=2, **opts)
    assert selection.implementation_id == "hip.neighbor.cell_list_torch_geometry-v1"
    for backend, order in (("hip", 3), ("auto", 1)):
        with pytest.raises(BackendUnavailableError):
            resolve_backend(backend, gradient_order=order, **opts)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("coo", [False, True])
def test_force_loss_and_cell_hessian(route, dtype, coo):
    device, opts = route
    x = torch.tensor(
        [[0.125, 0, 0], [1.875, 0, 0], [0, 0, 0], [0.375, 0.125, 0]],
        dtype=dtype,
        device=device,
        requires_grad=True,
    )
    h = (torch.eye(3, dtype=dtype, device=device).repeat(2, 1, 1) * 2).requires_grad_()
    model = torch.nn.Linear(1, 1, bias=False, device=device, dtype=dtype)
    with torch.no_grad():
        model.weight.fill_(1.5)
    edges, counts, shifts, d, v = dispatch_neighbor_list(
        x,
        0.6,
        cell=h,
        pbc=torch.ones(2, 3, device=device, dtype=torch.bool),
        batch_ptr=torch.tensor([0, 2, 4], device=device, dtype=torch.int32),
        return_neighbor_list=coo,
        max_neighbors=3,
        return_distances=True,
        return_vectors=True,
        **opts,
    )
    a, b = x[1] - x[0] - h[0, 0], x[3] - x[2]
    expected = torch.stack((a, -a, b, -b))
    if coo:
        assert counts.tolist() == [0, 1, 2, 3, 4]
        assert edges[1].tolist() == [1, 0, 3, 2]
    else:
        assert counts.tolist() == [1] * 4
        assert not d[:, 1:].any() and not v[:, 1:].any()
        d, v = d[:, 0], v[:, 0]
    torch.testing.assert_close(v, expected)
    torch.testing.assert_close(d, expected.norm(dim=-1))

    def derivatives(distances, vectors):
        features = distances.pow(3) + 0.25 * vectors.square().sum(-1)
        energy = model(features[:, None]).sum() / 2
        gx, gh = torch.autograd.grad(energy, (x, h), create_graph=True)
        force_loss = (-gx - 0.1).square().sum()
        (mixed,) = torch.autograd.grad(
            force_loss, model.parameters(), retain_graph=True
        )
        hx, hh = torch.autograd.grad(gx[0, 0] + gh[0, 0, 1], (x, h))
        return gx, gh, hx, hh, mixed

    actual = derivatives(d, v)
    oracle = derivatives(expected.norm(dim=-1), expected)
    # dL/dw = 4 w sum_i ((3 r_i + 0.5) r_i)^2, one term per pair.
    torch.testing.assert_close(actual[-1], x.new_tensor([[3.2504101149029463]]))
    for value, reference in zip(actual, oracle):
        torch.testing.assert_close(value, reference)


@pytest.mark.parametrize("dtype,eps", [(torch.float32, 1e-6), (torch.float64, 1e-12)])
def test_short_distance_derivatives(route, dtype, eps):
    device, opts = route
    x = torch.tensor(
        [[0, 0, 0], [eps / 4, 0, 0]], device=device, dtype=dtype, requires_grad=True
    )
    *_, d = dispatch_neighbor_list(
        x,
        0.5,
        cell=torch.eye(3, device=device, dtype=dtype),
        pbc=torch.ones(3, device=device, dtype=torch.bool),
        return_distances=True,
        **opts,
    )
    torch.testing.assert_close(d[0, 0], x[1, 0], atol=0, rtol=1e-6)
    (g,) = torch.autograd.grad(d[0, 0], x, create_graph=True)
    (h,) = torch.autograd.grad(g[1, 0], x)
    torch.testing.assert_close(g[1, 0], x.new_tensor(0.25))
    torch.testing.assert_close(h[1, 0], x.new_tensor(1 / eps), atol=0, rtol=1e-6)


def test_distance_finite_differences():
    from nvalchemiops.torch_reference import _PairDistance

    vectors = torch.tensor(
        [[0.25, 0.125, -0.5], [0.25, 0.0, 0.0]], requires_grad=True, dtype=torch.float64
    )
    assert torch.autograd.gradcheck(_PairDistance.apply, vectors)
    assert torch.autograd.gradgradcheck(_PairDistance.apply, vectors)


@pytest.mark.parametrize("coo", [False, True])
def test_empty_geometry_and_vector_only(route, coo):
    device, opts = route
    x = torch.empty(0, 3, device=device)
    kwargs = dict(
        cell=torch.eye(3, device=device),
        pbc=torch.ones(3, device=device, dtype=torch.bool),
        max_neighbors=2,
        return_neighbor_list=coo,
        **opts,
    )
    *_, d, v = dispatch_neighbor_list(
        x, 0.3, return_vectors=True, return_distances=True, **kwargs
    )
    assert d.shape == ((0,) if coo else (0, 2))
    assert v.shape == (*d.shape, 3)
    pair = x.new_tensor([[0.125, 0, 0], [0.875, 0, 0]], requires_grad=True)
    _, _, _, v = dispatch_neighbor_list(pair, 0.3, return_vectors=True, **kwargs)
    (grad,) = torch.autograd.grad(v.reshape(-1, 3)[0, 0], pair)
    torch.testing.assert_close(grad[:, 0], x.new_tensor([-1, 1]))


@pytest.mark.parametrize("method", ["dense", "cell_list"])
@pytest.mark.parametrize("dtype,eps", [(torch.float32, 1e-6), (torch.float64, 1e-12)])
def test_distance_matches_upstream_coo_reconstruction(method, dtype, eps):
    # Load only the upstream pure Torch file: its package initializer requires Warp.
    import runpy
    from pathlib import Path

    import nvalchemiops

    path = Path(nvalchemiops.__file__).parent / "torch/neighbors/_autograd.py"
    reconstruct = runpy.run_path(str(path))["_reconstruct_coo_geometry"]
    x = torch.tensor(
        [[0, 0, 0], [eps / 4, 0, 0], [0.75, 0.125, 0]], dtype=dtype, requires_grad=True
    )
    cell = torch.eye(3, dtype=dtype, requires_grad=True)
    edges, _, shifts, distances, vectors = dispatch_neighbor_list(
        x,
        0.4,
        cell=cell,
        pbc=torch.ones(3, dtype=torch.bool),
        method=method,
        return_neighbor_list=True,
        return_distances=True,
        return_vectors=True,
    )
    expected_d, expected_v = reconstruct(x, cell, edges, shifts)
    torch.testing.assert_close(distances, expected_d, atol=0, rtol=1e-6)
    torch.testing.assert_close(vectors, expected_v)
    for actual, expected in zip(
        torch.autograd.grad(distances.sum(), (x, cell)),
        torch.autograd.grad(expected_d.sum(), (x, cell)),
    ):
        torch.testing.assert_close(actual, expected)
