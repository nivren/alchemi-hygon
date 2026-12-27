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

"""CPU boundary tests for the isolated native HIP geometry candidate."""

from __future__ import annotations

import sys

import pytest
import torch

from nvalchemiops._hip_batch_query_geometry import (
    materialize_batch_query_geometry_hip_into,
)


def _empty_case() -> tuple[torch.Tensor, ...]:
    positions = torch.empty((0, 3), dtype=torch.float32)
    cells = torch.eye(3, dtype=torch.float32).unsqueeze(0)
    batch_idx = torch.empty(0, dtype=torch.int32)
    public = torch.empty((0, 4), dtype=torch.int32)
    shifts = torch.empty((0, 4, 3), dtype=torch.int32)
    counts = torch.empty(0, dtype=torch.int32)
    distances = torch.empty((0, 4), dtype=torch.float32)
    vectors = torch.empty((0, 4, 3), dtype=torch.float32)
    return positions, cells, batch_idx, public, shifts, counts, distances, vectors


def test_native_hip_batch_query_geometry_boundary_does_not_compile_on_import() -> None:
    assert "nvalchemiops._hip_batch_query_geometry" in sys.modules


def test_native_hip_batch_query_geometry_rejects_cpu_without_fallback() -> None:
    with pytest.raises(RuntimeError, match="visible HIP Torch device"):
        materialize_batch_query_geometry_hip_into(*_empty_case())


def test_native_hip_batch_query_geometry_rejects_autograd_inputs() -> None:
    values = list(_empty_case())
    values[0] = values[0].requires_grad_()
    with pytest.raises(RuntimeError, match="forward-only.*autograd"):
        materialize_batch_query_geometry_hip_into(*values)


@pytest.mark.skipif(
    not torch.version.hip or not torch.cuda.is_available(), reason="requires HIP"
)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_native_geometry_forward(dtype):
    with torch.cuda.stream(torch.cuda.Stream()):

        def tensor(data, kind=torch.int32):
            return torch.tensor(data, dtype=kind, device="cuda")

        x = tensor([[0.125, 0, 0], [1.875, 0, 0], [0, 0, 0]], dtype)
        h = torch.eye(3, device="cuda", dtype=dtype).repeat(2, 1, 1) * 2
        h[1, 1, 0] = 0.5
        idx = tensor([0, 0, 1])
        matrix = tensor([[1, 3], [0, 3], [2, 2]])
        shifts = tensor(
            [[[-1, 0, 0], [0, 0, 0]], [[1, 0, 0], [0, 0, 0]], [[0, 1, 0], [0, -1, 0]]]
        )
        counts = tensor([1, 1, 2])
        d = torch.empty_like(matrix, dtype=dtype)
        v = torch.empty_like(shifts, dtype=dtype)
        run = materialize_batch_query_geometry_hip_into
        args = (x, h, idx, matrix, shifts, counts)
        run(*args, d, v)
        torch.library.opcheck(
            torch.ops.nvalchemiops._batch_query_geometry_hip.default,
            (*args, d, v),
            test_utils=("test_schema", "test_faketensor"),
        )
        expected = tensor(
            [
                [[-0.25, 0, 0], [0, 0, 0]],
                [[0.25, 0, 0], [0, 0, 0]],
                [[0.5, 2, 0], [-0.5, -2, 0]],
            ],
            dtype,
        )
        torch.testing.assert_close(v, expected)
        torch.testing.assert_close(d, expected.norm(dim=-1))
        with pytest.raises(ValueError, match="alias"):
            run(*args, v.flatten()[1:7].view_as(d), v)
        with pytest.raises(ValueError, match="invalid active"):
            run(x, h, idx, matrix + 3, shifts, counts, d, v)
        run(x[:0], h, idx[:0], matrix[:0], shifts[:0], counts[:0], d[:0], v[:0])
