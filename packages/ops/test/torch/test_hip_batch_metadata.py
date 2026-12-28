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
import pytest
import torch

from nvalchemiops import _hip_neighbor_executor as hip
from nvalchemiops.torch_reference_cell_list import _grid_spec


DEVICES = ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.version.hip or not torch.cuda.is_available(), reason="requires allocated HIP device"))]


def legacy(cells, cutoff, limit):
    rows = [_grid_spec(cell, cutoff, max_nbins=limit, min_cells_per_dimension=1) for cell in cells]
    dims, radius = [torch.stack([row[i] for row in rows]) for i in (0, 1)]
    sizes = dims.long().prod(-1)
    offsets = torch.zeros(len(cells), device=cells.device, dtype=torch.int32)
    offsets[1:] = sizes.cumsum(0)[:-1].int()
    return dims, radius, offsets, torch.linalg.inv(cells)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("case", ["ordinary", "rotate", "compression", "shear", "reduction", "huge", "cutoff_boundary", "empty", "singular"])
def test_metadata_against_per_system_oracle(case, dtype, device, monkeypatch):
    cells = torch.tensor([[[12., 0, 0], [.3, 13, 0], [.2, .4, 14]],
                          [[6., .5, .1], [.7, 7, .2], [.3, .2, 8]],
                          [[100., 0, 0], [0, 100, 0], [0, 0, 100]]], dtype=dtype, device=device)
    cutoff = 2.0
    limit = 8192
    if case == "rotate":
        cells = cells @ cells.new_tensor([[.8, -.6, 0], [.6, .8, 0], [0, 0, 1]])
    elif case == "compression":
        cells *= .23
    elif case == "shear":
        cells = cells @ cells.new_tensor([[1, .4, 0], [.1, 1, .2], [.2, -.1, 1]])
    elif case == "reduction":
        limit = 25
    elif case == "huge":
        cells *= 1e7  # Original Python product is unbounded; int64 product would overflow.
    elif case == "cutoff_boundary":
        cells = torch.diag_embed(cells.new_tensor([[6., 12., 24.]]).expand(3, -1)).clone()
        cells[0, 0, 0] = torch.nextafter(cells[0, 0, 0], cells.new_tensor(float("-inf")))
        cells[2, 0, 0] = torch.nextafter(cells[2, 0, 0], cells.new_tensor(float("inf")))
        cutoff = 6.
    elif case == "empty":
        cells = cells[:0]
    elif case == "singular":
        cells[1, 1].zero_()  # Exact zero pivot in both dtypes, independent of LU rounding.
    monkeypatch.setattr(hip, "_MAX_NBINS", limit)
    if case == "singular":
        with pytest.raises(RuntimeError, match="volume == 0.0"):
            hip._current_cell_metadata(cells, cutoff)
        return
    actual = hip._current_cell_metadata(cells, cutoff)
    if case == "empty":
        assert [tuple(t.shape) for t in actual] == [(0, 3), (0, 3), (0,), (0, 3, 3)]
        return
    expected = legacy(cells, cutoff, limit)
    for a, b in zip(actual[:3], expected[:3]):
        assert torch.equal(a, b)
    tol = 2e-12 if dtype == torch.float64 else 2e-6
    torch.testing.assert_close(actual[3], expected[3], rtol=tol, atol=tol)
    assert actual[3].is_contiguous()


@pytest.mark.parametrize("batch", [False, True])
def test_inverse_preserves_runtime_error(monkeypatch, batch):
    error = RuntimeError("HIP allocation failed")

    def fail_inv(cell):
        raise error

    monkeypatch.setattr(torch.linalg, "inv", fail_inv)
    cell = torch.eye(3)
    with pytest.raises(RuntimeError) as caught:
        if batch:
            hip._current_cell_metadata(cell[None], 2.0)
        else:
            _grid_spec(cell, 2.0, max_nbins=8192, min_cells_per_dimension=1)
    assert caught.value is error
