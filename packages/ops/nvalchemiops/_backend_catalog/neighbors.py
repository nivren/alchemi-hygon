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

"""Metadata for Torch-reference neighbor-list strategies."""

from nvalchemiops._backend_types import Implementation

IMPLEMENTATIONS: tuple[Implementation, ...] = (
    Implementation(
        implementation_id="torch_reference.neighbor.dense-v1",
        operation="neighbor_list",
        family="torch_reference",
        strategy="dense",
        executor="nvalchemiops.torch_reference",
        entrypoints=("neighbor_list",),
        executor_owner="ops",
        features=frozenset(
            {
                "no_pbc",
                "periodic",
                "full",
                "half",
                "matrix",
                "coo",
                "distances",
                "vectors",
            }
        ),
        excluded_feature_sets=(frozenset({"periodic", "half"}),),
        evidence="reports/upstream-s33-2026-12.md",
        default_strategy=True,
    ),
    Implementation(
        implementation_id="torch_reference.neighbor.cell_list-v1",
        operation="neighbor_list",
        family="torch_reference",
        strategy="cell_list",
        executor="nvalchemiops.torch_reference_cell_list",
        entrypoints=("neighbor_list",),
        executor_owner="ops",
        features=frozenset(
            {
                "no_pbc",
                "periodic",
                "full",
                "half",
                "matrix",
                "coo",
                "distances",
                "vectors",
            }
        ),
        max_gradient_order=2,
        evidence="reports/upstream-s33-2026-12.md",
    ),
    Implementation(
        implementation_id="hip.neighbor.cell_list-v1",
        operation="neighbor_list",
        family="hip",
        strategy="cell_list",
        executor="nvalchemiops._hip_neighbor_executor",
        entrypoints=("neighbor_list",),
        executor_owner="ops",
        features=frozenset({"periodic", "full", "matrix", "coo", "variable_cell"}),
        dtypes=frozenset({"float32", "float64"}),
        max_gradient_order=0,
        devices=frozenset({"cuda"}),
        evidence="reports/upstream-s34-2026-12.md",
        default_strategy=True,
        auto_enabled=False,
    ),
    Implementation(
        implementation_id="hip.neighbor.cell_list_torch_geometry-v1",
        operation="neighbor_list",
        family="hip",
        strategy="cell_list_torch_geometry",
        executor="nvalchemiops._hip_neighbor_geometry",
        entrypoints=("neighbor_list",),
        executor_owner="ops",
        features=frozenset(
            {"periodic", "full", "matrix", "coo", "variable_cell", "distances", "vectors"}
        ),
        dtypes=frozenset({"float32", "float64"}),
        max_gradient_order=2,
        devices=frozenset({"cuda"}),
        evidence="reports/upstream-s35-2026-12.md",
        auto_enabled=False,
        default_strategy=False,
    ),
)
