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

"""Metadata for periodic and observer helper operations."""

from nvalchemiops._backend_types import Implementation

IMPLEMENTATIONS: tuple[Implementation, ...] = (
    Implementation(
        implementation_id="torch_reference.periodic_wrap-v1",
        operation="periodic_wrap",
        family="torch_reference",
        executor="nvalchemi._dynamics_reference.periodic",
        entrypoints=("wrap_positions_into_cell",),
        executor_owner="framework",
        features=frozenset({"inplace", "periodic"}),
        evidence="G2 periodic-hook reference contracts",
        default_strategy=True,
    ),
    Implementation(
        implementation_id="torch_reference.segmented_reduce-v1",
        operation="segmented_reduce",
        family="torch_reference",
        executor="nvalchemi._dynamics_reference.segmented_reduce",
        entrypoints=("scatter_reduce_per_graph",),
        executor_owner="framework",
        features=frozenset({"per_graph"}),
        evidence="G2 observer reference contracts",
        default_strategy=True,
    ),
)
