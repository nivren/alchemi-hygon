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

"""Metadata for Torch-reference interaction operations."""

from nvalchemiops._backend_types import Implementation

IMPLEMENTATIONS: tuple[Implementation, ...] = (
    Implementation(
        implementation_id="torch_reference.lj_energy_forces-v1",
        operation="lj_energy_forces",
        family="torch_reference",
        executor="nvalchemiops.torch_reference",
        entrypoints=("lj_energy_forces",),
        executor_owner="ops",
        features=frozenset({"no_pbc", "periodic", "full", "half", "forces"}),
        excluded_feature_sets=(frozenset({"periodic", "half"}),),
        max_gradient_order=2,
        evidence="G1 Torch-reference LJ force/curvature contracts",
        default_strategy=True,
    ),
)
