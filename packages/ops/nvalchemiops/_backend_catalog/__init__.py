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

from nvalchemiops._backend_types import Implementation
from .interactions import IMPLEMENTATIONS as INTERACTIONS
from .legacy import IMPLEMENTATIONS
from .dynamics import IMPLEMENTATIONS as DYNAMICS
from .observability import IMPLEMENTATIONS as OBSERVABILITY
from .neighbors import IMPLEMENTATIONS as NEIGHBORS


_STORAGE = tuple(
    Implementation(
        implementation_id=f"{family}.storage-v1",
        family=family,
        operation="storage",
        executor=f"nvalchemiops.storage_{module}",
        executor_owner="ops",
        devices=devices,
        entrypoints=(
            "compute_put_fit_mask_per_system",
            "put_masked_per_system",
            "defrag_per_system",
            "put_masked_segmented",
            "defrag_segmented",
            "shift_put_segments",
            "expand_segments",
        ),
        dtypes=frozenset({"bool", "int32", "int64", "float32", "float64"}),
        auto_enabled=False,
        evidence="docs/S32_STORAGE_CONTRACT.md",
    )
    for family, module, devices in (
        ("torch_reference", "reference", frozenset({"cpu", "cuda"})),
        ("hip", "hip", frozenset({"cuda"})),
    )
)


def default_implementations() -> tuple[Implementation, ...]:
    return (
        *IMPLEMENTATIONS,
        *NEIGHBORS,
        *INTERACTIONS,
        *DYNAMICS,
        *OBSERVABILITY,
        *_STORAGE,
    )
