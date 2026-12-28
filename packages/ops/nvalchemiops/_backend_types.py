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
"""Dependency-free value objects shared by registry metadata modules."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

BackendFamily = str
ImplementationId = str
ExecutorOwner = Literal["ops", "framework"]
LEGACY_IMPLEMENTATION_ID = "warp.legacy-upstream-v1"


@dataclass(frozen=True)
class Implementation:
    """One registered operation implementation and its verified capability width."""

    implementation_id: ImplementationId
    operation: str
    family: BackendFamily
    strategy: str | None = None
    executor: str | None = None
    entrypoints: tuple[str, ...] = ()
    executor_owner: ExecutorOwner | None = None
    features: frozenset[str] = frozenset()
    dtypes: frozenset[str] = frozenset({"float32", "float64"})
    max_gradient_order: int = 0
    devices: frozenset[str] = frozenset({"cpu", "cuda"})
    excluded_feature_sets: tuple[frozenset[str], ...] = ()
    evidence: str = ""
    default_strategy: bool = False
    # Explicit family defaults and evidence-based auto admission are separate.
    auto_enabled: bool = False

    def supports(
        self,
        *,
        device: str,
        dtype: str | None,
        gradient_order: int,
        features: frozenset[str],
    ) -> bool:
        """Return whether this implementation can honour the request contract."""
        return (
            (device == "unspecified" or device in self.devices)
            and (dtype is None or dtype in self.dtypes)
            and gradient_order <= self.max_gradient_order
            and features.issubset(self.features)
            and not any(
                excluded.issubset(features) for excluded in self.excluded_feature_sets
            )
        )

    @property
    def backend(self) -> str:
        """Compatibility view for capability inventory callers."""
        return self.family
