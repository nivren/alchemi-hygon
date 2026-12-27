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
"""Shared hook infrastructure for nvalchemi workflows."""

from __future__ import annotations

from nvalchemi._optional import resolve_export

_EXPORTS = {
    "BaseRichLayout": "nvalchemi.hooks.reporting",
    "BiasContext": "nvalchemi.hooks._context",
    "BiasedPotentialHook": "nvalchemi.hooks.bias",
    "CheckpointableHook": "nvalchemi.hooks._protocol",
    "DynamicsContext": "nvalchemi.hooks._context",
    "DynamicsRichLayout": "nvalchemi.hooks.reporting",
    "GenerationContext": "nvalchemi.hooks._context",
    "Hook": "nvalchemi.hooks._protocol",
    "HookContext": "nvalchemi.hooks._context",
    "HookRegistryMixin": "nvalchemi.hooks._registry",
    "NeighborListHook": "nvalchemi.hooks.neighbor_list",
    "Reporter": "nvalchemi.hooks.reporting",
    "ReporterMessage": "nvalchemi.hooks.reporting",
    "ReportingErrorPolicy": "nvalchemi.hooks.reporting",
    "ReportingOrchestrator": "nvalchemi.hooks.reporting",
    "ReportingState": "nvalchemi.hooks.reporting",
    "RichLayout": "nvalchemi.hooks.reporting",
    "RichReporter": "nvalchemi.hooks.reporting",
    "ScalarCallback": "nvalchemi.hooks.reporting",
    "ScalarSnapshot": "nvalchemi.hooks.reporting",
    "StageTimingHook": "nvalchemi.hooks.stage_timing",
    "StatefulHook": "nvalchemi.hooks._protocol",
    "TensorBoardReporter": "nvalchemi.hooks.reporting",
    "TensorBoardWriter": "nvalchemi.hooks.reporting",
    "TorchProfilerHook": "nvalchemi.hooks.physicsnemo_profiling",
    "TrainContext": "nvalchemi.hooks._context",
    "TrainingRichLayout": "nvalchemi.hooks.reporting",
    "WrapPeriodicHook": "nvalchemi.hooks.periodic",
    "collect_scalars": "nvalchemi.hooks.reporting",
    "extract_dynamics_scalars": "nvalchemi.hooks.reporting",
    "extract_loss_scalars": "nvalchemi.hooks.reporting",
    "extract_optimizer_lr_scalars": "nvalchemi.hooks.reporting",
    "extract_scalars": "nvalchemi.hooks.reporting",
}

__all__ = [
    "BaseRichLayout",
    "BiasContext",
    "BiasedPotentialHook",
    "CheckpointableHook",
    "DynamicsContext",
    "DynamicsRichLayout",
    "GenerationContext",
    "Hook",
    "HookContext",
    "HookRegistryMixin",
    "NeighborListHook",
    "Reporter",
    "ReporterMessage",
    "ReportingErrorPolicy",
    "ReportingOrchestrator",
    "ReportingState",
    "RichLayout",
    "RichReporter",
    "ScalarCallback",
    "ScalarSnapshot",
    "StatefulHook",
    "TensorBoardReporter",
    "TensorBoardWriter",
    "StageTimingHook",
    "TorchProfilerHook",
    "TrainContext",
    "TrainingRichLayout",
    "WrapPeriodicHook",
    "collect_scalars",
    "extract_dynamics_scalars",
    "extract_loss_scalars",
    "extract_optimizer_lr_scalars",
    "extract_scalars",
]


def __getattr__(name: str) -> object:
    return resolve_export(globals(), _EXPORTS, name)


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
