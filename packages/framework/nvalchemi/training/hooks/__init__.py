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
"""Training hooks bundled with :mod:`nvalchemi.training`."""

from __future__ import annotations

from nvalchemi._optional import resolve_export

_EXPORTS = {
    "BaseFingerprintHook": "nvalchemi.training.peft.fingerprints",
    "CheckpointHook": "nvalchemi.training.hooks.checkpoint",
    "DDPHook": "nvalchemi.training.hooks.ddp",
    "EMAHook": "nvalchemi.training.hooks.ema",
    "FineTuningSummaryHook": "nvalchemi.training.hooks.finetune",
    "MixedPrecisionHook": "nvalchemi.training.hooks.mixed_precision",
    "ModulePatchHook": "nvalchemi.training.hooks.finetune",
    "TorchProfilerHook": "nvalchemi.hooks",
    "TrainableParameterHook": "nvalchemi.training.hooks.finetune",
    "TrainingUpdateHook": "nvalchemi.training.hooks.update",
    "TrainingUpdateOrchestrator": "nvalchemi.training.hooks.update",
}

__all__ = [
    "CheckpointHook",
    "BaseFingerprintHook",
    "DDPHook",
    "EMAHook",
    "MixedPrecisionHook",
    "TorchProfilerHook",
    "FineTuningSummaryHook",
    "ModulePatchHook",
    "TrainableParameterHook",
    "TrainingUpdateHook",
    "TrainingUpdateOrchestrator",
]


def __getattr__(name: str) -> object:
    return resolve_export(globals(), _EXPORTS, name)


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
