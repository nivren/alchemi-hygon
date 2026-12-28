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
"""Training framework for ALCHEMI — stages, specs, losses, and checkpoint I/O."""

from __future__ import annotations

from nvalchemi._optional import resolve_export

_EXPORTS = {
    "BaseLossFunction": "nvalchemi.training.losses",
    "BaseSpec": "nvalchemi.training._spec",
    "BatchValidationCallback": "nvalchemi.training._validation",
    "CheckpointHook": "nvalchemi.training.hooks",
    "CheckpointManifest": "nvalchemi.training._checkpoint",
    "CheckpointValidator": "nvalchemi.training._checkpoint",
    "ComposedLossFunction": "nvalchemi.training.losses",
    "ComposedLossOutput": "nvalchemi.training.losses",
    "ConstantWeight": "nvalchemi.training.losses",
    "CosineWeight": "nvalchemi.training.losses",
    "DDPHook": "nvalchemi.training.hooks",
    "DTypePolicy": "nvalchemi.training.losses",
    "EMAHook": "nvalchemi.training.hooks",
    "EnergyHuberLoss": "nvalchemi.training.losses",
    "EnergyMAELoss": "nvalchemi.training.losses",
    "EnergyMSELoss": "nvalchemi.training.losses",
    "FineTuningStrategy": "nvalchemi.training.finetune",
    "ForceHuberLoss": "nvalchemi.training.losses",
    "ForceL2NormLoss": "nvalchemi.training.losses",
    "ForceMSELoss": "nvalchemi.training.losses",
    "LinearWeight": "nvalchemi.training.losses",
    "LossTargetAssemblyProtocol": "nvalchemi.training.losses",
    "LossWeightSchedule": "nvalchemi.training.losses",
    "OptimizerConfig": "nvalchemi.training.optimizers",
    "PiecewiseWeight": "nvalchemi.training.losses",
    "ReductionContext": "nvalchemi.training.losses",
    "StressHuberLoss": "nvalchemi.training.losses",
    "StressMSELoss": "nvalchemi.training.losses",
    "TrainingStage": "nvalchemi.training._stages",
    "TrainingStrategy": "nvalchemi.training.strategy",
    "ValidationConfig": "nvalchemi.training._validation",
    "ValidationLoop": "nvalchemi.training._validation",
    "assemble_loss_targets": "nvalchemi.training.losses",
    "configure_dataloader": "nvalchemi.training.runtime",
    "configure_parallelism": "nvalchemi.training.runtime",
    "create_model_spec": "nvalchemi.training._spec",
    "create_model_spec_from_json": "nvalchemi.training._spec",
    "default_training_fn": "nvalchemi.training.strategy",
    "ensure_reiterable_validation_data": "nvalchemi.training._validation",
    "eval_configured_models": "nvalchemi.training.runtime",
    "evaluating": "nvalchemi.training.runtime",
    "freeze_unconfigured_models": "nvalchemi.training.runtime",
    "load_checkpoint": "nvalchemi.training._checkpoint",
    "loss_component_to_spec": "nvalchemi.training.losses",
    "move_to_devices": "nvalchemi.training.runtime",
    "register_type_serializer": "nvalchemi.training._spec",
    "rehome_optimizer_state": "nvalchemi.training.runtime",
    "save_checkpoint": "nvalchemi.training._checkpoint",
    "setup_optimizers": "nvalchemi.training.optimizers",
    "step_lr_schedulers": "nvalchemi.training.optimizers",
    "step_optimizers": "nvalchemi.training.optimizers",
    "unwrap_model": "nvalchemi.training.runtime",
    "zero_gradients": "nvalchemi.training.optimizers",
}

__all__ = [
    "BaseLossFunction",
    "BaseSpec",
    "CheckpointManifest",
    "CheckpointHook",
    "CheckpointValidator",
    "ComposedLossFunction",
    "ComposedLossOutput",
    "DTypePolicy",
    "ConstantWeight",
    "CosineWeight",
    "EnergyHuberLoss",
    "EnergyMAELoss",
    "EnergyMSELoss",
    "ForceHuberLoss",
    "ForceL2NormLoss",
    "ForceMSELoss",
    "DDPHook",
    "EMAHook",
    "FineTuningStrategy",
    "LinearWeight",
    "LossWeightSchedule",
    "OptimizerConfig",
    "PiecewiseWeight",
    "ReductionContext",
    "StressHuberLoss",
    "StressMSELoss",
    "LossTargetAssemblyProtocol",
    "TrainingStage",
    "TrainingStrategy",
    "BatchValidationCallback",
    "ValidationConfig",
    "ValidationLoop",
    "assemble_loss_targets",
    "configure_dataloader",
    "configure_parallelism",
    "create_model_spec",
    "create_model_spec_from_json",
    "default_training_fn",
    "ensure_reiterable_validation_data",
    "eval_configured_models",
    "evaluating",
    "freeze_unconfigured_models",
    "loss_component_to_spec",
    "load_checkpoint",
    "move_to_devices",
    "register_type_serializer",
    "rehome_optimizer_state",
    "save_checkpoint",
    "setup_optimizers",
    "step_lr_schedulers",
    "step_optimizers",
    "unwrap_model",
    "zero_gradients",
]


def __getattr__(name: str) -> object:
    return resolve_export(globals(), _EXPORTS, name)


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
