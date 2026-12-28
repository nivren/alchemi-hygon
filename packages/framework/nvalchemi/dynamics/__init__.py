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
"""Dynamics simulation framework for molecular systems."""

from __future__ import annotations

from nvalchemi._optional import resolve_export

_EXPORTS = {
    "BaseDynamics": "nvalchemi.dynamics.base",
    "ConvergenceHook": "nvalchemi.dynamics.base",
    "DataSink": "nvalchemi.dynamics.sinks",
    "DemoDynamics": "nvalchemi.dynamics.demo",
    "DistributedPipeline": "nvalchemi.dynamics.base",
    "DynamicsStage": "nvalchemi.dynamics.base",
    "DynamicsStrategy": "nvalchemi.dynamics.strategy",
    "ASECompatibleBFGS": "nvalchemi.dynamics.optimizers",
    "ASECompatibleBFGSVariableCell": "nvalchemi.dynamics.optimizers",
    "FIRE": "nvalchemi.dynamics.optimizers",
    "FIRE2": "nvalchemi.dynamics.optimizers",
    "FIRE2VariableCell": "nvalchemi.dynamics.optimizers",
    "FIREVariableCell": "nvalchemi.dynamics.optimizers",
    "FitPolicy": "nvalchemi.dynamics.structure_sampler",
    "FusedStage": "nvalchemi.dynamics.base",
    "GPUBuffer": "nvalchemi.dynamics.sinks",
    "Hook": "nvalchemi.dynamics.base",
    "HostMemory": "nvalchemi.dynamics.sinks",
    "KB_EV": "nvalchemi.dynamics._units",
    "LBFGS": "nvalchemi.dynamics.optimizers",
    "LBFGSVariableCell": "nvalchemi.dynamics.optimizers",
    "NPH": "nvalchemi.dynamics.integrators",
    "NPT": "nvalchemi.dynamics.integrators",
    "NVE": "nvalchemi.dynamics.integrators",
    "NVTLangevin": "nvalchemi.dynamics.integrators",
    "NVTNoseHoover": "nvalchemi.dynamics.integrators",
    "OrderedStructureSampler": "nvalchemi.dynamics.structure_sampler",
    "ResizableSink": "nvalchemi.dynamics.sinks",
    "SizeAwareSampler": "nvalchemi.dynamics.sampler",
    "StructureSource": "nvalchemi.dynamics.structure_sampler",
    "WithinBudget": "nvalchemi.dynamics.structure_sampler",
    "ZarrData": "nvalchemi.dynamics.sinks",
    "hooks": "nvalchemi.dynamics.hooks",
    "initialize_velocities": "nvalchemi.dynamics._ops.thermostat_utils",
    "integrators": "nvalchemi.dynamics.integrators",
    "optimizers": "nvalchemi.dynamics.optimizers",
    "hip_caller_stream": "nvalchemi.dynamics.base",
    "requires_grad_ctx": "nvalchemi.dynamics.base",
}

__all__ = [
    "ASECompatibleBFGS",
    "ASECompatibleBFGSVariableCell",

    "BaseDynamics",
    "ConvergenceHook",
    "DataSink",
    "DemoDynamics",
    "DistributedPipeline",
    "DynamicsStage",
    "DynamicsStrategy",
    "FIRE",
    "FIRE2",
    "FIRE2VariableCell",
    "FIREVariableCell",
    "FitPolicy",
    "FusedStage",
    "GPUBuffer",
    "Hook",
    "HostMemory",
    "KB_EV",
    "LBFGS",
    "LBFGSVariableCell",
    "ResizableSink",
    "NPH",
    "NPT",
    "NVE",
    "NVTLangevin",
    "NVTNoseHoover",
    "OrderedStructureSampler",
    "SizeAwareSampler",
    "StructureSource",
    "WithinBudget",
    "ZarrData",
    "hooks",
    "initialize_velocities",
    "integrators",
    "optimizers",
    "hip_caller_stream",
    "requires_grad_ctx",
]


def __getattr__(name: str) -> object:
    return resolve_export(globals(), _EXPORTS, name)


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
