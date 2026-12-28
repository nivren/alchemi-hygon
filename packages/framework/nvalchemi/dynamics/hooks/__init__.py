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
"""
Dynamics hooks for observation, safety, and behavior modification.

This sub-package provides concrete hook implementations that plug into the
:class:`~nvalchemi.dynamics.base.BaseDynamics` hook system.  Every class
satisfies the :class:`~nvalchemi.hooks.Hook` protocol and can be
registered with any dynamics engine via
:meth:`~nvalchemi.dynamics.base.BaseDynamics.register_hook`.

Hooks are organized into the following modules:

.. list-table::
   :widths: 20 80

   * - :mod:`snapshot`
     - Save batch state to a :class:`~nvalchemi.dynamics.sinks.DataSink`.
   * - :mod:`logging`
     - Log scalar observables (energy, temperature, fmax, etc.).
   * - :mod:`safety`
     - Numerical safety guards (NaN detection, force clamping).
   * - :mod:`monitors`
     - Long-running diagnostic monitors (energy drift, conservation series).
   * - :mod:`freeze`
     - Freeze selected atoms by category during dynamics.
   * - :mod:`cell_align`
     - Align periodic cells to lower-triangular form for variable-cell optimization.
   * - :mod:`nvalchemi.hooks.physicsnemo_profiling`
     - PyTorch profiler trace capture through PhysicsNeMo.

All hooks implement the :class:`~nvalchemi.hooks.Hook` protocol and accept
a :class:`~nvalchemi.hooks.DynamicsContext` plus a stage enum in their
``__call__`` method.
"""

from __future__ import annotations

from nvalchemi._optional import resolve_export

_EXPORTS = {
    "AlignCellHook": "nvalchemi.dynamics.hooks.cell_align",
    "ConvergedSnapshotHook": "nvalchemi.dynamics.hooks.snapshot",
    "EnergyDriftMonitorHook": "nvalchemi.dynamics.hooks.monitors",
    "FreezeAtomsHook": "nvalchemi.dynamics.hooks.freeze",
    "LoggingHook": "nvalchemi.dynamics.hooks.logging",
    "MaxForceClampHook": "nvalchemi.dynamics.hooks.safety",
    "NaNDetectorHook": "nvalchemi.dynamics.hooks.safety",
    "PairSwapHook": "nvalchemi.dynamics.hooks.swap",
    "SnapshotHook": "nvalchemi.dynamics.hooks.snapshot",
    "StabilityMetrics": "nvalchemi.dynamics.hooks.monitors",
    "StabilityMonitor": "nvalchemi.dynamics.hooks.monitors",
    "StageTimingHook": "nvalchemi.hooks.stage_timing",
    "TorchProfilerHook": "nvalchemi.hooks.physicsnemo_profiling",
    "apply_pair_swaps": "nvalchemi.dynamics.hooks.swap",
    "even_odd_pairs": "nvalchemi.dynamics.hooks.swap",
    "kinetic_energy_per_graph": "nvalchemi.dynamics.hooks._utils",
    "nonfinite_graph_mask": "nvalchemi.dynamics.hooks.safety",
    "total_momentum": "nvalchemi.dynamics.hooks.monitors",
}

__all__ = [
    "AlignCellHook",
    "ConvergedSnapshotHook",
    "EnergyDriftMonitorHook",
    "FreezeAtomsHook",
    "LoggingHook",
    "MaxForceClampHook",
    "NaNDetectorHook",
    "PairSwapHook",
    "SnapshotHook",
    "StabilityMetrics",
    "StabilityMonitor",
    "StageTimingHook",
    "TorchProfilerHook",
    "apply_pair_swaps",
    "even_odd_pairs",
    "kinetic_energy_per_graph",
    "nonfinite_graph_mask",
    "total_momentum",
]

_REMOVED_PROFILER_HOOKS = {"ProfilerHook"}


def __getattr__(name: str) -> object:
    """Raise a targeted import error for removed profiler hook names."""
    if name in _REMOVED_PROFILER_HOOKS:
        raise ImportError(
            f"nvalchemi.dynamics.hooks.{name} was removed. "
            "Use nvalchemi.dynamics.hooks.TorchProfilerHook for PyTorch traces or nvalchemi.dynamics.hooks.StageTimingHook for per-stage timing instead."
        )
    return resolve_export(globals(), _EXPORTS, name)


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
