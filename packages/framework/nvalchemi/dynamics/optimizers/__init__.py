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
"""Geometry optimizers: FIRE, FIRE2 and L-BFGS (fixed-cell and variable-cell)."""

from nvalchemi.dynamics.optimizers.fire import FIRE, FIREVariableCell
from nvalchemi.dynamics.optimizers.fire2 import FIRE2, FIRE2VariableCell
from nvalchemi.dynamics.optimizers.bfgs_ase import ASECompatibleBFGS
from nvalchemi.dynamics.optimizers.bfgs_ase_cell import ASECompatibleBFGSVariableCell
from nvalchemi._optional import resolve_export


def __getattr__(name):
    return resolve_export(globals(), {key: "nvalchemi.dynamics.optimizers.lbfgs" for key in ("LBFGS", "LBFGSVariableCell")}, name)

__all__ = [
    "ASECompatibleBFGS",
    "ASECompatibleBFGSVariableCell",

    "FIRE",
    "FIREVariableCell",
    "FIRE2",
    "FIRE2VariableCell",
    "LBFGS",
    "LBFGSVariableCell",
]
