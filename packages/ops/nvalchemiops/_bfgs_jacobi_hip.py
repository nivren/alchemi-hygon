# SPDX-FileCopyrightText: Copyright (c) 2026 alchemi-hygon contributors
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
"""Private FP64 Jacobi custom op and bounded per-device group scheduling."""

from __future__ import annotations

import atexit
import threading
from typing import TYPE_CHECKING
from pathlib import Path
from types import ModuleType

import torch

from nvalchemiops._bfgs_eigh_hip import _check_runtime
from nvalchemiops.backend import BackendUnavailableError
from nvalchemiops.bfgs_ase import BFGSNumericalError

if TYPE_CHECKING:
    from nvalchemiops.torch._bfgs_jacobi_scheduler import _GroupScheduler

__all__: list[str] = []

_EXTENSION: ModuleType | None = None
_EXTENSION_LOCK = threading.Lock()
_SCHEDULERS: dict[torch.device, _GroupScheduler] = {}
_SCHEDULERS_LOCK = threading.Lock()


def _load_extension(device: torch.device) -> ModuleType:
    """Load before worker creation; admit only the qualified build/architecture."""
    global _EXTENSION
    _check_runtime()
    with torch.cuda.device(device):
        arch = torch.cuda.get_device_properties(device).gcnArchName.split(":")[0]
        if arch != "gfx936":
            raise BackendUnavailableError(
                "HIP BFGS Jacobi requires qualified gfx936; requalification required"
            )
        with _EXTENSION_LOCK:
            if _EXTENSION is None:
                from nvalchemiops._hip_extension_loader import load_hip_extension

                _EXTENSION = load_hip_extension(
                    source_root=Path(__file__).with_name("_native"),
                    extension_name="nvalchemi_bfgs_jacobi_hip",
                    source_names=("bfgs_jacobi.cpp", "bfgs_jacobi.cu"),
                    build_env_var="NVALCHEMI_HIP_BFGS_JACOBI_BUILD_DIR",
                    verbose_env_var="NVALCHEMI_HIP_BFGS_JACOBI_VERBOSE",
                )
    return _EXTENSION


def _validate(a: torch.Tensor, UPLO: str, max_sweeps: int) -> None:
    """Validate native representation limits without loading or device copies."""
    if not isinstance(a, torch.Tensor):
        raise ValueError("BFGS Jacobi requires Tensor input")
    if a.layout != torch.strided or not a.is_contiguous():
        raise ValueError("BFGS Jacobi requires contiguous strided input")
    if a.ndim not in (2, 3) or a.shape[-2] != a.shape[-1] or a.numel() == 0:
        raise ValueError("BFGS Jacobi requires nonempty [n,n] or [B,n,n]")
    if a.dtype != torch.float64:
        raise ValueError("BFGS Jacobi requires float64")
    if a.requires_grad:
        raise ValueError("BFGS Jacobi is forward-only; requires_grad unsupported")
    if a.device.type != "cuda":
        raise BackendUnavailableError("BFGS Jacobi requires a HIP device")
    if UPLO != "L":
        raise ValueError("BFGS Jacobi supports only LOWER (UPLO='L')")
    if (
        isinstance(max_sweeps, bool)
        or not isinstance(max_sweeps, int)
        or not 1 <= max_sweeps <= 100
        or a.shape[-1] >= 2**31 - 1
        or a.numel() > 2**63 - 1
    ):
        raise ValueError(
            "BFGS Jacobi unrepresentable size or sweep limit outside 1..100"
        )


@torch.library.custom_op("nvalchemiops::_bfgs_jacobi_hip", mutates_args=())
def _jacobi_eigh(
    a: torch.Tensor, max_sweeps: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return checked, independent device outputs; control transfers are scalar."""
    _validate(a, "L", max_sweeps)
    if not bool(torch.isfinite(torch.tril(a)).all()):
        raise BFGSNumericalError("BFGS Jacobi LOWER input contains non-finite entries")
    w, v, info, residual, sweeps = _load_extension(a.device).eigh(a, max_sweeps)
    if bool((info != 0).any()):
        raise BFGSNumericalError(
            f"BFGS Jacobi failed/non-converged, info={info.tolist()}; state unchanged"
        )
    if not bool(
        torch.isfinite(w).all()
        & torch.isfinite(v).all()
        & torch.isfinite(residual).all()
    ):
        raise BFGSNumericalError(
            "BFGS Jacobi returned non-finite outputs; state unchanged"
        )
    return w, v, info, residual, sweeps


@_jacobi_eigh.register_fake
def _fake_jacobi(
    a: torch.Tensor, max_sweeps: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Declare independent output metadata without touching runtime or native code."""
    _validate(a, "L", max_sweeps)
    count = 1 if a.ndim == 2 else a.shape[0]
    return (
        a.new_empty(a.shape[:-1]),
        a.new_empty(a.shape),
        a.new_empty((count,), dtype=torch.int32),
        a.new_empty((count,)),
        a.new_empty((count,), dtype=torch.int32),
    )


def _eigh(a: torch.Tensor, UPLO: str = "L") -> tuple[torch.Tensor, torch.Tensor]:
    """Solve on the caller's current stream with ASE-compatible fixed settings."""
    _validate(a, UPLO, 100)
    return _jacobi_eigh(a, 100)[:2]


def _grouped_eigh(
    inputs: list[torch.Tensor],
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Use direct batched solve for one width; cache two workers for multiple widths."""
    if not inputs:
        raise ValueError("BFGS Jacobi requires nonempty group list")
    for a in inputs:
        _validate(a, "L", 100)
    device = inputs[0].device
    if any(a.device != device for a in inputs):
        raise ValueError("all BFGS Jacobi groups must use one device")
    if len(inputs) == 1:
        return [_eigh(inputs[0])]
    with _SCHEDULERS_LOCK:
        scheduler = _SCHEDULERS.get(device)
        if scheduler is None:
            from nvalchemiops.torch._bfgs_jacobi_scheduler import _GroupScheduler

            scheduler = _GroupScheduler(device)
            _SCHEDULERS[device] = scheduler
    return [value[:2] for value in scheduler.solve(inputs)]


def _close_schedulers() -> None:
    """Release cached workers explicitly or at process exit; allow later recreation."""
    with _SCHEDULERS_LOCK:
        for scheduler in _SCHEDULERS.values():
            scheduler.close()
        _SCHEDULERS.clear()


atexit.register(_close_schedulers)
