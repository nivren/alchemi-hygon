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
"""Scoped storage dispatch shared by Batch and all nested level operations."""

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from importlib import import_module

import torch

from nvalchemiops.backend import BackendSelection, resolve_backend


def _default_storage_backend(hcu_version: str | None) -> BackendSelection:
    """Use the Hygon build marker even when no accelerator is visible."""
    request = "torch_reference" if hcu_version else None
    return resolve_backend(request, operation="storage")


_selection = ContextVar(
    "storage_backend",
    default=_default_storage_backend(getattr(torch.version, "__hcu_version__", None)),
)


def current_storage_backend() -> BackendSelection:
    return _selection.get()


@contextmanager
def storage_backend(backend: str | None):
    """Select storage for this context, restoring the prior selection on exit."""
    selection = resolve_backend(backend, operation="storage")
    token = _selection.set(selection)
    try:
        yield selection
    finally:
        _selection.reset(token)


@dataclass(frozen=True)
class StoragePolicy:
    """Framework work required around the selected storage kernels."""

    prefilter_segmented_put: bool
    rebase_neighbors_after_defrag: bool


_UPSTREAM = StoragePolicy(
    prefilter_segmented_put=False, rebase_neighbors_after_defrag=False
)
_REGISTERED = StoragePolicy(
    prefilter_segmented_put=True, rebase_neighbors_after_defrag=True
)


def storage_policy() -> StoragePolicy:
    return _UPSTREAM if current_storage_backend().family == "warp" else _REGISTERED


def _upstream_expand_segments(segment_ids, batch_ptr):
    # The upstream CPU path uses Torch even under the legacy selection.
    if batch_ptr.device.type == "cpu":
        from nvalchemiops.storage_reference import expand_segments

        return expand_segments(segment_ids, batch_ptr)

    from nvalchemi.data.level_storage import _expand_segments_warp

    return _expand_segments_warp(segment_ids, batch_ptr, torch.int64)


def storage_kernel(name: str):
    selection = current_storage_backend()
    if selection.family == "warp":
        if name == "expand_segments":
            return _upstream_expand_segments
        return getattr(import_module("nvalchemi.data.buffer_kernels"), name)
    from nvalchemiops.executor import load_entrypoint

    return load_entrypoint(selection, name)
