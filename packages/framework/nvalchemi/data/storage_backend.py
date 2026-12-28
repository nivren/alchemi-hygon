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
from importlib import import_module

from nvalchemiops.backend import BackendSelection, resolve_backend

_selection = ContextVar(
    "storage_backend", default=resolve_backend(None, operation="storage")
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


def storage_kernel(name: str):
    selection = current_storage_backend()
    if selection.family == "warp":
        return getattr(import_module("nvalchemi.data.buffer_kernels"), name)
    from nvalchemiops.executor import load_entrypoint

    return load_entrypoint(selection, name)
