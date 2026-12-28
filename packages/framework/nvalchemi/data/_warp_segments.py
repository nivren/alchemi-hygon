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
"""Warp-only segment expansion kernels from level_storage."""

from __future__ import annotations

from typing import Any

import torch
import warp as wp

wp.config.quiet = True
wp.init()


@wp.kernel(enable_backward=False)
def _expand_segments_kernel(
    starts: wp.array(dtype=Any),
    lengths: wp.array(dtype=Any),
    offsets: wp.array(dtype=Any),
    output: wp.array(dtype=Any),
) -> None:
    """Write ``range(starts[tid], starts[tid]+lengths[tid])`` at ``offsets[tid]``.

    Parameters
    ----------
    starts : wp.array
        Per-segment start element index.
    lengths : wp.array
        Per-segment element count.
    offsets : wp.array
        Per-segment write offset into *output*.
    output : wp.array
        Pre-allocated 1-D buffer receiving the expanded element indices.
    """
    tid = wp.tid()
    s = starts[tid]
    n = lengths[tid]
    o = offsets[tid]
    for _i in range(wp.int32(n)):
        i = type(s)(_i)
        output[o + i] = s + i


_WP_INT_TYPES = [wp.int32, wp.int64]

_expand_segments_overloads: dict[type, Any] = {}
for _wp_t in _WP_INT_TYPES:
    _expand_segments_overloads[_wp_t] = wp.overload(
        _expand_segments_kernel,
        [
            wp.array(dtype=_wp_t),
            wp.array(dtype=_wp_t),
            wp.array(dtype=_wp_t),
            wp.array(dtype=_wp_t),
        ],
    )

_TORCH_TO_WP: dict[torch.dtype, type] = {
    torch.int32: wp.int32,
    torch.int64: wp.int64,
}
