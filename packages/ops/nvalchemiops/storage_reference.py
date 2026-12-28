# SPDX-FileCopyrightText: Copyright (c) 2025 - 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
"""Device-local storage operations. The framework validates fields and capacities."""

import torch


def compute_put_fit_mask_per_system(mask, occupied, fit):
    fit.copy_(mask & (mask.cumsum(0) <= (~occupied).sum()))


def put_masked_per_system(source, mask, dest, occupied, copied):
    compute_put_fit_mask_per_system(mask, occupied, copied)
    selected = copied.nonzero().flatten()
    slots = (~occupied).nonzero().flatten()[: selected.numel()]
    dest.index_copy_(0, slots, source.index_select(0, selected))
    occupied.index_fill_(0, slots, True)


def defrag_per_system(source, copied):
    kept = source.index_select(0, (~copied).nonzero().flatten())
    source[: len(kept)].copy_(kept)
    source[len(kept) :].zero_()
    copied.copy_(torch.arange(len(copied), device=copied.device) >= len(kept))


def _segment_rows(ptr, selected, *, check_total=False):
    starts = ptr[selected].long()
    lengths = ptr[selected + 1] - starts
    ends = lengths.cumsum(0)
    offsets = starts - (ends - lengths)
    total = None
    if check_total:
        # A selection can repeat segments even when the source fits int32.
        total = int(ends[-1].item()) if ends.numel() else 0
        if total < 0 or total > torch.iinfo(torch.int32).max:
            raise OverflowError(
                f"Selected element count {total} is outside the supported int32 range"
            )
    rows = torch.repeat_interleave(offsets, lengths, output_size=total)
    rows += torch.arange(rows.numel(), device=rows.device)
    return rows, ends


def expand_segments(segment_ids, batch_ptr):
    """Expand normalized segment IDs in order, including repeated selections."""
    rows, _ = _segment_rows(batch_ptr, segment_ids, check_total=True)
    return rows


def _gather_segments(source, ptr, selected):
    rows, ends = _segment_rows(ptr, selected)
    return source.index_select(0, rows), ends


def put_masked_segmented(source, ptr, mask, dest, dest_ptr, count, copied):
    """Append an already capacity-checked mask, which may alias copied."""
    selected = mask.nonzero().flatten()
    values, ends = _gather_segments(source, ptr, selected)
    base = dest_ptr[count].long()
    slots = base + torch.arange(len(values), device=dest.device)
    dest.index_copy_(0, slots, values)
    new_count = count + len(selected)
    dest_ptr[count + 1 : new_count + 1].copy_(base + ends)
    copied.copy_(mask)
    return dest_ptr.new_full((1,), new_count)


def defrag_segmented(source, ptr, copied):
    selected = (~copied).nonzero().flatten()
    values, ends = _gather_segments(source, ptr, selected)
    source[: len(values)].copy_(values)
    source[len(values) :].zero_()
    ptr[1 : len(selected) + 1].copy_(ends)
    ptr[len(selected) + 1 :].fill_(len(values))
    return ptr.new_full((1,), len(selected))


def shift_put_segments(
    dest, src_edges, src_atoms, dst_edges, dst_atoms, copied, count, num_source_rows
):
    """Translate global atom indices from the source to the destination."""
    selected = copied.nonzero().flatten()
    shifts = dst_atoms[count : count + len(selected)] - src_atoms[selected]
    sizes = src_edges[selected + 1] - src_edges[selected]
    offsets = torch.repeat_interleave(shifts, sizes.long())
    rows = dst_edges[count].long() + torch.arange(len(offsets), device=dest.device)
    dest[rows] += offsets.reshape((-1,) + (1,) * (dest.ndim - 1))
