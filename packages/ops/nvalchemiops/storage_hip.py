# SPDX-License-Identifier: Apache-2.0
"""Explicit eager HIP storage. The framework validates segment contents and fit."""

import threading
from pathlib import Path

import torch

from nvalchemiops import storage_reference
from nvalchemiops.backend import BackendUnavailableError

_extension = None
_lock = threading.Lock()
_FIELDS = (torch.bool, torch.int32, torch.int64, torch.float32, torch.float64)


def _native():
    global _extension
    with _lock:
        if _extension is None:
            from nvalchemiops._hip_extension_loader import load_hip_extension

            _extension = load_hip_extension(
                source_root=Path(__file__).with_name("_native"),
                extension_name="nvalchemi_storage_hip",
                source_names=("storage.cpp", "storage.cu"),
                build_env_var="NVALCHEMI_HIP_STORAGE_BUILD_DIR",
                verbose_env_var="NVALCHEMI_HIP_STORAGE_VERBOSE",
            )
    return _extension


def _check(*args):
    device = args[0].device
    if (
        device.type != "cuda"
        or not torch.version.hip
        or not getattr(torch.version, "__hcu_version__", None)
    ):
        raise BackendUnavailableError("HIP storage requires a Hygon HIP tensor")
    if torch.cuda.get_device_properties(device).gcnArchName.split(":")[0] != "gfx936":
        raise BackendUnavailableError("HIP storage requires a qualified gfx936 device")
    for field in args:
        if field.device != device or field.dtype not in _FIELDS or field.ndim == 0:
            raise ValueError(
                "storage expects registered, non-scalar fields on one HIP device"
            )
        if field.requires_grad:
            raise BackendUnavailableError("HIP storage supports forward-only fields")


def _pointer(ptr, size):
    if ptr.dtype != torch.int32 or ptr.ndim != 1 or ptr.numel() < size + 1:
        raise ValueError("storage requires an int32 boundary for every segment")
    return ptr.contiguous()


def _mask(values):
    if values.ndim != 1 or values.dtype != torch.bool:
        raise ValueError("expected a one-dimensional bool mask")


def _ranks(mask):
    return mask.cumsum(0, dtype=torch.int32)


def _total(prefix):
    return prefix[-1:] if len(prefix) else prefix.new_zeros(1)


@torch.library.custom_op(
    "nvalchemiops::_storage_copy_hip", mutates_args=("dest", "dest_ptr")
)
def _copy(
    source: torch.Tensor,
    ptr: torch.Tensor,
    ranks: torch.Tensor,
    ends: torch.Tensor,
    dest: torch.Tensor,
    dest_ptr: torch.Tensor,
    count: int,
    compact: bool,
) -> None:
    _native().copy_segments(source, ptr, ranks, ends, dest, dest_ptr, count, compact)


@torch.library.custom_op("nvalchemiops::_storage_expand_hip", mutates_args=("rows",))
def _expand(
    ptr: torch.Tensor, ids: torch.Tensor, ends: torch.Tensor, rows: torch.Tensor
) -> None:
    _native().expand_rows(ptr, ids, ends, rows)


@torch.library.custom_op("nvalchemiops::_storage_shift_hip", mutates_args=("edges",))
def _shift(
    edges: torch.Tensor,
    src: torch.Tensor,
    atoms: torch.Tensor,
    dst: torch.Tensor,
    dst_atoms: torch.Tensor,
    ranks: torch.Tensor,
    count: int,
) -> None:
    _native().shift_edges(edges, src, atoms, dst, dst_atoms, ranks, count)


@_copy.register_fake
@_expand.register_fake
@_shift.register_fake
def _fake(*args, **kwargs):
    # Mutation-only leaves. Dynamic allocation and admission are eager-only.
    return None


def expand_segments(segment_ids, batch_ptr):
    _check(segment_ids, batch_ptr)
    ptr = _pointer(batch_ptr, 0)
    if segment_ids.ndim != 1 or segment_ids.dtype not in (torch.int32, torch.int64):
        raise ValueError("expected one-dimensional int32 or int64 segment IDs")
    ids = segment_ids.long().contiguous()
    starts = ptr.index_select(0, ids)
    lengths = ptr.index_select(0, ids + 1) - starts
    ends = lengths.cumsum(0, dtype=torch.int64)
    total = int(ends[-1].item()) if len(ids) else 0
    if total < 0 or total > torch.iinfo(torch.int32).max:
        raise OverflowError(f"Selected element count {total} outside the int32 range")
    rows = ids.new_empty(total)
    _expand(ptr, ids, ends, rows)
    return rows


def _plan(ptr, mask):
    lengths = torch.diff(ptr[: len(mask) + 1])
    ends = torch.where(mask, lengths, 0).cumsum(0, dtype=torch.int32)
    return _ranks(mask), ends


def put_masked_segmented(source, ptr, mask, dest, dest_ptr, count, copied):
    _check(source, ptr, mask, dest, dest_ptr, copied)
    _mask(mask)
    if (
        count < 0
        or count >= len(dest_ptr)
        or copied.shape != mask.shape
        or copied.dtype != mask.dtype
    ):
        raise ValueError("invalid destination count or copy mask")
    if source.shape[1:] != dest.shape[1:] or source.dtype != dest.dtype:
        raise ValueError("segmented fields must match")
    src_ptr = _pointer(ptr, len(mask))
    dst_ptr = _pointer(dest_ptr, count)
    if (
        source.numel()
        and source.untyped_storage().data_ptr() == dest.untyped_storage().data_ptr()
    ):
        raise ValueError("segmented append requires distinct payload buffers")
    if src_ptr.untyped_storage().data_ptr() == dst_ptr.untyped_storage().data_ptr():
        raise ValueError("segmented append requires distinct pointer buffers")
    ranks, ends = _plan(src_ptr, mask)
    out = dest.contiguous()
    _copy(source.contiguous(), src_ptr, ranks, ends, out, dst_ptr, count, False)
    if out is not dest:
        dest.copy_(out)
    if dst_ptr is not dest_ptr:
        dest_ptr.copy_(dst_ptr)
    copied.copy_(mask)
    return _total(ranks) + count


def defrag_segmented(source, ptr, copied):
    _check(source, ptr, copied)
    _mask(copied)
    bounds = _pointer(ptr, len(copied))
    ranks, ends = _plan(bounds, ~copied)
    packed = torch.zeros_like(source, memory_format=torch.contiguous_format)
    new_ptr = torch.empty_like(bounds)
    new_ptr[:1].zero_()
    _copy(source.contiguous(), bounds, ranks, ends, packed, new_ptr, 0, True)
    if len(ptr) > len(copied) + 1:
        new_ptr[len(copied) + 1 :].copy_(_total(ends))
    source.copy_(packed)
    ptr.copy_(new_ptr)
    return _total(ranks)


def shift_put_segments(
    dest, src_edges, src_atoms, dst_edges, dst_atoms, copied, count, num_source_rows
):
    _check(dest, src_edges, src_atoms, dst_edges, dst_atoms, copied)
    _mask(copied)
    if count < 0 or dest.dtype not in (torch.int32, torch.int64):
        raise ValueError(
            "expected integer edge indices and nonnegative destination offset"
        )
    out = dest.contiguous()
    _shift(
        out,
        _pointer(src_edges, len(copied)),
        _pointer(src_atoms, len(copied)),
        _pointer(dst_edges, count),
        _pointer(dst_atoms, count),
        _ranks(copied),
        count,
    )
    if out is not dest:
        dest.copy_(out)


# System-level fields are small in the measured workload. Keep the device
# tensor implementations as declared components of this explicit executor.
def compute_put_fit_mask_per_system(mask, occupied, fit):
    _check(mask, occupied, fit)
    storage_reference.compute_put_fit_mask_per_system(mask, occupied, fit)


def put_masked_per_system(source, mask, dest, occupied, copied):
    _check(source, mask, dest, occupied, copied)
    storage_reference.put_masked_per_system(source, mask, dest, occupied, copied)


def defrag_per_system(source, copied):
    _check(source, copied)
    storage_reference.defrag_per_system(source, copied)
