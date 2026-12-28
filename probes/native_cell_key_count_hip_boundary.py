#!/usr/bin/env python3
"""Check single-system counts via the fused HIP key/count entry point."""

import json
import os
from pathlib import Path

import torch

from native_batch_cell_key_count_hip_boundary import _run


def main():
    if not torch.version.hip or not torch.cuda.is_available():
        raise RuntimeError("HIP Torch and a visible HCU are required")
    os.environ.setdefault(
        "NVALCHEMI_HIP_BATCH_CELL_KEY_COUNT_BUILD_DIR",
        str(Path(__file__).resolve().parents[1] / "artifacts/native-hip-batch-cell-key-count"),
    )
    device = torch.device("cuda")
    dims = torch.tensor([[137, 1, 1]], dtype=torch.int32, device=device)
    offsets = torch.zeros(1, dtype=torch.int32, device=device)
    inv = torch.eye(3, device=device).unsqueeze(0)
    pbc = torch.ones((1, 3), dtype=torch.bool, device=device)
    keys = torch.randint(137, (4099,), device=device, generator=torch.Generator(device=device).manual_seed(20260919))
    positions = torch.zeros((8198, 3), device=device)[::2]
    positions[:, 0] = (keys + 0.5) / 137
    batch = torch.zeros(4099, dtype=torch.int32, device=device)
    for label, data in (("regular", positions.contiguous()), ("empty", positions[:0]), ("strided", positions)):
        _run(data, inv, dims, pbc, batch[:len(data)], offsets, label=label)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        _run(positions, inv, dims, pbc, batch, offsets, label="caller stream")
    stream.synchronize()
    print(json.dumps(dict(atoms=len(batch), total_cells=137, empty_input=True,
                          non_contiguous_read_only_input=True, non_default_stream=True,
                          device=torch.cuda.get_device_name(), torch_hip=torch.version.hip,
                          performance_measured=False)))


if __name__ == "__main__":
    main()
