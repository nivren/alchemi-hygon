# SPDX-License-Identifier: Apache-2.0
"""CPU negative checks for the fixed 64-crystal S7 gate."""
from copy import deepcopy

import pytest

from probes.upstream_s7_relaxation import check_history, check_pair


def fixture():
    return {
        "control": True,
        "status_history": [{"step": i, "active": 0 if i % 10 == 9 else 8} for i in range(80)],
        "source_history": [list(range(i // 10 * 8, i // 10 * 8 + 8)) for i in range(80)],
    }


@pytest.mark.parametrize("change", ["missing", "active", "order", "duplicate", "refill"])
def test_invalid_history(change):
    result = fixture()
    check_history(result)
    if change == "missing":
        result["status_history"].pop()
    elif change == "active":
        result["status_history"][9]["active"] = 8
    elif change == "order":
        result["status_history"][3]["step"] = 2
    elif change == "duplicate":
        result["source_history"][2][1] = 0
    else:
        result["source_history"][10] = result["source_history"][0]
    with pytest.raises(ValueError):
        check_history(result)


@pytest.mark.parametrize("field", ["model_sha256", "run_config", "neighbor_backend_selection",
                                   "source_history", "status_history", "inputs_sha256"])
def test_pair_rejects_mismatch(field):
    baseline = fixture()
    for key in ("model_sha256", "run_config", "inputs_sha256", "neighbor_backend_selection",
                "device", "gpu_arch", "torch_version", "hip_version", "inference_backend",
                "neighbor_backend", "neighbor_method", "stages"):
        baseline[key] = "same"
    candidate = deepcopy(baseline)
    candidate["control"] = False
    check_pair(baseline, candidate)
    candidate[field] = "changed"
    with pytest.raises(ValueError, match=field):
        check_pair(baseline, candidate)
