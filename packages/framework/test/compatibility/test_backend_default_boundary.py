# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Guard the no-override path against accidental reference fallback."""

from __future__ import annotations

import importlib.util

import pytest

from nvalchemi.hooks import NeighborListHook
from nvalchemi.models.base import NeighborConfig


def test_neighbor_hook_none_remains_the_legacy_warp_default() -> None:
    config = NeighborConfig(cutoff=2.0)
    if importlib.util.find_spec("warp") is None:
        with pytest.raises(ModuleNotFoundError) as exc:
            NeighborListHook(config)
        assert exc.value.name == "warp"
    else:
        assert NeighborListHook(config).backend is None
