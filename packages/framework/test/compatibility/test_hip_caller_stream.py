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

from contextlib import nullcontext
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from nvalchemi.dynamics import hip_caller_stream
from nvalchemi.dynamics.base import FusedStage, _CommunicationMixin


class Stage(_CommunicationMixin):
    device = torch.device("cuda", 1)
    device_type = "cuda"
    _stream = _wp_stream = _stream_ctx = None


class CpuStage(_CommunicationMixin):
    def __init__(self):
        self.device_type = "cpu"
        self._stream = self._wp_stream = self._stream_ctx = None


def test_hip_stream_scope(monkeypatch):
    caller, dedicated = Mock(), Mock()
    make = Mock(return_value=dedicated)
    current = Mock(return_value=caller)
    monkeypatch.setattr(torch.version, "hip", "test")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_stream", current)
    monkeypatch.setattr(torch.cuda, "Stream", make)
    monkeypatch.setattr(torch.cuda, "stream", lambda stream: nullcontext())
    stage = Stage()
    with pytest.raises(ValueError, match="abort"), hip_caller_stream():
        with hip_caller_stream(), stage:
            assert stage.torch_stream is caller
        with stage:
            assert stage.torch_stream is caller
            raise ValueError("abort")
    current.assert_called_with(stage.device)
    make.assert_not_called()
    assert stage.torch_stream is None and stage.stream is None
    with stage:
        assert stage.torch_stream is dedicated
    dedicated.wait_stream.assert_called_once_with(caller)


def test_hip_stream_scope_preserves_preset_and_active_streams(monkeypatch):
    caller, dedicated, preset = Mock(), Mock(), Mock()
    make = Mock(return_value=dedicated)
    monkeypatch.setattr(torch.version, "hip", "test")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: caller)
    monkeypatch.setattr(torch.cuda, "Stream", make)
    monkeypatch.setattr(torch.cuda, "stream", lambda stream: nullcontext())

    preset_stage = Stage()
    preset_stage._stream = preset
    with hip_caller_stream(), preset_stage:
        assert preset_stage.torch_stream is preset
    assert preset_stage.torch_stream is None
    make.assert_not_called()

    active_stage = Stage()
    with active_stage:
        assert active_stage.torch_stream is dedicated
        with hip_caller_stream():
            assert active_stage.torch_stream is dedicated
    assert active_stage.torch_stream is None
    make.assert_called_once_with(device=active_stage.device)


def test_hip_stream_scope_noop_on_cpu_and_nvidia(monkeypatch):
    caller, dedicated, wp_stream, joint_ctx = Mock(), Mock(), Mock(), Mock()
    joint_ctx.__exit__ = Mock(return_value=None)
    make = Mock(return_value=dedicated)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: caller)
    monkeypatch.setattr(torch.cuda, "Stream", make)
    monkeypatch.setattr(torch.cuda, "stream", lambda stream: nullcontext())

    monkeypatch.setattr(torch.version, "hip", "test")
    cpu_stage = CpuStage()
    with hip_caller_stream(), cpu_stage:
        assert cpu_stage.torch_stream is None and cpu_stage.stream is None
    make.assert_not_called()

    monkeypatch.setattr(torch.version, "hip", None)
    fake_warp = SimpleNamespace(stream_from_torch=Mock(return_value=wp_stream))
    monkeypatch.setitem(sys.modules, "warp", fake_warp)
    stage = Stage()
    monkeypatch.setattr(
        Stage,
        "_enter_joint_stream_context",
        staticmethod(lambda ts, ws: joint_ctx),
    )
    with hip_caller_stream(), stage:
        assert stage.torch_stream is dedicated
        assert stage.warp_stream is wp_stream
    make.assert_called_once_with(device=stage.device)
    dedicated.wait_stream.assert_called_once_with(caller)
    fake_warp.stream_from_torch.assert_called_once_with(dedicated)
    joint_ctx.__exit__.assert_called_once()
    assert stage.torch_stream is None and stage.warp_stream is None


def test_fused_stage_propagates_and_clears_caller_stream(monkeypatch):
    caller = Mock()
    make = Mock()
    monkeypatch.setattr(torch.version, "hip", "test")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: caller)
    monkeypatch.setattr(torch.cuda, "Stream", make)
    monkeypatch.setattr(torch.cuda, "stream", lambda stream: nullcontext())

    fused = object.__new__(FusedStage)
    fused.device_type = "cuda"
    fused._stream = None
    fused._wp_stream = None
    fused._stream_ctx = None
    fused.compile_step = False
    fused._compiled_step = None
    sub0, sub1 = Stage(), Stage()
    fused.sub_stages = [(0, sub0), (1, sub1)]

    with pytest.raises(RuntimeError, match="boom"), hip_caller_stream():
        with fused:
            assert fused.torch_stream is caller
            assert sub0.torch_stream is caller
            assert sub1.torch_stream is caller
            raise RuntimeError("boom")
    make.assert_not_called()
    assert fused.torch_stream is None and fused.stream is None
    assert sub0.torch_stream is None and sub1.torch_stream is None
