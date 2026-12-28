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
"""Run with the candidate pair installed or the two package roots on PYTHONPATH."""

import subprocess
import sys
from textwrap import dedent


def run_isolated(code):
    subprocess.run([sys.executable, "-B", "-c", dedent(code)], check=True, timeout=90)


def test_public_api_without_accelerators():
    run_isolated("""
        import sys
        sys.modules.update(warp=None, physicsnemo=None)
        import torch
        import nvalchemiops
        import nvalchemiops.torch
        from nvalchemi.data import AtomicData, Batch, GroupLayout
        from nvalchemi.data.batch import Batch as DirectBatch
        from nvalchemi.dynamics import BaseDynamics, FusedStage, ConvergenceHook
        from nvalchemi.dynamics.base import FusedStage as DirectStage
        from nvalchemi.hooks import HookContext
        from nvalchemi.models.mace import MACEWrapper
        from nvalchemi.training import TrainingStage
        assert Batch is DirectBatch and FusedStage is DirectStage
        assert 'fire2_step_coord' in nvalchemiops.torch.__all__
        assert 'nvalchemi.data.buffer_kernels' not in sys.modules
        assert 'nvalchemi.hooks.physicsnemo_profiling' not in sys.modules
        assert 'nvalchemiops.torch.fire2' not in sys.modules
        assert 'torch' in sys.modules
        from importlib import import_module
        for name in ("data", "dynamics", "hooks", "dynamics.hooks", "models", "training", "training.hooks"):
            module = import_module("nvalchemi." + name)
            if name in ("dynamics", "hooks", "dynamics.hooks", "training", "training.hooks"):
                assert set(module.__all__) <= set(dir(module)), name
            for symbol in module.__all__:
                if symbol != "TorchProfilerHook":
                    getattr(module, symbol)
    """)


def test_explicit_accelerator_requests_fail():
    run_isolated("""
        import sys
        sys.modules.update(warp=None, physicsnemo=None)
        import torch
        import nvalchemiops.torch as ops
        import nvalchemi.hooks as hooks
        from nvalchemi.models.base import NeighborConfig
        import nvalchemi.distributed as distributed
        from nvalchemi.data.level_storage import _expand_segments_warp
        for package, call in (
            ("warp", lambda: hooks.NeighborListHook(NeighborConfig(cutoff=5.0))),
            ("physicsnemo", lambda: distributed.DistributedManager),
            ('warp', lambda: ops.fire2_step_coord),
            ('physicsnemo', lambda: hooks.TorchProfilerHook),
            ('warp', lambda: _expand_segments_warp(torch.tensor([0]), torch.tensor([0, 1]), torch.int64)),
        ):
            try:
                call()
            except ImportError as exc:
                assert package in str(exc).lower(), str(exc)
            else:
                raise AssertionError(package)
    """)


def test_broken_warp_installation_is_not_ignored(tmp_path):
    (tmp_path / "warp.py").write_text("import missing_warp_dependency\n")
    run_isolated(f"""
        import sys
        sys.path.insert(0, {str(tmp_path)!r})
        try:
            import nvalchemiops
        except ModuleNotFoundError as exc:
            assert exc.name == "missing_warp_dependency"
        else:
            raise AssertionError("broken Warp installation was ignored")
    """)


def test_public_batch_grouping():
    import torch
    from nvalchemi.data import AtomicData, Batch

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    batch = Batch.from_data_list(
        [
            AtomicData(
                positions=torch.ones(n, 3, device=device),
                atomic_numbers=torch.ones(n, device=device, dtype=torch.long),
            )
            for n in (1, 2, 1, 3, 2)
        ],
        device=device,
    )
    batch.set_group_layout(torch.tensor([4, 4, 1, 1, 1], device=device))
    assert batch.positions.device == batch.group_layout.device == device
    assert batch.positions.shape == (9, 3)
    assert batch.group_idx.tolist() == [0, 0, 1, 1, 1]
    assert batch.group_layout.graph_rank.tolist() == [0, 1, 0, 1, 2]
