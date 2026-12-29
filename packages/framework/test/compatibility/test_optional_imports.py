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


def test_lbfgs_state_without_warp():
    """Import and allocate through the actual framework bridge in isolation."""
    run_isolated("""
        import dataclasses
        import sys
        sys.modules["warp"] = None
        import torch
        from nvalchemi.dynamics._ops import lbfgs
        from nvalchemiops.backend import resolve_backend

        selection = resolve_backend(
            "torch_reference", operation="lbfgs_prepare_state",
            device="cpu", dtype=torch.float64, features={"fixed_cell", "batch"},
        )
        state = lbfgs.lbfgs_prepare_state(7, 3, selection=selection, device="cpu")
        assert isinstance(state, lbfgs.LBFGSState)
        assert state.num_systems == 3 and state.num_dofs == 7
        from nvalchemi.dynamics.optimizers.lbfgs import _build_state, _DOF_LEVEL, _ops_state

        for counts in ([1, 4, 2], [0, 3, 0], []):
            packed = _build_state(
                torch.tensor(counts, dtype=torch.int64), 2, torch.float64,
                torch.device("cpu"), selection=selection,
            )
            groups = packed._storage.groups
            assert set(groups) == {"system", _DOF_LEVEL}
            assert groups[_DOF_LEVEL].segment_lengths.tolist() == counts
            view = _ops_state(packed)
            view.validate()
            assert (view.num_dofs, view.num_systems) == (sum(counts), len(counts))
            for f in dataclasses.fields(view):
                assert getattr(view, f.name) is packed[f.name]

        step = resolve_backend(
            "torch_reference", operation="lbfgs_step_coord", device="cpu", dtype=torch.float64
        )
        positions = torch.zeros(7, 3, dtype=torch.float64)
        idx = torch.tensor([0, 1, 1, 1, 1, 2, 2], dtype=torch.int32)
        lbfgs.lbfgs_step_coord(positions, torch.ones_like(positions), state, idx, selection=step)
        assert state.iteration.tolist() == [0, 0, 0]
        torch.testing.assert_close(positions.norm(dim=1), positions.new_full((7,), 0.2))

        for bad in (torch.tensor([-1, 2]), torch.tensor([1.5]), torch.tensor([2**32])):
            try:
                _build_state(bad, 2, torch.float64, torch.device("cpu"), selection=selection)
            except ValueError:
                pass
            else:
                raise AssertionError("invalid segment count was accepted")
        try:
            _build_state(torch.tensor([1]), 2, torch.float64, torch.device("cpu"),
                         selection=selection, cell=torch.eye(3)[None])
        except NotImplementedError:
            pass
        else:
            raise AssertionError("fixed-cell selection accepted cell state")
        assert "nvalchemiops.torch.lbfgs" not in sys.modules
        assert "nvalchemiops.dynamics.optimizers.lbfgs" not in sys.modules
        ptr = torch.tensor([0, 1], dtype=torch.int32)
        h = torch.eye(3, dtype=torch.float64)[None]
        setup = resolve_backend("torch_reference", operation="lbfgs_prepare_cell_state")
        step = resolve_backend("torch_reference", operation="lbfgs_step_coord_cell")
        chart = lbfgs.lbfgs_prepare_cell_state(ptr, h, selection=setup)
        assert isinstance(chart, lbfgs.LBFGSCellState)
        ring = lbfgs.lbfgs_prepare_state(3, 1, selection=selection, device="cpu")
        x = torch.zeros(1, 3, dtype=h.dtype)
        lbfgs.lbfgs_step_coord_cell(
            x, h, torch.ones_like(x), torch.zeros_like(h), ring, chart,
            ptr[:1], selection=step,
        )
        assert ring.iteration.item() == 0 and x.norm() > 0
        assert "nvalchemiops.torch.lbfgs" not in sys.modules
        for prepare in (lambda: lbfgs.lbfgs_prepare_state(7, 3),
                        lambda: lbfgs.lbfgs_prepare_cell_state(ptr, h)):
            try:
                prepare()
            except ModuleNotFoundError as exc:
                assert exc.name == "warp"
            else:
                raise AssertionError("Warp dependency was silently bypassed")
    """)
