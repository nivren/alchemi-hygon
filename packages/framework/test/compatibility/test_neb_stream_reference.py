# SPDX-License-Identifier: Apache-2.0
"""Whole-path admission and compaction with the no-Warp NEB backend."""

from pathlib import Path

import pytest
import torch


@pytest.fixture(params=["cpu", "cuda"])
def bands(request, monkeypatch):
    if request.param == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires a visible accelerator")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[4]))
    from probes import neb_multi

    return request.param, neb_multi


def test_resident_and_arriving_state(bands):
    from nvalchemi.dynamics.mep.hooks import ClimbingImageSelectionHook

    device, probe = bands
    neb, sampler, sink = probe.stream_engine(
        device, probe.MIXED, "immediate", 31, frequency=10
    )
    engine = neb.build_engine(sampler=sampler, sinks=[sink])
    batch = engine.run(n_steps=6)
    assert batch.status.flatten().tolist() == [1] * 3 + [0] * 5
    assert batch.force_mode[3:].eq(2).sum() == 1
    stage = engine.sub_stages[0][1]
    old = stage._state.index_select(torch.tensor([1], device=device))
    fields = ("positions", "velocities", "forces", "force_mode", "status", "system_id")
    saved = {k: getattr(batch, k)[3:].clone() for k in fields}
    packed = engine.refill_check(batch, engine.exit_status)
    assert sampler.exhausted
    assert packed.group_id.flatten().tolist() == [1] * 5 + [2] * 7
    assert packed.reprime_pending.flatten().tolist() == [False] * 5 + [True] * 7
    assert sink.read().group_id.flatten().tolist() == [0] * 3
    for key, value in saved.items():
        torch.testing.assert_close(
            getattr(packed, key)[: len(value)], value, rtol=0, atol=0
        )
    fresh = stage._make_new_state(1, packed)
    for i, expected in enumerate((old, fresh)):
        actual = stage._state.index_select(torch.tensor([i], device=device))
        for key, value in expected:
            torch.testing.assert_close(actual[key], value, rtol=0, atol=0)
    engine._ensure_admission_initialized(packed)
    selector = next(
        h for h in engine.hooks if isinstance(h, ClimbingImageSelectionHook)
    )
    assert selector._initialized_graphs.flatten().tolist() == [True] * 5 + [False] * 7
    arrival, _ = probe.prepare(device, (3,))
    engine.step(packed)
    torch.testing.assert_close(packed.positions[10:], arrival.positions, rtol=0, atol=0)
    assert not packed.reprime_pending.any()
    assert packed.force_mode[5:].eq(2).sum() == 1
    for key, value in fresh:
        torch.testing.assert_close(stage._state[key][1:], value, rtol=0, atol=0)


def test_whole_path_limits(bands):
    device, probe = bands
    with pytest.raises(RuntimeError, match="exceeding max_atoms"):
        probe.stream_engine(device, probe.MIXED, None, 20)
    neb, sampler, sink = probe.stream_engine(device, probe.MIXED, None, 21)
    engine = neb.build_engine(sampler=sampler, sinks=[sink])
    batch = engine.run(n_steps=3)
    assert batch.group_id.flatten().tolist() == [1] * 5
    assert not sampler.exhausted
    assert sink.read().group_id.flatten().tolist() == [0] * 3
    batch.status[0] = engine.exit_status
    with pytest.raises(ValueError, match="complete groups"):
        engine.refill_check(batch, engine.exit_status)
    assert not sampler.exhausted
    batch.status.fill_(engine.exit_status)
    full = engine.refill_check(batch, engine.exit_status)
    assert sampler.exhausted and full.num_nodes == 21
    assert full.group_id.flatten().tolist() == [2] * 7
    assert full.system_id.flatten().tolist() == list(range(8, 15))
    engine.step(full)
    assert full.forces.any()
    full.status.fill_(engine.exit_status)
    assert engine.refill_check(full, engine.exit_status) is None
    assert engine.done and not hasattr(engine.sub_stages[0][1], "_state")
    assert sink.read().group_id.flatten().tolist() == [0] * 3 + [1] * 5 + [2] * 7


@pytest.mark.parametrize(
    ("mode", "budget"), [(None, 21), ("immediate", 31), ("after_regular", 31)]
)
def test_stream_matches_independent_paths(bands, mode, budget):
    device, probe = bands
    ids = probe.MIXED
    neb, sampler, sink = probe.stream_engine(device, ids, mode, budget)
    evaluations = []

    def capture(module, args):
        batch = args[0]
        evaluations.append((batch.group_id.flatten().clone(), batch.positions.clone()))

    neb.model.register_forward_pre_hook(capture)
    assert neb.run(sampler=sampler, sinks=[sink]) is None
    assert sampler.exhausted
    result = sink.read()
    assert result.group_layout.num_groups == len(ids)
    assert sorted(result.system_id.flatten().tolist()) == list(range(15))
    assert (result.status == (2 if mode == "after_regular" else 1)).all()
    assert result.forces.norm(dim=1).max() < 1e-5
    traces = [[] for _ in ids]
    for labels, coordinates in evaluations:
        groups, counts = labels.unique_consecutive(return_counts=True)
        sizes = []
        for group, count in zip(groups.tolist(), counts.tolist(), strict=True):
            xs, atoms = probe.BANDS[ids[group]]
            assert count == len(xs)
            sizes.append(atoms * count)
        assert sum(sizes) <= budget
        for group, frame in zip(groups.tolist(), coordinates.split(sizes), strict=True):
            traces[group].append(frame)
    offset = 0
    for index, source in enumerate(ids):
        frames = []
        solo, _ = probe.optimize(device, (source,), mode, trace=frames)
        band = result.index_select(result.group_id.flatten() == index)
        stop = offset + solo.num_graphs
        assert band.system_id.flatten().tolist() == list(range(offset, stop))
        offset = stop
        torch.testing.assert_close(
            torch.stack(traces[index]), torch.stack(frames), atol=1e-10, rtol=0
        )
        for key in (
            "positions",
            "forces",
            "energy",
            "velocities",
            "physical_forces",
            "forward_link_length",
            "force_mode",
            "status",
            "neb_fixed_node_mask",
        ):
            torch.testing.assert_close(
                getattr(band, key).to(device), getattr(solo, key), atol=1e-10, rtol=0
            )
