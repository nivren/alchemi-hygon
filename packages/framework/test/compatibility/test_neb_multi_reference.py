# SPDX-License-Identifier: Apache-2.0
"""Packed paths must reproduce independent FIRE2 runs."""

from pathlib import Path

import pytest
import torch


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("mode", [None, "immediate", "after_regular"])
def test_independent_bands(device, mode, monkeypatch):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires a visible accelerator")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[4]))
    from probes.neb_multi import optimize

    def solve(ids, perturb=False):
        trace = []
        path, _ = optimize(device, ids, mode, perturb=perturb, trace=trace)
        assert path.group_layout.group_ptr.tolist() == [
            5 * i for i in range(len(ids) + 1)
        ]
        assert path.status.unique().tolist() == [2 if mode == "after_regular" else 1]
        assert path.forces.norm(dim=1).max() < 1e-5
        assert path.neb_fixed_node_mask.view(-1, 2)[:, 1].all()
        assert not path.velocities[1::2].any()
        frames = torch.stack(trace).reshape(len(trace), len(ids), 5, 2, 3)
        assert torch.equal(
            frames[:, :, [0, 4]], frames[:1, :, [0, 4]].expand_as(frames[:, :, [0, 4]])
        )
        assert torch.equal(
            frames[..., 1, :], frames[:1, ..., 1, :].expand_as(frames[..., 1, :])
        )
        assert not path.forward_link_length.reshape(-1, 5)[:, 4].any()
        assert (path.forward_link_length.reshape(-1, 5)[:, :4] > 0).all()
        return path, frames

    singles = [solve((i,)) for i in (0, 1)]
    for ids, perturb in [((0, 1), False), ((1, 0), False), ((0, 1), True)]:
        path, frames = solve(ids, perturb)
        for group, source in enumerate(ids):
            if perturb and source == 1:
                continue
            solo, trajectory = singles[source]
            torch.testing.assert_close(
                frames[: len(trajectory), group], trajectory[:, 0], rtol=0, atol=1e-10
            )
            for key in (
                "positions",
                "energy",
                "forces",
                "force_mode",
                "status",
                "forward_link_length",
            ):
                actual = getattr(path, key).reshape(2, -1)[group]
                torch.testing.assert_close(
                    actual, getattr(solo, key).flatten(), atol=1e-10, rtol=0
                )
            energy = path.energy.reshape(2, 5)[group]
            peak = 1 + int(energy[1:-1].argmax())
            assert peak == (2, 1)[source]
            modes = [0, 1, 1, 1, 0]
            if mode:
                modes[peak] = 2
            assert path.force_mode.reshape(2, 5)[group].tolist() == modes
            if mode:
                barriers = energy[peak] - energy[[0, -1]]
                expected = energy.new_tensor(
                    ([1.0, 1.0], [1 - 0.6975**2, 1 - 0.69**2])[source]
                )
                torch.testing.assert_close(barriers, expected, rtol=0, atol=1e-8)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("mode", [None, "immediate", "after_regular"])
def test_mixed_bands(device, mode, monkeypatch):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires a visible accelerator")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[4]))
    from probes.neb_multi import BANDS, MIXED, optimize

    def run(ids, **options):
        frames, states = [], []
        path, steps = optimize(
            device, ids, mode, trace=frames, history=states, **options
        )
        return path, steps, torch.stack(frames), torch.stack(states)

    single = {i: run((i,)) for i in MIXED}
    terminal = 2 if mode == "after_regular" else 1
    for ids, perturb in ((MIXED, False), (MIXED[::-1], False), (MIXED, True)):
        batch, steps, frames, history = run(ids, perturb=perturb)
        if not perturb:
            assert steps == max(item[1] for item in single.values())
        assert (batch.status == terminal).all()
        assert len(frames) == steps + 1
        if mode == "after_regular" and not perturb:
            # A enters CI before B. The three-image path has already finished.
            starts = batch.group_layout.group_ptr[:-1].long()
            codes = history[:, 0, starts[[ids.index(i) for i in MIXED]]]
            assert ((codes == codes.new_tensor([2, 1, 0])).all(dim=1)).any()
        assert batch.forces.norm(dim=1).max() < 1e-5
        node_keys = (
            "positions",
            "forces",
            "velocities",
            "physical_forces",
            "neb_fixed_node_mask",
        )
        graph_keys = ("energy", "force_mode", "forward_link_length", "status")
        first = begin = 0
        for group, source in enumerate(ids):
            xs, atoms = BANDS[source]
            stop, end = first + len(xs), begin + len(xs) * atoms
            graphs, nodes = slice(first, stop), slice(begin, end)
            assert batch.group_layout.group_ptr[group] == first
            assert batch.batch_ptr[first] == begin
            assert batch.batch_ptr[stop] == end
            trajectory = frames[:, nodes].reshape(len(frames), len(xs), atoms, 3)
            for fixed in (trajectory[:, [0, -1]], trajectory[:, :, 1:]):
                assert torch.equal(fixed, fixed[:1].expand_as(fixed))
            assert batch.forward_link_length[stop - 1] == 0
            assert (batch.forward_link_length[first : stop - 1] > 0).all()
            states = history[:, 0, graphs]
            assert (states == states[:, :1]).all()
            assert (states[1:] >= states[:-1]).all()
            if mode == "after_regular":
                assert (states == 1).any()
            if not (source == 3 and perturb):
                solo, count, positions, modes = single[source]
                torch.testing.assert_close(
                    frames[: len(positions), nodes], positions, atol=1e-10, rtol=0
                )
                torch.testing.assert_close(history[: len(modes), :, graphs], modes)
                if count < steps:
                    # The other band keeps stepping. The first model call after
                    # graduation must already see the terminal status.
                    assert (states[len(positions) :] == terminal).all()
                    frozen = frames[len(positions) :, nodes]
                    torch.testing.assert_close(
                        frozen, solo.positions.expand_as(frozen), atol=1e-10, rtol=0
                    )
                for key in (*node_keys, *graph_keys):
                    span = nodes if key in node_keys else graphs
                    torch.testing.assert_close(
                        getattr(batch, key)[span],
                        getattr(solo, key),
                        atol=1e-10,
                        rtol=0,
                    )
            first, begin = stop, end

    # A global step limit leaves an early finisher frozen while the others
    # are still in the regular stage (including staged climbing).
    limited, performed, _, _ = run(MIXED, steps=10)
    assert performed == 10
    assert limited.status.flatten().tolist() == [terminal] * 3 + [0] * 12
    torch.testing.assert_close(limited.positions[:3], single[2][0].positions)
