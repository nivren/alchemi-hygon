# SPDX-License-Identifier: Apache-2.0
"""Fixed-size packed paths must reproduce independent FIRE2 runs."""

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
