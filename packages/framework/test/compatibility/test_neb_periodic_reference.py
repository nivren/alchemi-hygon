# SPDX-License-Identifier: Apache-2.0
"""Cross-boundary IDPP and constrained climbing-image NEB."""

from pathlib import Path

import pytest
import torch


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_periodic_band(device, monkeypatch):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires a visible accelerator")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[4]))
    from probes.neb_periodic import run_band, validate

    trace = []
    linear, initial, final = run_band(device, trace=trace)
    validate((linear, initial, final), trace)
    x = linear.positions.new_tensor([7, 7.5, 8, 8.5, 1])
    torch.testing.assert_close(linear.positions[::2, 0], x)
    torch.testing.assert_close(linear.positions[::2, 1], torch.ones_like(x))
    torch.testing.assert_close(initial.idpp_target_distances, x.new_full((5,), 2**0.5))
    assert initial.positions[4, 1] > 1.4
    assert "idpp_target_distances" not in final
    assert final.force_mode.flatten().tolist() == [0, 1, 2, 1, 0]
    torch.testing.assert_close(final.positions, linear.positions, atol=2e-5, rtol=0)
    torch.testing.assert_close(
        final.energy.flatten(),
        x.new_tensor([0, 0.5625, 1, 0.5625, 0]),
        atol=2e-5,
        rtol=0,
    )
    torch.testing.assert_close(
        final.forward_link_length.flatten()[:4],
        x.new_full((4,), 0.5),
        atol=2e-5,
        rtol=0,
    )
