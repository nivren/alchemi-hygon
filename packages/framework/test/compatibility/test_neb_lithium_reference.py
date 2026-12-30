# SPDX-License-Identifier: Apache-2.0
"""Geometry and directed barriers for the MPA-0 vacancy probe."""

from pathlib import Path

import pytest
import torch


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_climbing_with_autograd_forces(device, monkeypatch):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires a visible accelerator")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[4]))
    from probes.neb_lithium import profile
    from probes.neb_single import DoubleWell, optimize

    class GradientWell(DoubleWell):
        def __init__(self):
            super().__init__()
            self.model_config = self.model_config.model_copy(
                update={
                    "autograd_inputs": frozenset({"positions"}),
                    "autograd_outputs": frozenset({"forces"}),
                }
            )

        def forward(self, batch):
            assert batch.positions.requires_grad
            energy = super().forward(batch)["energy"]
            (gradient,) = torch.autograd.grad(energy.sum(), batch.positions)
            return {"energy": energy, "forces": -gradient}

    monkeypatch.setattr("probes.neb_single.DoubleWell", GradientWell)
    band = optimize(device, climbing="after_regular", steps=240)
    assert not band.positions.requires_grad
    assert (band.status == 2).all()
    assert profile(band.energy) == pytest.approx((2, 1, 1), abs=1e-8)


def test_vacancy_interpolation(monkeypatch):
    pytest.importorskip("ase")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[4]))
    from probes.neb_lithium import endpoints, interpolate_paths, periodic_endpoint

    start, end = endpoints("cpu")
    band = interpolate_paths(start, end, 5)
    assert band.atomic_numbers.view(5, 23).tolist() == [[3, 8] + [3, 3, 8] * 7] * 5
    assert band.pbc.all()
    xyz = band.positions.view(5, 23, 3)
    torch.testing.assert_close(xyz[:, 1:], xyz[0, 1:].expand(5, -1, -1))
    shifted = periodic_endpoint(end, -end.cell[0, 0])
    diagonal = end.cell[0].sum(0)
    translated = periodic_endpoint(end, -diagonal)
    torch.testing.assert_close(translated.positions[0], end.positions[0] - diagonal)
    torch.testing.assert_close(translated.positions[1:], end.positions[1:])
    # Half the sum of the lattice vectors lands on the Li at (7/8, 7/8, 7/8).
    torch.testing.assert_close(end.positions[0] + 0.5 * diagonal, end.positions[20])
    with pytest.raises(ValueError, match="integer supercell"):
        periodic_endpoint(end, -0.5 * diagonal)
    equivalent = interpolate_paths(start, shifted, 5).positions.view_as(xyz)
    torch.testing.assert_close(equivalent[1:-1], xyz[1:-1], atol=1e-12, rtol=0)
    torch.testing.assert_close(equivalent[-1], shifted.positions)
    hop = (xyz[-1, 0] - xyz[0, 0]).norm()
    assert hop.item() == pytest.approx(2.32685, abs=1e-4)
    torch.testing.assert_close(
        xyz[:, 0].diff(dim=0), (xyz[-1, 0] - xyz[0, 0]).expand(4, -1) / 4
    )


def test_directed_barriers(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[4]))
    from probes.neb_lithium import profile

    assert profile(torch.tensor([-8.0, -7.5, -7.0, -7.25, -7.75])) == (2, 1.0, 0.75)
    with pytest.raises(ValueError):
        profile(torch.tensor([-8.0, -7.5, torch.nan, -7.25, -7.75]))
