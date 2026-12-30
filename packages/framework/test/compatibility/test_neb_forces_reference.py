# SPDX-License-Identifier: Apache-2.0
"""S10.1 analytic checks for improved-tangent NEB."""

from pathlib import Path

import pytest
import torch
from nvalchemiops.neb_reference import neb_forces

from nvalchemi.dynamics.mep.neb_ops.modes import CLIMBING_NEB, ENDPOINT, REGULAR_NEB


@pytest.fixture(params=["cpu", "cuda"])
def device(request):
    if request.param == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires a visible accelerator")
    return request.param


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("climbing", [False, True])
def test_image_wide_projection(device, dtype, climbing):
    # Link lengths 5 and 10. A single 6D unit tangent has components 0.6, 0.8.
    links = torch.tensor(
        [[[3, 0, 0], [0, 4, 0]], [[6, 0, 0], [0, 8, 0]]], dtype=dtype, device=device
    )
    force = links.new_full((3, 2, 3), 1)
    force[1, 1, 1] = 3
    energy = links.new_tensor([0, 1, 2])
    mode = CLIMBING_NEB if climbing else REGULAR_NEB
    modes = energy.new_tensor([ENDPOINT, mode, ENDPOINT], dtype=torch.int32)
    springs = energy.new_tensor([2, 1.5])
    args = links, force, energy, springs, modes
    saved = [x.clone() for x in args]
    out, lengths = neb_forces(*args)
    expected = force.clone()
    # F.t = 3, k+ l+ - k- l- = 5
    expected[1, 0, 0] += (-6 if climbing else 2) * 0.6
    expected[1, 1, 1] += (-6 if climbing else 2) * 0.8
    torch.testing.assert_close(out, expected)
    torch.testing.assert_close(lengths, energy.new_tensor([5, 10]))
    for actual, before in zip(args, saved, strict=True):
        assert torch.equal(actual, before)


@pytest.mark.parametrize(
    ("energy", "tangent"),
    [
        ([0, 1, 2], [0.0, 1.0]),
        ([2, 1, 0], [1.0, 0.0]),
        ([0, 3, 2], [1.0, 3.0]),
        ([2, 3, 0], [3.0, 1.0]),
        ([1, 1, 1], [0.0, 1.0]),
    ],
)
def test_improved_tangent(energy, tangent):
    e = torch.tensor(energy, dtype=torch.float64)
    d = torch.eye(3, dtype=e.dtype)[:2, None, :]
    force = e.new_zeros((3, 1, 3))
    force[1, 0, 0] = 1
    out, _ = neb_forces(d, force, e, e.new_ones(2), torch.tensor([0, 1, 0]))
    t = e.new_tensor([*tangent, 0])
    torch.testing.assert_close(out[1, 0], force[1, 0] - t * t[0] / t.square().sum())


def test_degenerate_and_invalid():
    e = torch.ones(3)
    d = torch.zeros(2, 1, 3)
    force = torch.ones(3, 1, 3)
    modes = torch.tensor([0, 2, 0])
    out, _ = neb_forces(d, force, e, e[:2], modes)
    assert not out[1].any()
    d[:, 0, 0] = torch.tensor([1.0, -2.0])
    out, _ = neb_forces(d, force, e, e[:2], modes)
    torch.testing.assert_close(out[1, 0], torch.tensor([-1.0, 1.0, 1.0]))
    with pytest.raises(ValueError, match="shape"):
        neb_forces(d, force, e, e, modes)
    with pytest.raises(ValueError, match="mode"):
        neb_forces(d, force, e, e[:2], modes + 1)
    with pytest.raises(ValueError, match="gradient"):
        neb_forces(d, force.requires_grad_(), e, e[:2], modes)


@pytest.mark.parametrize("climbing", [None, "immediate", "after_regular"])
def test_single_path_fire2(device, climbing, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[4]))
    from probes.neb_single import optimize

    path = optimize(device, climbing=climbing, steps=240)
    target = path.positions.new_zeros((5, 3))
    target[:, 0] = target.new_tensor([-1, -0.5, 0, 0.5, 1])
    assert torch.equal(path.positions[[0, -1]], target[[0, -1]])
    assert path.status.unique().tolist() == [2 if climbing == "after_regular" else 1]
    assert path.forces.norm(dim=1).max() <= 1e-5
    assert path.forward_link_length[-1] == 0
    if climbing:
        torch.testing.assert_close(path.positions, target, atol=1e-5, rtol=0)
        torch.testing.assert_close(
            path.energy.max(), target.new_tensor(1.0), atol=1e-8, rtol=0
        )
        assert path.force_mode.tolist() == [0, 1, 2, 1, 0]
    else:
        assert path.force_mode.tolist() == [0, 1, 1, 1, 0]


def test_periodic_links_and_path_boundaries():
    from types import SimpleNamespace

    from nvalchemi.dynamics.mep._geometry import prepare_mic
    from nvalchemi.dynamics.mep.neb_ops.reference import reference_neb_forces

    cell = torch.eye(3)[None] * 10
    mic = prepare_mic(cell, torch.tensor([[True, False, False]]))
    path = SimpleNamespace(
        positions=torch.tensor([[9.0, 0.0, 0.0], [0.0, 0.0, 0.0], [2.0, 0.0, 0.0]]),
        num_graphs=3,
        batch_ptr=torch.arange(4),
        group_layout=SimpleNamespace(group_ptr=torch.tensor([0, 3])),
        energy=torch.zeros(3, 1),
        force_mode=torch.tensor([0, 1, 0], dtype=torch.int32),
        physical_forces=torch.tensor(
            [[1.0, 1.0, 1.0], [2.0, 1.0, 1.0], [1.0, 1.0, 1.0]]
        ),
    )
    options = dict(
        spring_constants=torch.ones(2),
        path_energy_ref=torch.zeros(1),
        path_energy_max=torch.zeros(1),
        mic=mic,
    )
    out, length = reference_neb_forces(path, **options)
    torch.testing.assert_close(length, torch.tensor([1.0, 2.0]))
    torch.testing.assert_close(out, torch.ones_like(path.positions))
    # Same links, different cell. There must be no spring between images 2 and 3.
    path.num_graphs = 6
    path.group_layout.group_ptr = torch.tensor([0, 3, 6])
    path.batch_ptr = torch.arange(7)
    for key in ("positions", "energy", "physical_forces", "force_mode"):
        value = getattr(path, key)
        setattr(path, key, torch.cat((value, value)))
    path.positions[3, 0] = 13
    options.update(
        mic=prepare_mic(
            torch.cat((cell, 1.5 * cell)), torch.tensor([[True, False, False]] * 2)
        ),
        spring_constants=torch.tensor([1.0, 1.0, 2.0, 3.0]),
        path_energy_ref=torch.zeros(2),
        path_energy_max=torch.zeros(2),
    )
    out, length = reference_neb_forces(path, **options)
    torch.testing.assert_close(length, torch.tensor([1.0, 2.0, 2.0, 2.0]))
    expected = torch.ones_like(path.positions)
    expected[4, 0] = 2
    torch.testing.assert_close(out, expected)


@pytest.mark.parametrize("images, atoms", [(4, 1), (3, 2), (4, 2)])
def test_mixed_spring_offsets(images, atoms):
    """Only the image count affects the number of spring constants."""
    from types import SimpleNamespace

    from nvalchemi.dynamics.mep.neb_ops.reference import reference_neb_forces

    # The moving atom has unit forward links in both bands. All additional
    # atoms are stationary. Tension is just the within-band spring difference.
    n = 3 + images
    x = torch.zeros(images, atoms)
    x[:, 0] = torch.arange(images)
    xyz = torch.zeros(3 + images * atoms, 3)
    xyz[:3, 0] = torch.arange(3)
    xyz[3:, 0] = x.flatten() + 100
    batch = SimpleNamespace(
        group_layout=SimpleNamespace(group_ptr=torch.tensor([0, 3, n])),
        batch_ptr=torch.cat((torch.arange(3), 3 + atoms * torch.arange(images + 1))),
        positions=xyz,
        physical_forces=torch.zeros_like(xyz),
        energy=torch.arange(n, dtype=xyz.dtype),
        force_mode=torch.tensor([0, 1, 0, 0] + [1] * (images - 2) + [0]),
    )
    projected, lengths = reference_neb_forces(
        batch,
        spring_constants=torch.tensor([1.0, 3.0, 11.0, 15.0, 23.0])[: n - 2],
        path_energy_ref=torch.zeros(2),
        path_energy_max=torch.zeros(2),
        mic=None,
    )
    expected = torch.zeros_like(xyz)
    expected[1, 0] = 2
    expected[3 + atoms, 0] = 4
    if images == 4:
        expected[3 + 2 * atoms, 0] = 8
    torch.testing.assert_close(projected, expected)
    torch.testing.assert_close(lengths, torch.ones(n - 2))


def test_strategy_backend_and_limits(monkeypatch):
    from nvalchemi.dynamics.mep import NEB
    from nvalchemi.dynamics.mep.hooks import NEBForceHook
    from nvalchemi.dynamics.mep.neb_ops.reference import reference_neb_forces
    from nvalchemi.dynamics.sampler import SizeAwareSampler

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[4]))
    from probes.neb_multi import PreparedBands
    from probes.neb_single import DoubleWell

    model = DoubleWell()
    strategy = NEB(
        model=model, backend="torch_reference", optimizer_kwargs={"device_type": "cpu"}
    )
    restored = NEB.from_spec_dict(strategy.to_spec_dict(), model=model)
    assert restored.backend == "torch_reference"
    engine = restored.build_engine()
    force = next(h for h in engine.hooks if isinstance(h, NEBForceHook))
    assert force.method is reference_neb_forces
    assert force.energy_stats_hook.backend == "torch_reference"
    with pytest.raises(ValueError, match="eager"):
        NEB(model=model, backend="torch_reference", compile=True).build_engine()
    with pytest.raises(ValueError, match="by_group"):
        strategy.build_engine(
            sampler=SizeAwareSampler(PreparedBands("cpu", (2,)), max_batch_size=1)
        )
    with pytest.raises(ValueError, match="improved_tangent"):
        NEB(model=model, backend="torch_reference", method="unknown").build_engine()
    with pytest.raises(ValueError, match="backend"):
        NEB(model=model, backend="auto")


def test_cancellation_and_input_contract():
    energy = torch.tensor([0.0, 1.0, 0.0])
    links = torch.tensor([[[1.0, 0.0, 0.0]], [[-1.0, 1.0e-7, 0.0]]])
    physical = torch.ones(3, 1, 3)
    modes = torch.tensor([0, 1, 0])
    out, _ = neb_forces(links, physical, energy, energy.new_ones(2), modes)
    torch.testing.assert_close(out[1, 0], torch.tensor([0.0, 1.0, 1.0]))
    with pytest.raises(ValueError, match="finite"):
        neb_forces(links, physical, energy, energy.new_full((2,), torch.nan), modes)
    with pytest.raises(ValueError, match="dtype"):
        neb_forces(links, physical.double(), energy, energy[:2], modes)
