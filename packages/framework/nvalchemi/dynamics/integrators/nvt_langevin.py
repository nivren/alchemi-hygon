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
"""
NVT integrator via BAOAB Langevin dynamics.

The BAOAB splitting scheme samples the canonical (NVT) ensemble and
provides excellent configurational sampling accuracy while remaining
simple to implement.

The step is split around the force evaluation:

* ``pre_update``:   B-A-O-A — half kick, drift, Ornstein-Uhlenbeck,
                               drift
* [model evaluates F(r(t+dt))]
* ``post_update``:  B         — final half velocity kick

Reference: Leimkuhler & Matthews, *BAOAB algorithm* (2012).
"""

from __future__ import annotations

import operator
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

import torch

from nvalchemi.data import Batch
from nvalchemi.dynamics._ops._bridge import _make_state_batch, _to_per_system
from nvalchemi.dynamics._ops.langevin import langevin_finalize, langevin_half_step
from nvalchemi.dynamics._units import (
    KB_EV,
    fs_to_internal_time,
    per_fs_to_internal_rate,
)
from nvalchemi.dynamics.base import BaseDynamics
from nvalchemi._backend import resolve_compute_backend
from nvalchemiops.backend import BackendSelection

if TYPE_CHECKING:
    from nvalchemi.dynamics.base import ConvergenceHook
    from nvalchemi.hooks import Hook
    from nvalchemi.models.base import BaseModelMixin

__all__ = ["NVTLangevin"]

_RESTART_VERSION = 1
_RESTART_STATE_KEYS = ("dt", "temperature", "friction")


def _wrap_int32(value: int) -> int:
    """Return the signed low 32 bits of ``value``.

    The kernel adds the counter to ``random_seed`` in int32, so a step count of
    ``2**31`` or more has always wrapped; the counter is stored the same way.
    """
    return (int(value) + 2**31) % 2**32 - 2**31


class NVTLangevin(BaseDynamics):
    r"""NVT integrator via BAOAB Langevin dynamics.

    Samples the canonical ensemble via a stochastic Ornstein-Uhlenbeck
    process that acts as an exact thermostat.

    Parameters
    ----------
    model : BaseModelMixin
        The neural network potential model.
    dt : float or torch.Tensor
        Integration timestep in femtoseconds ``[M]`` or scalar.
    temperature : float or torch.Tensor
        Target temperature in Kelvin ``[M]`` or scalar.
    friction : float or torch.Tensor
        Langevin friction coefficient :math:`\gamma` in ``1/fs`` ``[M]`` or scalar.
        Controls thermostat coupling strength.
    random_seed : int, optional
        Global RNG seed for the stochastic O step.  Default 42.
    n_steps : int, optional
        Total steps for :meth:`run`.
    hooks : list[Hook], optional
        Initial hooks.
    convergence_hook : ConvergenceHook or dict, optional
        Convergence criterion.
    **kwargs
        Forwarded to :class:`~nvalchemi.dynamics.base.BaseDynamics`.

    Attributes
    ----------
    __needs_keys__ : set[str]
        ``{"forces"}``.
    __provides_keys__ : set[str]
        ``{"positions", "velocities"}``.
    """

    __needs_keys__: set[str] = {"forces"}
    __provides_keys__: set[str] = {"positions", "velocities"}

    def __init__(
        self,
        model: BaseModelMixin,
        dt: float | torch.Tensor,
        temperature: float | torch.Tensor,
        friction: float | torch.Tensor,
        random_seed: int = 42,
        n_steps: int | None = None,
        hooks: list[Hook] | None = None,
        convergence_hook: ConvergenceHook | dict | None = None,
        backend: str | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            model=model,
            n_steps=n_steps,
            hooks=hooks,
            convergence_hook=convergence_hook,
            **kwargs,
        )
        if self.by_group:
            raise NotImplementedError(
                f"{type(self).__name__} does not support by_group=True; "
                "integrator state is indexed by graph."
            )
        self._dt_init = fs_to_internal_time(dt)
        self._temperature_init = temperature
        self._friction_init = per_fs_to_internal_rate(friction)
        self._random_seed = random_seed
        self.backend = backend
        self._backend_selection: BackendSelection | None = None

    @property
    def random_seed(self) -> int:
        """Base seed of the thermostat noise, which every step offsets by the device step counter."""
        return self._random_seed

    @random_seed.setter
    def random_seed(self, value: int) -> None:
        """Move the noise onto another stream from the next step on.

        A raw CUDA graph captured earlier keeps the base seed it captured as a
        constant of its launch (only the device step counter advances on
        replay), so assigning ``random_seed`` changes the noise on that path
        only after the graph is captured again.
        """
        self._random_seed = value

    def _init_state(self, batch: Batch) -> None:
        M = batch.num_graphs
        dev = batch.device
        dtype = batch.positions.dtype
        # The Warp kernel expects kT in energy units (eV), not T in Kelvin.
        kT_init = self._temperature_init * KB_EV
        self._state = _make_state_batch(
            {
                "dt": _to_per_system(self._dt_init, M, dev, dtype),
                "temperature": _to_per_system(kT_init, M, dev, dtype),
                "friction": _to_per_system(self._friction_init, M, dev, dtype),
            },
            dev,
        )
        self._backend_selection = resolve_compute_backend(
            self.backend,
            operation="langevin",
            device=batch.positions.device,
            dtype=batch.positions.dtype,
            gradient_order=0,
            features={"fixed_cell"},
        )
        # The step counter of the noise stream lives on the device: the op reads it
        # (``random_seed + step_offset[0]``) and ``pre_update`` advances it, so a captured
        # CUDA graph draws fresh noise on every replay (a Python int seed is baked into it).
        # It belongs to the integrator, not to the per-system state: it is created once
        # and kept when the state is cleared (the last system drained) and rebuilt.
        pending = getattr(self, "_pending_step_offset", None)
        self._pending_step_offset = None
        counter = getattr(self, "_step_offset", None)
        if counter is None:
            start = self.step_count if pending is None else pending
            self._step_offset: torch.Tensor = torch.tensor(
                [_wrap_int32(start)], dtype=torch.int32, device=dev
            )
        else:
            if pending is not None:
                # a checkpoint restored while no state existed (see load_state_dict)
                counter.fill_(_wrap_int32(pending))
            if counter.device != dev:
                self._step_offset = counter.to(dev)

        pending_state = getattr(self, "_pending_restart_state", None)
        if pending_state is not None:
            self._install_restart_state(
                pending_state,
                device=dev,
                dtype=dtype,
                expected_systems=M,
            )
            del self._pending_restart_state

    def apply_per_system_params(
        self, params: Mapping[str, torch.Tensor], batch: Batch
    ) -> None:
        """Rebind each walker's target temperature and rescale its velocities.

        Langevin has no thermostat memory to transform — its noise amplitude
        is read from the per-system ``temperature`` every step — so the
        rebinding is the target update plus the velocity rescaling that keeps
        the kinetic energy consistent with the new target.  Velocities scale
        by ``sqrt(T_new / T_old)``, in the same call, because the two together
        are the indivisible change.

        Parameters
        ----------
        params : Mapping[str, torch.Tensor]
            Must contain ``"temperature"`` in Kelvin per graph, shape ``[B]``.
        batch : Batch
            The live batch; ``velocities`` is modified in place.

        Raises
        ------
        RuntimeError
            If called before the integrator state exists.
        KeyError
            If *params* names something this integrator cannot rebind.
        """
        state = getattr(self, "_state", None)
        if state is None:
            raise RuntimeError(
                "NVTLangevin.apply_per_system_params: integrator state is "
                "not initialised; run or prime the dynamics first."
            )
        temperature = self._validated_temperature(params, state.temperature)

        old_kT = state.temperature.reshape(-1).clone()
        new_kT = temperature * KB_EV
        with torch.no_grad():
            state.temperature.copy_(new_kT.reshape(state.temperature.shape))
        self._rescale_velocities(torch.sqrt(new_kT / old_kT), batch)

    @staticmethod
    def _copy_restart_state(state: Mapping[str, Any]) -> dict[str, torch.Tensor]:
        """Validate and detach the serialized per-system Langevin state."""
        missing = [key for key in _RESTART_STATE_KEYS if key not in state]
        if missing:
            raise ValueError(
                "Langevin restart state is missing parameter(s): "
                + ", ".join(missing)
            )

        copied: dict[str, torch.Tensor] = {}
        expected_shape: tuple[int, ...] | None = None
        for key in _RESTART_STATE_KEYS:
            value = state[key]
            if not isinstance(value, torch.Tensor):
                raise TypeError(
                    f"Langevin restart state {key!r} must be a torch.Tensor"
                )
            if value.ndim != 1:
                raise ValueError(
                    f"Langevin restart state {key!r} must have shape [M], "
                    f"got {tuple(value.shape)}"
                )
            if expected_shape is None:
                expected_shape = tuple(value.shape)
            elif tuple(value.shape) != expected_shape:
                raise ValueError("Langevin restart parameters must have equal shapes")
            copied[key] = value.detach().clone()
        return copied

    def _install_restart_state(
        self,
        state: Mapping[str, torch.Tensor],
        *,
        device: torch.device,
        dtype: torch.dtype,
        expected_systems: int,
    ) -> None:
        if state["dt"].shape[0] != expected_systems:
            raise ValueError(
                "Langevin restart state system count does not match the active batch: "
                f"state={state['dt'].shape[0]}, batch={expected_systems}"
            )
        tensors = {
            key: value.to(device=device, dtype=dtype).clone()
            for key, value in state.items()
        }
        self._state = _make_state_batch(tensors, device)

    def state_dict(self) -> dict[str, Any]:
        """Return the base state plus the device step counter of the noise stream.

        Graph replays advance ``_step_offset`` on the device without advancing the
        Python ``step_count``, so the counter is saved on its own
        (``rng_step_offset``); restoring only ``step_count`` would resume the noise
        stream at the wrong offset.  Reading it synchronises with the device.
        """
        if self.backend in ("torch_reference", "torch_reference.langevin-v1"):
            out = self._reference_state_dict()
        else:
            out = super().state_dict()
        offset = getattr(self, "_step_offset", None)
        pending = getattr(self, "_pending_step_offset", None)
        if pending is not None:  # restored, not yet applied: still the stream position
            out["rng_step_offset"] = _wrap_int32(pending)
        elif offset is not None:
            out["rng_step_offset"] = int(offset.item())
        return out

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        """Restore the base state and the device step counter (``rng_step_offset``).

        Checkpoints without ``rng_step_offset`` (older ones, written when the noise
        stream was ``random_seed + step_count``) start the counter at the restored
        ``step_count``, so the resumed stream continues where it left off.
        """
        if self.backend in ("torch_reference", "torch_reference.langevin-v1"):
            self._load_reference_state_dict(state)
        else:
            super().load_state_dict(state)
        if "rng_step_offset" in state:
            value = int(state["rng_step_offset"])
        else:
            value = self.step_count  # restored by super().load_state_dict above
        if getattr(self, "_step_offset", None) is None:
            self._pending_step_offset = value  # applied in _init_state
        else:
            self._pending_step_offset = None
            self._step_offset.fill_(_wrap_int32(value))

    def _reference_state_dict(self) -> dict[str, Any]:
        """Return the minimal integrator state needed to continue a run.

        Batch coordinates, velocities, forces, and model state are owned by
        the caller and are intentionally not included here.  The returned
        mapping is an integrator continuation state, not a framework-wide
        checkpoint.
        """
        state: dict[str, Any] = {
            "version": _RESTART_VERSION,
            "step_count": self.step_count,
            "random_seed": self._random_seed,
        }
        if hasattr(self, "_state"):
            state["integrator_state"] = {
                key: getattr(self._state, key).detach().clone()
                for key in _RESTART_STATE_KEYS
            }
        return state

    def _load_reference_state_dict(self, state: Mapping[str, Any]) -> None:
        """Restore a previously saved integrator continuation state."""
        if not isinstance(state, Mapping):
            raise TypeError("Langevin restart state must be a mapping")
        if state.get("version") != _RESTART_VERSION:
            raise ValueError(
                f"Unsupported Langevin restart state version: {state.get('version')!r}"
            )

        try:
            step_count = operator.index(state["step_count"])
            random_seed = operator.index(state["random_seed"])
        except (KeyError, TypeError) as exc:
            raise ValueError(
                "Langevin restart state must contain integer step_count and random_seed"
            ) from exc
        if step_count < 0:
            raise ValueError("Langevin restart step_count must be non-negative")

        integrator_state = state.get("integrator_state")
        copied_state: dict[str, torch.Tensor] | None = None
        if integrator_state is not None:
            if not isinstance(integrator_state, Mapping):
                raise TypeError("Langevin integrator_state must be a mapping")
            copied_state = self._copy_restart_state(integrator_state)

        self.step_count = step_count
        self._random_seed = random_seed
        if copied_state is None:
            self.__dict__.pop("_pending_restart_state", None)
        elif hasattr(self, "_state"):
            self._install_restart_state(
                copied_state,
                device=self._state.dt.device,
                dtype=self._state.dt.dtype,
                expected_systems=self._state.num_graphs,
            )
        else:
            self._pending_restart_state = copied_state

    def _make_new_state(self, n: int, template_batch: Batch) -> Batch:
        dev = template_batch.device
        dtype = template_batch.positions.dtype
        kT_init = self._temperature_init * KB_EV
        return _make_state_batch(
            {
                "dt": _to_per_system(self._dt_init, n, dev, dtype),
                "temperature": _to_per_system(kT_init, n, dev, dtype),
                "friction": _to_per_system(self._friction_init, n, dev, dtype),
            },
            dev,
        )

    def pre_update(self, batch: Batch) -> None:
        """BAOAB pre-force half: B-A-O-A sequence.

        Parameters
        ----------
        batch : Batch
            Current batch; *positions* and *velocities* updated in-place.
        """
        langevin_half_step(
            batch.positions,
            batch.velocities,
            batch.forces,
            batch.atomic_masses,
            self._state.dt,
            self._state.temperature,
            self._state.friction,
            self._random_seed,
            batch.batch_idx.int(),
            self._step_offset,
            selection=self._backend_selection,
        )
        # the caller owns the counter; the add is recorded in a captured graph
        self._step_offset.add_(1)

    def post_update(self, batch: Batch) -> None:
        """BAOAB post-force final B step.

        Parameters
        ----------
        batch : Batch
            Current batch; *velocities* updated in-place.
        """
        langevin_finalize(
            batch.velocities,
            batch.forces,
            batch.atomic_masses,
            self._state.dt,
            batch.batch_idx.int(),
            selection=self._backend_selection,
        )
