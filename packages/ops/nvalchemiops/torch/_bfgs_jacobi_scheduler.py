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
"""Schedule independent Jacobi groups on two Torch streams."""

import threading
from concurrent.futures import ThreadPoolExecutor

import torch

from nvalchemiops._bfgs_jacobi_hip import _jacobi_eigh, _load_extension, _validate


class _GroupScheduler:
    """Two persistent workers on one device; serialized calls and explicit close."""

    def __init__(self, device: torch.device):
        self.device = device
        _load_extension(device)
        with torch.cuda.device(device):
            self.streams = [torch.cuda.Stream(device=device) for _ in range(2)]
        self.pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="bfgs-jacobi")
        self.lock = threading.Lock()
        self.closed = False

    def close(self) -> None:
        """Wait for any submitted call before shutting down the owned worker pool."""
        with self.lock:
            if not self.closed:
                self.pool.shutdown(wait=True)
                self.closed = True

    def solve(self, inputs: list[torch.Tensor], max_sweeps: int = 100):
        """Preserve input order, stream dependencies and allocator lifetimes."""
        if not inputs:
            raise ValueError("BFGS Jacobi requires nonempty group list")
        for a in inputs:
            _validate(a, "L", max_sweeps)
            if a.device != self.device:
                raise ValueError("all BFGS Jacobi groups must use the scheduler device")
        with self.lock:
            if self.closed:
                raise RuntimeError("BFGS Jacobi scheduler is closed")
            caller = torch.cuda.current_stream(self.device)
            producer = torch.cuda.Event()
            producer.record(caller)
            bins, costs = [[], []], [0, 0]
            for i in sorted(
                range(len(inputs)), key=lambda j: inputs[j].numel(), reverse=True
            ):
                worker = min(range(2), key=lambda j: costs[j])
                bins[worker].append(i)
                costs[worker] += inputs[i].numel()

            def execute(worker):
                stream = self.streams[worker]
                with torch.cuda.device(self.device), torch.cuda.stream(stream):
                    stream.wait_event(producer)
                    values = []
                    for i in bins[worker]:
                        inputs[i].record_stream(stream)
                        values.append((i, _jacobi_eigh(inputs[i], max_sweeps)))
                    done = torch.cuda.Event()
                    done.record(stream)
                    return values, done

            futures = []
            errors = []
            try:
                futures.extend(
                    self.pool.submit(execute, k) for k in range(2) if bins[k]
                )
            except BaseException as exc:
                # A submission failure must also drain work already accepted.
                errors.append(exc)
            result = [None] * len(inputs)
            for future in futures:
                try:
                    values, done = future.result()
                    caller.wait_event(done)
                    for i, value in values:
                        for tensor in value:
                            tensor.record_stream(caller)
                        result[i] = value
                except BaseException as exc:
                    errors.append(exc)
            if errors:
                for future in futures:
                    if not future.done():
                        try:
                            future.result()
                        except BaseException as exc:
                            errors.append(exc)
                for stream in self.streams:
                    stream.synchronize()
                raise errors[0]
            return result
