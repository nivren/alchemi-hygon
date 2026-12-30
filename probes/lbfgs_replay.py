# SPDX-License-Identifier: Apache-2.0
"""Isolate MACE reductions and L-BFGS updates on a shared fixed-cell trajectory."""

import argparse
import hashlib
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch


def replay(x, f, idx, systems, upstream):
    if upstream:
        from nvalchemiops.torch import lbfgs
    else:
        from nvalchemiops import lbfgs_reference as lbfgs

    state = lbfgs.lbfgs_prepare_state(
        x.shape[1], systems, dtype=x.dtype, device="cuda", history_size=6
    )
    steps, counts = [], []
    batch_idx = idx.to(device="cuda", dtype=torch.int32).contiguous()
    for pos, force in zip(x, f, strict=True):
        # Keep the curvature history, reset the coordinates and forces at each step.
        p = pos.to("cuda", copy=True)
        lbfgs.lbfgs_step_coord(
            p,
            force.to("cuda"),
            state,
            batch_idx,
            maxstep=0.1,
            curvature_eps=1e-6 if x.dtype == torch.float32 else 1e-10,
        )
        steps.append(p.cpu())
        counts.append(state.history_count.cpu())
    return torch.stack(steps), torch.stack(counts)


def sort_edges(batch, order):
    batch["edge_index"] = batch["edge_index"][:, order]
    for name in ("shifts", "unit_shifts", "neighbor_list_shifts"):
        batch[name] = batch[name][order]


def edge_order(batch):
    edges = torch.cat((batch["edge_index"].T, batch["unit_shifts"].long()), dim=1)
    return np.lexsort(edges.cpu().numpy().T[::-1])


def controlled_wrapper(cls):
    class OrderedMACE(cls):
        def adapt_input(self, data, **kwargs):
            batch = super().adapt_input(data, **kwargs)
            sort_edges(batch, edge_order(batch))
            return batch

    return OrderedMACE


def audit(model, frames, path, upstream):
    inputs = frames[0].pop("inputs")
    ids = frames[0]["ids"]
    if any(frame["ids"] != ids for frame in frames):
        raise ValueError("Expected fixed membership during replay")
    x = torch.stack([frame["x"] for frame in frames])
    f = torch.stack([frame["f"] for frame in frames])
    assert torch.equal(inputs["positions"], x[0])
    edges = torch.cat((inputs["edge_index"].T, inputs["unit_shifts"].long()), dim=1)
    order = edge_order(inputs)
    sorted_edges = edges[order]
    meta = {
        "ids": ids,
        "seed": 42,
        "history_size": 6,
        "maxstep": 0.1,
        "skin": 0,
        "curvature_eps": 1e-6 if x.dtype == torch.float32 else 1e-10,
        "tf32": torch.backends.cuda.matmul.allow_tf32,
        "precision": torch.get_float32_matmul_precision(),
        "deterministic": torch.are_deterministic_algorithms_enabled(),
        "torch": str(torch.__version__),
        "versions": {k: version(k) for k in ("mace-torch", "e3nn", "ase")},
        "edges": len(order),
        "ordered_sha": hashlib.sha256(edges.numpy().tobytes()).hexdigest(),
        "sorted_sha": hashlib.sha256(sorted_edges.numpy().tobytes()).hexdigest(),
    }
    repeated = {}
    for mode in ("native", "sorted", "deterministic"):
        # Same positions, graph and weights. Only change edge order, then reductions.
        torch.use_deterministic_algorithms(mode == "deterministic")
        try:
            outputs = []
            for _ in range(2):
                batch = {k: v.to("cuda") for k, v in inputs.items()}
                if mode != "native":
                    sort_edges(batch, order)
                batch["positions"].requires_grad_(True)
                result = model.model.forward(batch, compute_force=True, training=False)
                outputs.append(result["forces"].detach().cpu())
            repeated[mode] = torch.stack(outputs)
        except RuntimeError as exc:
            if mode != "deterministic" or "determin" not in str(exc).lower():
                raise
            meta["determinism_error"] = str(exc)
        finally:
            torch.use_deterministic_algorithms(meta["deterministic"])
    pos, counts = replay(x[:-1], f[:-1], inputs["batch"], len(ids), upstream)
    np.savez_compressed(
        path.with_suffix(".npz"),
        x=x,
        f=f,
        idx=inputs["batch"],
        cell=inputs["cell"],
        attrs=inputs["node_attrs"],
        step=pos,
        counts=counts,
        **repeated,
    )
    return meta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--upstream", action="store_true")
    args = parser.parse_args()
    if torch.cuda.device_count() != 1 or bool(torch.version.hip) == args.upstream:
        raise ValueError("Select one HIP card locally or one CUDA card upstream")
    with np.load(args.source) as data:
        x, f, idx = (torch.from_numpy(data[k]) for k in ("x", "f", "idx"))
        n = len(data["cell"])
    steps = [replay(x[:-1], f[:-1], idx, n, args.upstream) for _ in range(2)]
    np.savez_compressed(
        args.output,
        step=torch.stack([s[0] for s in steps]),
        counts=torch.stack([s[1] for s in steps]),
        source_sha=hashlib.sha256(args.source.read_bytes()).hexdigest(),
    )


if __name__ == "__main__":
    main()
