# SPDX-License-Identifier: Apache-2.0
"""Check frozen subtree imports and print the old DCU patch inventory as TSV."""

import csv
import json
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT)


def oid(ref):
    return git("rev-parse", ref).decode().strip()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def tree(ref):
    files = {}
    for line in git("ls-tree", "-r", "-z", ref).split(b"\0"):
        if line:
            meta, name = line.split(b"\t", 1)
            files[name.decode()] = meta.split()[-1].decode()
    return files


def stage(path):
    if path.startswith(("docs/", "CHANGELOG")):
        return "S5-docs"
    if "/distributed/" in path:
        return "distributed"
    if "inactive_dynamics" in path or "public_dynamics" in path:
        return "S4-workflow"
    if "hip_batch_metadata" in path or "hip_cooperative_query" in path:
        return "S3-neighbors"
    if "bfgs" in path or "unitcell_filter" in path:
        return "S4-BFGS"
    if any(s in path for s in ("fire", "stress", "cell_align", "cell_filter",
                                "cell_tools", "cell_reference", "variable_cell")):
        return "S4-cell" if "skin" not in path else "S4-workflow"
    if any(s in path for s in ("nve", "langevin", "nose_hoover", "nhc", "verlet")):
        return "S4-MD"
    if "mace" in path or "/models/lj" in path or "test_lj" in path:
        return "S4-model"
    if "neighbor" in path or "cell_" in path or "batch_query" in path:
        return "S3-neighbors"
    if "/data/" in path:
        return "S3-data"
    if "import" in path or "_backend" in path or path.endswith("__init__.py"):
        return "S3-backend"
    if "dynamics/" in path or "trajectory" in path or "hooks/" in path:
        return "S4-workflow"
    return "S3-backend"


def merge_result(local, old, new):
    with tempfile.TemporaryDirectory() as directory:
        paths = []
        for i, blob in enumerate((local, old, new)):
            path = Path(directory) / str(i)
            path.write_bytes(git("cat-file", "blob", blob))
            paths.append(path)
        code = subprocess.run(["git", "merge-file", "-p", "--diff3", *paths],
                              stdout=subprocess.DEVNULL).returncode
        require(0 <= code <= 127, f"merge-file error {code}")
        return "conflict" if code else "text-clean"


def main():
    lock = json.loads((ROOT / "docs/UPSTREAM_LOCK.yaml").read_text())
    stable = lock["stable_product"]
    old_lock = git("show", stable + ":docs/UPSTREAM_LOCK.yaml")
    require(old_lock == (ROOT / lock["stable_lock"]).read_bytes(), "old lock drift")
    frozen = json.loads((ROOT / "docs/UPSTREAM_CANDIDATES_2026_12.yaml").read_text())
    writer = csv.writer(sys.stdout, delimiter="\t", lineterminator="\n")
    writer.writerow(["path", "local_delta", "three_way", "review_stage", "stable_blob"])
    for name, repo in lock["repositories"].items():
        prefix, sha = repo["import_path"], repo["commit"]
        ref = repo["import_commit"]
        tag = frozen["repositories"][name]
        require((sha, repo["tag"], repo["url"]) ==
                (tag["commit"], tag["observed_ref"], tag["url"]), name)
        require(oid(ref + "^2") == sha, "missing upstream parent")
        git("merge-base", "--is-ancestor", ref, "HEAD")
        require(oid(ref + ":" + prefix) == oid(sha + "^{tree}") == repo["tree"], prefix)
        old = tree(json.loads(old_lock)["repositories"][name]["commit"])
        local, new = tree(stable + ":" + prefix), tree(sha)
        require(all(p in new for p in repo["license_files"]), "license inventory")
        counts = Counter()
        for path in sorted(local.keys() | old.keys()):
            a, b, c = old.get(path), local.get(path), new.get(path)
            if a == b:
                continue
            change = "add" if not a else "delete" if not b else "edit"
            if b == c:
                result = "identical"
            elif a == c:
                result = "local-only"
            elif not all((a, b, c)):
                result = "path-review"
            else:
                result = merge_result(b, a, c)
            counts[result] += 1
            writer.writerow([prefix + "/" + path, change, result, stage(path), b or "-"])
        print(name, len(new), "files,", sum(p.startswith("test/") for p in new),
              "test files,", dict(counts), file=sys.stderr)


if __name__ == "__main__":
    main()
