#!/usr/bin/env bash
# Run with bash and zsh after setting up both pinned environments.
set -e
export HIP_VISIBLE_DEVICES='' OMP_NUM_THREADS=1
for mode in project legacy project; do
    source scripts/activate_hygon_env.sh "$mode"
    python - "$mode" <<'PY'
from importlib.metadata import version
import os
from pathlib import Path
import shutil
import sys

import nvalchemi
import nvalchemiops
from torch.utils.cpp_extension import ROCM_HOME

root = Path(os.environ["HYGON_PROJECT_ROOT"])
legacy = sys.argv[1] == "legacy"
dtk, other = ("26.04", "26.10") if legacy else ("26.10", "26.04")
assert Path(sys.prefix) == root / ".venv" == Path(os.environ["VIRTUAL_ENV"])
assert Path(shutil.which("pytest")).parent == root / ".venv/bin"
assert version("torch").startswith("2.9." if legacy else "2.13.")
assert ROCM_HOME == os.environ["ROCM_PATH"] == f"/opt/dtk-{dtk}"
assert shutil.which("hipcc") == f"{ROCM_HOME}/bin/hipcc"
for key in ("PATH", "LD_LIBRARY_PATH", "LIBRARY_PATH", "CMAKE_PREFIX_PATH",
            "C_INCLUDE_PATH", "CPLUS_INCLUDE_PATH"):
    assert f"/opt/dtk-{other}/" not in os.environ.get(key, ""), key
for module, pkg in ((nvalchemi, "framework"), (nvalchemiops, "ops")):
    assert Path(module.__file__).resolve().is_relative_to(root / "packages" / pkg)
print(sys.executable, version("torch"), ROCM_HOME)
PY
done

tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
for mode in project legacy; do
    config=dcu-213
    if [[ $mode == legacy ]]; then config=reference; fi
    bash scripts/freeze_hygon_env.sh "$mode" "$tmp/$mode.lock"
    grep -v '^#' "configs/hygon-$config-lock.txt" | LC_ALL=C sort > "$tmp/expected"
    grep -v '^#' "$tmp/$mode.lock" > "$tmp/actual"
    diff -u "$tmp/expected" "$tmp/actual"
done
