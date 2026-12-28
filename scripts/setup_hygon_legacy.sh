#!/usr/bin/env bash
# Build a separate, non-relocated Python environment for the pinned fallback.
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
legacy="$root/artifacts/legacy-9ee1a1a"
revision=9ee1a1af05fecbf01f163d2480b4763bfc3e6822
if [[ ! -e "$legacy" ]]; then
    git -C "$root" worktree add --detach "$legacy" "$revision"
fi
if [[ ! -f "$legacy/.git" || "$(git -C "$legacy" rev-parse HEAD)" != "$revision" ]]; then
    echo "Expected a worktree at $revision in $legacy" >&2
    exit 1
fi
if [[ ! -e "$legacy/.venv" ]]; then
    uv venv --python 3.12 "$legacy/.venv"
fi
uv pip install --python "$legacy/.venv/bin/python" "$@" -r "$legacy/configs/hygon-reference-lock.txt"
uv pip check --python "$legacy/.venv/bin/python"
