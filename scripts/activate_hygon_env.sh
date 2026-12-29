#!/usr/bin/env bash
# Source this file from the project root (or use its absolute path):
#   source scripts/activate_hygon_env.sh project
#   source scripts/activate_hygon_env.sh legacy
#   source scripts/activate_hygon_env.sh exploration

if [[ -n ${ZSH_VERSION:-} ]]; then
    _hygon_script_path="${(%):-%N}"
    _hygon_dtk_script="env.zsh"
else
    _hygon_script_path="${BASH_SOURCE[0]}"
    _hygon_dtk_script="env.sh"
fi

_hygon_sourced=0
if [[ -n ${BASH_VERSION:-} && ${BASH_SOURCE[0]} != "$0" ]]; then
    _hygon_sourced=1
elif [[ -n ${ZSH_VERSION:-} && ${ZSH_EVAL_CONTEXT:-} == *:file* ]]; then
    _hygon_sourced=1
fi

_hygon_fail() {
    echo "[hygon-env] $*" >&2
    if [[ $_hygon_sourced -eq 1 ]]; then
        return 1
    fi
    exit 1
}

_hygon_project_root="$(CDPATH= cd -- "$(dirname -- "$_hygon_script_path")/.." && pwd)"
_hygon_mode="${1:-project}"
_hygon_uv_cache="${UV_CACHE_DIR:-/data/envs/uv-cache}"
_hygon_pypi_index="https://mirrors.bfsu.edu.cn/pypi/web/simple"
_hygon_main_root="$_hygon_project_root"

case "$_hygon_mode" in
    project)
        _hygon_python_env="$_hygon_project_root/.venv"
        _hygon_default_dtk_root="/opt/dtk-26.10"
        ;;
    legacy)
        _hygon_project_root="$_hygon_main_root/artifacts/legacy-9ee1a1a"
        if [[ ! -f $_hygon_project_root/.git ||
              $(git -C "$_hygon_project_root" rev-parse HEAD) != 9ee1a1af05fecbf01f163d2480b4763bfc3e6822 ]]; then
            _hygon_fail "Run scripts/setup_hygon_legacy.sh to prepare the pinned 9ee1a1a worktree"
            return $?
        fi
        _hygon_python_env="$_hygon_project_root/.venv"
        _hygon_default_dtk_root="/opt/dtk-26.04"
        ;;
    exploration)
        _hygon_python_env="/home/wangleping/codes/nvalchemi-toolkit/.venv"
        _hygon_default_dtk_root="/opt/dtk-26.04"
        ;;
    *)
        _hygon_fail "usage: source scripts/activate_hygon_env.sh [project|legacy|exploration]"
        return $?
        ;;
esac

if [[ -n ${HYGON_DTK_ENV:-} ]]; then
    _hygon_dtk_env="$HYGON_DTK_ENV"
else
    _hygon_dtk_env="$_hygon_default_dtk_root/$_hygon_dtk_script"
fi

if [[ ! -f $_hygon_dtk_env ]]; then
    _hygon_fail "DTK environment not found: $_hygon_dtk_env"
    return $?
fi
if [[ ! -f $_hygon_python_env/bin/activate ]]; then
    _hygon_fail "Python environment not found: $_hygon_python_env"
    return $?
fi

# uv's activate restores the previous PATH. Do that before loading a new DTK.
if [[ -n ${VIRTUAL_ENV:-} ]] && typeset -f deactivate >/dev/null; then
    deactivate
fi
_hygon_clean_paths() {
    local rest="$1:" entry result=""
    while [[ -n $rest ]]; do
        entry="${rest%%:*}"
        rest="${rest#*:}"
        case "$entry" in
            /opt/dtk-26.04/*|/opt/dtk-26.10/*|/opt/hyhal|/opt/hyhal/bin|/opt/hyhal/lib|/opt/hyhal/lib64) continue ;;
            "$_hygon_main_root"/packages/framework|"$_hygon_main_root"/packages/ops) continue ;;
            "$_hygon_main_root"/artifacts/legacy-9ee1a1a/packages/framework|"$_hygon_main_root"/artifacts/legacy-9ee1a1a/packages/ops) continue ;;
            "") continue ;;
        esac
        result="${result:+$result:}$entry"
    done
    printf '%s' "$result"
}
PATH="$(_hygon_clean_paths "$PATH")"
PYTHONPATH="$(_hygon_clean_paths "${PYTHONPATH:-}")"
if [[ ${_HYGON_ADDED_MPI:-} == 1 ]]; then
    LD_LIBRARY_PATH="${LD_LIBRARY_PATH#/opt/openmpi/5.0.11/lib:}"
    unset _HYGON_ADDED_MPI
fi
LD_LIBRARY_PATH="$(_hygon_clean_paths "${LD_LIBRARY_PATH:-}")"
LIBRARY_PATH="$(_hygon_clean_paths "${LIBRARY_PATH:-}")"
CMAKE_PREFIX_PATH="$(_hygon_clean_paths "${CMAKE_PREFIX_PATH:-}")"
C_INCLUDE_PATH="$(_hygon_clean_paths "${C_INCLUDE_PATH:-}")"
CPLUS_INCLUDE_PATH="$(_hygon_clean_paths "${CPLUS_INCLUDE_PATH:-}")"
unset -f _hygon_clean_paths

# shellcheck source=/dev/null
source "$_hygon_dtk_env" || {
    _hygon_fail "failed to load $_hygon_dtk_env"
    return $?
}
# shellcheck source=/dev/null
source "$_hygon_python_env/bin/activate" || {
    _hygon_fail "failed to activate $_hygon_python_env"
    return $?
}

if [[ "$VIRTUAL_ENV" != "$_hygon_python_env" || "$(command -v python)" != "$_hygon_python_env/bin/python" ]]; then
    _hygon_fail "Python environment path mismatch; rebuild the venv at $_hygon_python_env"
    return $?
fi
if [[ -z ${ROCM_PATH:-} ]]; then
    _hygon_fail "DTK did not configure ROCM_PATH"
    return $?
fi
export ROCM_HOME="$ROCM_PATH"
if [[ "$_hygon_mode" == "project" ]]; then
    if [[ -d /opt/openmpi/5.0.11/lib ]]; then
        case ":${LD_LIBRARY_PATH:-}:" in
            *:/opt/openmpi/5.0.11/lib:*) ;;
            *)
                export LD_LIBRARY_PATH="/opt/openmpi/5.0.11/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
                export _HYGON_ADDED_MPI=1
                ;;
        esac
    fi
    export PYTORCH_ROCM_ARCH="${PYTORCH_ROCM_ARCH:-gfx936}"
    _hygon_hip_cache="${NVALCHEMI_HIP_BUILD_ROOT:-${XDG_CACHE_HOME:-$HOME/.cache}/torch_extensions/dtk2610_torch213}"
    export NVALCHEMI_HIP_BATCH_CELL_KEY_COUNT_BUILD_DIR="${NVALCHEMI_HIP_BATCH_CELL_KEY_COUNT_BUILD_DIR:-$_hygon_hip_cache/nvalchemi_batch_cell_key_count_hip}"
    export NVALCHEMI_HIP_CELL_SCAN_BUILD_DIR="${NVALCHEMI_HIP_CELL_SCAN_BUILD_DIR:-$_hygon_hip_cache/nvalchemi_cell_start_scan_hip}"
    export NVALCHEMI_HIP_CELL_FILL_BUILD_DIR="${NVALCHEMI_HIP_CELL_FILL_BUILD_DIR:-$_hygon_hip_cache/nvalchemi_cell_fill_hip}"
    export NVALCHEMI_HIP_BATCH_CELL_QUERY_BUILD_DIR="${NVALCHEMI_HIP_BATCH_CELL_QUERY_BUILD_DIR:-$_hygon_hip_cache/nvalchemi_batch_cell_query_hip}"
    export NVALCHEMI_HIP_BATCH_QUERY_MATERIALIZE_BUILD_DIR="${NVALCHEMI_HIP_BATCH_QUERY_MATERIALIZE_BUILD_DIR:-$_hygon_hip_cache/nvalchemi_batch_query_materialize_hip}"
    export NVALCHEMI_HIP_BATCH_QUERY_GEOMETRY_BUILD_DIR="${NVALCHEMI_HIP_BATCH_QUERY_GEOMETRY_BUILD_DIR:-$_hygon_hip_cache/nvalchemi_batch_query_geometry_hip}"
    export NVALCHEMI_HIP_BFGS_EIGH_BUILD_DIR="${NVALCHEMI_HIP_BFGS_EIGH_BUILD_DIR:-$_hygon_hip_cache/nvalchemi_bfgs_eigh_hip}"
    export NVALCHEMI_HIP_BFGS_JACOBI_BUILD_DIR="${NVALCHEMI_HIP_BFGS_JACOBI_BUILD_DIR:-$_hygon_hip_cache/nvalchemi_bfgs_jacobi_hip}"
    export NVALCHEMI_HIP_STORAGE_BUILD_DIR="${NVALCHEMI_HIP_STORAGE_BUILD_DIR:-$_hygon_hip_cache/nvalchemi_storage_hip}"
    unset _hygon_hip_cache
else
    unset NVALCHEMI_HIP_BATCH_CELL_KEY_COUNT_BUILD_DIR
    unset NVALCHEMI_HIP_CELL_SCAN_BUILD_DIR
    unset NVALCHEMI_HIP_CELL_FILL_BUILD_DIR
    unset NVALCHEMI_HIP_BATCH_CELL_QUERY_BUILD_DIR
    unset NVALCHEMI_HIP_BATCH_QUERY_MATERIALIZE_BUILD_DIR
    unset NVALCHEMI_HIP_BATCH_QUERY_GEOMETRY_BUILD_DIR
    unset NVALCHEMI_HIP_BFGS_EIGH_BUILD_DIR
    unset NVALCHEMI_HIP_BFGS_JACOBI_BUILD_DIR
    unset NVALCHEMI_HIP_STORAGE_BUILD_DIR
fi

export HYGON_PROJECT_ROOT="$_hygon_project_root"
export HYGON_PYTHON_ENV="$_hygon_python_env"
export UV_CACHE_DIR="$_hygon_uv_cache"
export UV_INDEX_URL="$_hygon_pypi_index"
export UV_DEFAULT_INDEX="$_hygon_pypi_index"
export PIP_INDEX_URL="$_hygon_pypi_index"
case ":${PYTHONPATH:-}:" in
    *":$_hygon_project_root/packages/framework:$_hygon_project_root/packages/ops:"*) ;;
    *) export PYTHONPATH="$_hygon_project_root/packages/framework:$_hygon_project_root/packages/ops${PYTHONPATH:+:$PYTHONPATH}" ;;
esac

echo "[hygon-env] DTK: $_hygon_dtk_env"
echo "[hygon-env] Python: $_hygon_python_env"
echo "[hygon-env] PYTHONPATH: $PYTHONPATH"
echo "[hygon-env] PyPI: $UV_INDEX_URL"
echo "[hygon-env] UV cache: $UV_CACHE_DIR"

unset _hygon_main_root _hygon_script_path _hygon_dtk_script _hygon_sourced _hygon_project_root _hygon_mode
unset _hygon_dtk_env _hygon_default_dtk_root _hygon_uv_cache _hygon_pypi_index _hygon_python_env
