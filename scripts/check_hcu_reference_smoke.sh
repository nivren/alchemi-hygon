#!/usr/bin/env bash
# Run the assigned-device HCU smoke batch for the Torch-reference baseline.
#
# Invoke this only from a scheduled/device-visible host terminal, for example:
#   HIP_VISIBLE_DEVICES=0 scripts/check_hcu_reference_smoke.sh
# The script never selects a device implicitly and never treats a failed HCU
# invocation as a CPU fallback.

set -euo pipefail

: "${HIP_VISIBLE_DEVICES:?set HIP_VISIBLE_DEVICES to an assigned HCU before running this smoke batch}"

_baseline_root="$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)"
cd "$_baseline_root"

if [[ -z "${NVALCHEMI_TEST_PYTHON:-}" ]]; then
    # shellcheck source=/dev/null
    source scripts/activate_hygon_env.sh project
    NVALCHEMI_TEST_PYTHON="$_baseline_root/.venv/bin/python"
fi
export PYTHONPATH="$_baseline_root/packages/framework:$_baseline_root/packages/ops${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"

timeout 150 "$NVALCHEMI_TEST_PYTHON" -B probes/reference_smoke.py --device cuda
