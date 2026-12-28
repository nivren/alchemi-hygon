#!/usr/bin/env bash
# CPU gate for Framework 0.4 / Ops 0.6. Supply the project interpreter explicitly
# when using an isolated candidate environment with its own DTK activation.
set -euo pipefail
root="$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)"
cd "$root"
if [[ -z "${NVALCHEMI_TEST_PYTHON:-}" ]]; then
    source scripts/activate_hygon_env.sh project
    NVALCHEMI_TEST_PYTHON="$root/.venv/bin/python"
fi
export PYTHONPATH="$root/packages/framework:$root/packages/ops${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}" HIP_VISIBLE_DEVICES='' CUDA_VISIBLE_DEVICES=''
export PYTHONDONTWRITEBYTECODE=1

# Both packages use test.conftest. Keep their collection in separate processes.
"$NVALCHEMI_TEST_PYTHON" -m pytest -q --tb=short packages/ops/test/torch
function run_framework_cpu_tests() {
    "$NVALCHEMI_TEST_PYTHON" -c '
import sys, pytest, torch
from nvalchemi.data.storage_backend import current_storage_backend
assert not torch.cuda.is_available()
assert current_storage_backend().family == "torch_reference"
raise SystemExit(pytest.main(["-q", "--tb=short", *sys.argv[1:]]))
' "$@"
}
run_framework_cpu_tests packages/framework/test/compatibility packages/framework/test/models/test_lj_torch_reference.py
run_framework_cpu_tests packages/framework/test/dynamics/test_{sinks,inflight,single_loop,admission_state,observer_hooks}.py \
    -k 'refill_preserves_replacement_system_id or refill_preserves_system_ids_with_multiple_replacements or refill_replaces_graduated_with_fresh or HostMemory or refill_replaces_dataset_forces or refill_primes_only or refill_allocates or refill_preserves_pending or reprime_entry_converges or reprime_on_entry_delays or graduated_kinematics or preserves_graduated_model or counter_and_hook_graduation or (test_inflight_refill and torch_reference) or no_write_when_no_converged'
if [[ -n "${NVALCHEMI_TEST_MACE_CHECKPOINT:-}" ]]; then
    run_framework_cpu_tests packages/framework/test/models/test_mace.py \
        -k 'uses_existing_local_path or train_true or checkpoint_spec_round_trips_train_flag or checkpoint_wrapper_defaults_to or fine_tuning_strategy_force_loss_updates_real_checkpoint'
fi
"$NVALCHEMI_TEST_PYTHON" -m compileall -q packages/framework/nvalchemi packages/ops/nvalchemiops
git diff --check
