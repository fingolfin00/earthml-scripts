#!/bin/bash

set -e
set -o pipefail

# ==========================================================
# Configuration
# ==========================================================

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

MODE=train_test
DRY_RUN=0

# ==========================================================
# Command-line interface
# ==========================================================

usage() {
    cat <<'USAGE'
Usage: ./run_local.sh [MODE] [options]

Modes:
  train          Training only
  test           Testing and consolidation
  train_test     Training, testing and consolidation (default)
  test_only      Testing only
  consolidate    Consolidation only

Options:
  --dry-run      Report task plans without execution
  -h, --help     Show help

Select the machine and experiment in run/selection.py.
USAGE
}

fail() {
    printf 'Error: %s\n' "$*" >&2
    exit 1
}

mode_seen=0

while (( $# )); do
    case "$1" in
        train|test|train_test|test_only|consolidate)
            (( mode_seen == 0 )) ||
                fail 'Specify only one workflow mode'

            MODE=$1
            mode_seen=1
            ;;

        --dry-run)
            DRY_RUN=1
            ;;

        -h|--help)
            usage
            exit 0
            ;;

        *)
            fail "Unknown argument: $1"
            ;;
    esac

    shift
done

# ==========================================================
# Resolve workflow
# ==========================================================

case "$MODE" in
    train)       STAGES=(train) ;;
    test)        STAGES=(test consolidate) ;;
    train_test)  STAGES=(train test consolidate) ;;
    test_only)   STAGES=(test) ;;
    consolidate) STAGES=(consolidate) ;;
esac

# ==========================================================
# Environment
# ==========================================================

cd "$SCRIPT_DIR"

command -v uv >/dev/null ||
    fail 'uv is not available'

if [[ -n "${LSB_JOBID:-}" ]]; then
    fail 'Use submit.sh for LSF execution'
fi

unset MLBC_TASK_GROUP
unset MLBC_LIST_TASK_GROUPS
unset MLBC_SUBMIT_PLAN
unset EARTHML_JOB_LOG

export PYTHONUNBUFFERED=1
export PYTHONUTF8=1

# ==========================================================
# Validate local configuration
# ==========================================================

uv run python - <<'PYTHON'
import sys

sys.path.insert(0, "run")

from selection import CONFIG, MACHINE

if MACHINE.name != "macstudio":
    raise SystemExit(
        f"Expected macstudio machine profile, got {MACHINE.name}"
    )

if CONFIG.PARALLEL_BY:
    raise SystemExit("Local execution requires PARALLEL_BY = ()")

if CONFIG.CONSOLIDATE_PARALLEL_BY:
    raise SystemExit(
        "Local execution requires CONSOLIDATE_PARALLEL_BY = ()"
    )

if CONFIG.TRAIN_SETTINGS.dry_run:
    raise SystemExit(
        "Disable TRAIN_SETTINGS.dry_run; use run_local.sh --dry-run instead"
    )

print(f"Machine:  {MACHINE.name}")
print(f"Campaign: {CONFIG.EXPERIMENT_NAME}")
PYTHON

# ==========================================================
# Execution
# ==========================================================

echo "Workflow: $MODE"
echo "Stages:   ${STAGES[*]}"
echo "Started:  $(date)"

report_exit() {
    local rc=$?

    echo
    echo "Finished:  $(date)"
    echo "Exit code: $rc"
}

trap report_exit EXIT

for stage in "${STAGES[@]}"; do
    echo
    echo "======================================================"
    echo "Stage: $stage"
    echo "======================================================"

    if (( DRY_RUN )); then
        MLBC_LIST_TASK_GROUPS=1 \
            uv run python -u "run/$stage.py"
    else
        uv run python -u "run/$stage.py"
    fi
done
