#!/usr/bin/env bash

set -euo pipefail

# ============================================================
# CUDA memory benchmark campaign orchestrator
# ============================================================
#
# Runs one campaign per mode by delegating to run_microbench.sh.
#
# Optional environment variables:
#   MODES="single_device producer_consumer explicit_copy"
#   SIZE=all
#   WARMUP=5
#   REPETITIONS=10
#   RANDOM_SEED=12345
#   LARGE_ONLY=1
#   DRY_RUN=0
#   VERBOSE=0
#
# Mode-specific filters can also be passed through:
#   ALLOCATOR, DEVICE, ACCESS_PATTERN, ACCESS_OP
#   PRODUCER, CONSUMER, COPY_DIRECTION
#
# ============================================================

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RUN_MICROBENCH="${PROJECT_ROOT}/scripts/run_microbench.sh"

MODES="${MODES:-single_device producer_consumer explicit_copy}"

if [[ ! -x "${RUN_MICROBENCH}" ]]; then
    echo "ERROR: run_microbench.sh not found or not executable:"
    echo "  ${RUN_MICROBENCH}"
    exit 1
fi

echo "============================================================"
echo " CUDA Memory Benchmark Campaigns"
echo "============================================================"
echo "Project root: ${PROJECT_ROOT}"
echo "Modes:        ${MODES}"
echo "============================================================"

for MODE_NAME in ${MODES}; do
    echo
    echo "============================================================"
    echo " Starting campaign: ${MODE_NAME}"
    echo "============================================================"

    MODE="${MODE_NAME}" "${RUN_MICROBENCH}"

    echo "============================================================"
    echo " Finished campaign: ${MODE_NAME}"
    echo "============================================================"
done

echo
echo "============================================================"
echo " All requested campaigns completed"
echo "============================================================"
