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
#   CAMPAIGN_NAME=cache_ladder
#
# Mode-specific filters can also be passed through:
#   ALLOCATOR, DEVICE, ACCESS_PATTERN, ACCESS_OP
#   PRODUCER, CONSUMER, COPY_DIRECTION
#
# ============================================================

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RUN_MICROBENCH="${PROJECT_ROOT}/scripts/run_microbench.sh"
MERGE_SUMMARIES="${PROJECT_ROOT}/scripts/merge_campaign_summaries.py"
BASE_RESULTS_DIR="${PROJECT_ROOT}/results"
RUN_ID="$(date +%Y%m%d-%H%M%S)"

MODES="${MODES:-single_device producer_consumer explicit_copy}"
CAMPAIGN_NAME="${CAMPAIGN_NAME:-campaign}"
CAMPAIGN_DIR="${BASE_RESULTS_DIR}/${RUN_ID}-${CAMPAIGN_NAME}"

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
echo "Campaign dir: ${CAMPAIGN_DIR}"
echo "============================================================"

mkdir -p "${CAMPAIGN_DIR}"

for MODE_NAME in ${MODES}; do
    MODE_RESULTS_DIR="${CAMPAIGN_DIR}/${MODE_NAME}"
    echo
    echo "============================================================"
    echo " Starting campaign: ${MODE_NAME}"
    echo " Output: ${MODE_RESULTS_DIR}"
    echo "============================================================"

    MODE="${MODE_NAME}" \
        CAMPAIGN_NAME="${CAMPAIGN_NAME}" \
        RESULTS_DIR="${MODE_RESULTS_DIR}" \
        "${RUN_MICROBENCH}"

    echo "============================================================"
    echo " Finished campaign: ${MODE_NAME}"
    echo "============================================================"
done

if [[ "${DRY_RUN:-0}" != "1" ]]; then
    echo
    echo "============================================================"
    echo " Building campaign-level summary"
    echo "============================================================"
    python3 "${MERGE_SUMMARIES}" \
        --campaign-dir "${CAMPAIGN_DIR}" \
        --output "${CAMPAIGN_DIR}/summary_memory_bench.csv"
else
    echo
    echo "Skipping campaign-level summary for dry run."
fi

echo
echo "============================================================"
echo " All requested campaigns completed"
echo " Campaign directory:"
echo "   ${CAMPAIGN_DIR}"
if [[ "${DRY_RUN:-0}" != "1" ]]; then
    echo " Campaign summary:"
    echo "   ${CAMPAIGN_DIR}/summary_memory_bench.csv"
fi
echo "============================================================"
