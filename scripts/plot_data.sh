#!/usr/bin/env bash

set -euo pipefail

# ============================================================
# Plot-only helper for an existing benchmark run directory
# ============================================================
#
# Usage:
#   ./scripts/plot_data.sh <run_directory>
#
# Example:
#   ./scripts/plot_data.sh results/20260518-121017
#
# Optional environment variables:
#   LARGE_ONLY=1              only plot sizes >= 16 MiB
#   PLOT_ALL_TIMES=1          generate time plots for all patterns
#   PYTHON=python3            Python executable
#
# ============================================================

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

PYTHON="${PYTHON:-python3}"
LARGE_ONLY="${LARGE_ONLY:-1}"
PLOT_ALL_TIMES="${PLOT_ALL_TIMES:-1}"

if [[ $# -ne 1 ]]; then
    echo "Usage:"
    echo "  $0 <run_directory>"
    echo
    echo "Example:"
    echo "  $0 results/20260518-121017"
    exit 1
fi

RUN_DIR="$1"

# Accept both absolute and relative paths.
if [[ "${RUN_DIR}" != /* ]]; then
    RUN_DIR="${PROJECT_ROOT}/${RUN_DIR}"
fi

CSV_FILE="${RUN_DIR}/spark_cuda_memory_bench.csv"

if [[ ! -d "${RUN_DIR}" ]]; then
    echo "ERROR: run directory does not exist:"
    echo "  ${RUN_DIR}"
    exit 1
fi

if [[ ! -f "${CSV_FILE}" ]]; then
    echo "ERROR: benchmark CSV not found:"
    echo "  ${CSV_FILE}"
    exit 1
fi

echo "============================================================"
echo " Plot CUDA Memory Benchmark Data"
echo "============================================================"
echo "Project root: ${PROJECT_ROOT}"
echo "Run dir:      ${RUN_DIR}"
echo "CSV file:     ${CSV_FILE}"
echo "Python:       ${PYTHON}"
echo "Large only:   ${LARGE_ONLY}"
echo "All times:    ${PLOT_ALL_TIMES}"
echo "============================================================"

LARGE_ONLY_ARGS=()
if [[ "${LARGE_ONLY}" == "1" ]]; then
    LARGE_ONLY_ARGS+=(--large-only)
fi

# ------------------------------------------------------------
# Bandwidth plots
# ------------------------------------------------------------

"${PYTHON}" "${PROJECT_ROOT}/scripts/plot_bandwidth.py" \
    --input "${CSV_FILE}" \
    --output-dir "${RUN_DIR}/plots/bandwidth" \
    "${LARGE_ONLY_ARGS[@]}" \
    | tee "${RUN_DIR}/plot_bandwidth_stdout.log"

# ------------------------------------------------------------
# Time plots
# ------------------------------------------------------------

if [[ "${PLOT_ALL_TIMES}" == "1" ]]; then
    TIME_PATTERNS=(
        sequential_write
        sequential_read
        random_read
        random_write
        transfer_h2d
        transfer_d2h
        transfer_roundtrip
    )

    for PATTERN in "${TIME_PATTERNS[@]}"; do
        "${PYTHON}" "${PROJECT_ROOT}/scripts/plot_allocation_times.py" \
            --input "${CSV_FILE}" \
            --output-dir "${RUN_DIR}/plots/times_${PATTERN}" \
            --pattern "${PATTERN}" \
            "${LARGE_ONLY_ARGS[@]}" \
            | tee "${RUN_DIR}/plot_times_${PATTERN}_stdout.log" || true
    done
else
    "${PYTHON}" "${PROJECT_ROOT}/scripts/plot_allocation_times.py" \
        --input "${CSV_FILE}" \
        --output-dir "${RUN_DIR}/plots/times" \
        --pattern sequential_write \
        "${LARGE_ONLY_ARGS[@]}" \
        | tee "${RUN_DIR}/plot_times_stdout.log"
fi

# ------------------------------------------------------------
# Optional focused plots
# ------------------------------------------------------------

if [[ -f "${PROJECT_ROOT}/scripts/plot_managed_prefetch_comparison.py" ]]; then
    for PLOT_SIZE in 256MiB 1GiB 2GiB 4GiB 8GiB; do
        "${PYTHON}" "${PROJECT_ROOT}/scripts/plot_managed_prefetch_comparison.py" \
            --input "${CSV_FILE}" \
            --output-dir "${RUN_DIR}/plots/managed_prefetch" \
            --pattern sequential_write \
            --size "${PLOT_SIZE}" \
            | tee "${RUN_DIR}/plot_managed_prefetch_${PLOT_SIZE}_stdout.log" || true
    done
fi

if [[ -f "${PROJECT_ROOT}/scripts/plot_allocator_comparison.py" ]]; then
    for PATTERN in sequential_read sequential_write random_read random_write; do
        "${PYTHON}" "${PROJECT_ROOT}/scripts/plot_allocator_comparison.py" \
            --input "${CSV_FILE}" \
            --output-dir "${RUN_DIR}/plots/allocator_comparison" \
            --pattern "${PATTERN}" \
            --touch-mode warm \
            --size 1GiB \
            | tee "${RUN_DIR}/plot_allocator_${PATTERN}_stdout.log" || true
    done
fi

echo "============================================================"
echo " Plotting completed"
echo "============================================================"
echo "Plots:"
echo "  ${RUN_DIR}/plots/bandwidth"
echo "  ${RUN_DIR}/plots/times_*"
echo "  ${RUN_DIR}/plots/managed_prefetch"
echo "  ${RUN_DIR}/plots/allocator_comparison"
echo "============================================================"