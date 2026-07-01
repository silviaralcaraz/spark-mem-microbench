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
#   MODE=auto                 all, single_device, producer_consumer, explicit_copy, or auto
#   LARGE_ONLY=1              only plot sizes >= 16 MiB
#   PLOT_ALL_TIMES=1          generate time plots for all patterns relevant to MODE
#   PYTHON=python3            Python executable
#
# ============================================================

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

PYTHON="${PYTHON:-python3}"
MODE="${MODE:-auto}"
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
METADATA_FILE="${RUN_DIR}/metadata.txt"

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

if [[ "${MODE}" == "auto" && -f "${METADATA_FILE}" ]]; then
    DETECTED_MODE="$(sed -n 's/^mode=//p' "${METADATA_FILE}" | head -n 1)"
    MODE="${DETECTED_MODE:-all}"
fi

if [[ "${MODE}" == "auto" ]]; then
    MODE="all"
fi

echo "============================================================"
echo " Plot CUDA Memory Benchmark Data"
echo "============================================================"
echo "Project root: ${PROJECT_ROOT}"
echo "Run dir:      ${RUN_DIR}"
echo "CSV file:     ${CSV_FILE}"
echo "Python:       ${PYTHON}"
echo "Mode:         ${MODE}"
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
    --mode "${MODE}" \
    "${LARGE_ONLY_ARGS[@]}" \
    | tee "${RUN_DIR}/plot_bandwidth_stdout.log"

# ------------------------------------------------------------
# Mode-specific plots
# ------------------------------------------------------------

TIME_PATTERNS=()
case "${MODE}" in
    single_device)
        TIME_PATTERNS=(sequential_write sequential_read random_read random_write)
        ;;
    explicit_copy)
        TIME_PATTERNS=(transfer_h2d transfer_d2h transfer_roundtrip)
        ;;
    all)
        TIME_PATTERNS=(
            sequential_write
            sequential_read
            random_read
            random_write
            transfer_h2d
            transfer_d2h
            transfer_roundtrip
        )
        ;;
    producer_consumer)
        TIME_PATTERNS=()
        ;;
    *)
        echo "ERROR: invalid MODE: ${MODE}"
        echo "Valid values: auto, all, single_device, producer_consumer, explicit_copy"
        exit 1
        ;;
esac

if [[ "${MODE}" == "producer_consumer" || "${MODE}" == "all" ]]; then
    "${PYTHON}" "${PROJECT_ROOT}/scripts/plot_cross_device.py" \
        --input "${CSV_FILE}" \
        --output-dir "${RUN_DIR}/plots/cross_device" \
        --mode "${MODE}" \
        | tee "${RUN_DIR}/plot_cross_device_stdout.log"
fi

if [[ "${PLOT_ALL_TIMES}" == "1" ]]; then
    for PATTERN in "${TIME_PATTERNS[@]}"; do
        "${PYTHON}" "${PROJECT_ROOT}/scripts/plot_allocation_times.py" \
            --input "${CSV_FILE}" \
            --output-dir "${RUN_DIR}/plots/times_${PATTERN}" \
            --mode "${MODE}" \
            --pattern "${PATTERN}" \
            "${LARGE_ONLY_ARGS[@]}" \
            | tee "${RUN_DIR}/plot_times_${PATTERN}_stdout.log" || true
    done
else
    if [[ "${MODE}" == "explicit_copy" ]]; then
        DEFAULT_PATTERN="transfer_h2d"
    else
        DEFAULT_PATTERN="sequential_write"
    fi

    "${PYTHON}" "${PROJECT_ROOT}/scripts/plot_allocation_times.py" \
        --input "${CSV_FILE}" \
        --output-dir "${RUN_DIR}/plots/times" \
        --mode "${MODE}" \
        --pattern "${DEFAULT_PATTERN}" \
        "${LARGE_ONLY_ARGS[@]}" \
        | tee "${RUN_DIR}/plot_times_stdout.log"
fi

# ------------------------------------------------------------
# Optional focused single-device plots
# ------------------------------------------------------------

if [[ "${MODE}" == "single_device" || "${MODE}" == "all" ]]; then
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