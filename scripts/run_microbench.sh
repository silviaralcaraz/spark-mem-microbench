#!/usr/bin/env bash

set -euo pipefail

# ============================================================
# CUDA memory benchmark launcher
# ============================================================

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BENCHMARK_BIN="${PROJECT_ROOT}/build/cuda_memory_bench"

BASE_RESULTS_DIR="${PROJECT_ROOT}/results"
RUN_ID="$(date +%Y%m%d-%H%M%S)"

# ------------------------------------------------------------
# Benchmark execution parameters
# ------------------------------------------------------------

WARMUP="${WARMUP:-5}"
REPETITIONS="${REPETITIONS:-10}"
RANDOM_SEED="${RANDOM_SEED:-12345}"
DRY_RUN="${DRY_RUN:-0}"
VERBOSE="${VERBOSE:-0}"

# ------------------------------------------------------------
# Experiment dimensions
#
# MODE selects one campaign family by default. Each dimension accepts:
#   - all
#   - one value
#   - comma-separated values without spaces
#
# Examples:
#   MODE=producer_consumer
#   ACCESS_OP=read,write
#   PRODUCER=cpu CONSUMER=gpu
#   SIZE=256MiB,1GiB
# ------------------------------------------------------------

MODE="${MODE:-single_device}"
ALLOCATOR="${ALLOCATOR:-all}"
DEVICE="${DEVICE:-all}"
ACCESS_PATTERN="${ACCESS_PATTERN:-all}"
ACCESS_OP="${ACCESS_OP:-all}"
PRODUCER="${PRODUCER:-all}"
CONSUMER="${CONSUMER:-all}"
COPY_DIRECTION="${COPY_DIRECTION:-all}"
TOUCH="${TOUCH:-all}"
MANAGED_POLICY="${MANAGED_POLICY:-all}"
SIZE="${SIZE:-all}"
DATA_TYPE="${DATA_TYPE:-int64}"

# Legacy compatibility: only pass --pattern when explicitly requested.
PATTERN="${PATTERN:-all}"

CAMPAIGN_NAME="${CAMPAIGN_NAME:-${MODE}}"
RUN_DIR="${BASE_RESULTS_DIR}/${RUN_ID}-${CAMPAIGN_NAME}"

CSV_FILE="${RUN_DIR}/spark_cuda_memory_bench.csv"
SUMMARY_FILE="${RUN_DIR}/summary_memory_bench.csv"
MANAGED_GPU_FILE="${RUN_DIR}/managed_gpu_summary.csv"

mkdir -p "${RUN_DIR}"

echo "============================================================"
echo " CUDA Memory Benchmark"
echo "============================================================"
echo "Project root:     ${PROJECT_ROOT}"
echo "Benchmark binary: ${BENCHMARK_BIN}"
echo "Campaign name:    ${CAMPAIGN_NAME}"
echo "Run directory:    ${RUN_DIR}"
echo
echo "Warmup:           ${WARMUP}"
echo "Repetitions:      ${REPETITIONS}"
echo "Random seed:      ${RANDOM_SEED}"
echo "Dry run:          ${DRY_RUN}"
echo "Element type:     bench::data_t (uint64_t)"
echo
echo "Mode:             ${MODE}"
echo "Allocator:        ${ALLOCATOR}"
echo "Device:           ${DEVICE}"
echo "Access pattern:   ${ACCESS_PATTERN}"
echo "Access op:        ${ACCESS_OP}"
echo "Producer:         ${PRODUCER}"
echo "Consumer:         ${CONSUMER}"
echo "Copy direction:   ${COPY_DIRECTION}"
echo "Touch:            ${TOUCH}"
echo "Managed policy:   ${MANAGED_POLICY}"
echo "Legacy pattern:   ${PATTERN}"
echo "Size:             ${SIZE}"
echo "Data type:        ${DATA_TYPE}"
echo
echo "Output CSV:       ${CSV_FILE}"
echo "============================================================"

if [[ ! -x "${BENCHMARK_BIN}" ]]; then
    echo "ERROR: benchmark binary not found or not executable:"
    echo "  ${BENCHMARK_BIN}"
    echo
    echo "Build first with:"
    echo "  cmake -S . -B build -DCMAKE_BUILD_TYPE=Release"
    echo "  cmake --build build -j"
    exit 1
fi

# ------------------------------------------------------------
# Benchmark command
# ------------------------------------------------------------

BENCH_CMD=(
    "${BENCHMARK_BIN}"
    --mode "${MODE}"
    --allocator "${ALLOCATOR}"
    --size "${SIZE}"
    --warmup "${WARMUP}"
    --repetitions "${REPETITIONS}"
    --random-seed "${RANDOM_SEED}"
    --output "${CSV_FILE}"
)

case "${MODE}" in
    single_device)
        BENCH_CMD+=(
            --device "${DEVICE}"
            --access-pattern "${ACCESS_PATTERN}"
            --access-op "${ACCESS_OP}"
            --touch "${TOUCH}"
            --managed-policy "${MANAGED_POLICY}"
        )
        ;;
    producer_consumer)
        BENCH_CMD+=(
            --producer "${PRODUCER}"
            --consumer "${CONSUMER}"
            --access-pattern "${ACCESS_PATTERN}"
        )
        ;;
    explicit_copy)
        BENCH_CMD+=(
            --copy-direction "${COPY_DIRECTION}"
        )
        ;;
    all)
        BENCH_CMD+=(
            --device "${DEVICE}"
            --access-pattern "${ACCESS_PATTERN}"
            --access-op "${ACCESS_OP}"
            --producer "${PRODUCER}"
            --consumer "${CONSUMER}"
            --copy-direction "${COPY_DIRECTION}"
            --touch "${TOUCH}"
            --managed-policy "${MANAGED_POLICY}"
        )
        ;;
    *)
        echo "ERROR: invalid MODE: ${MODE}"
        echo "Valid values: single_device, producer_consumer, explicit_copy, all"
        exit 1
        ;;
esac

if [[ "${PATTERN}" != "all" ]]; then
    BENCH_CMD+=(--pattern "${PATTERN}")
fi

if [[ "${DRY_RUN}" == "1" ]]; then
    BENCH_CMD+=(--dry-run)
fi

if [[ "${VERBOSE}" == "1" ]]; then
    BENCH_CMD+=(--verbose)
fi

# ------------------------------------------------------------
# Metadata
# ------------------------------------------------------------

{
    echo "run_id=${RUN_ID}"
    echo "campaign_name=${CAMPAIGN_NAME}"
    echo "date=$(date --iso-8601=seconds)"
    echo "hostname=$(hostname)"
    echo "user=$(whoami)"
    echo "project_root=${PROJECT_ROOT}"
    echo "benchmark_bin=${BENCHMARK_BIN}"
    echo
    echo "warmup=${WARMUP}"
    echo "repetitions=${REPETITIONS}"
    echo "random_seed=${RANDOM_SEED}"
    echo "dry_run=${DRY_RUN}"
    echo "element_type=bench::data_t"
    echo "element_type_cpp=uint64_t"

    echo
    echo "mode=${MODE}"
    echo "allocator=${ALLOCATOR}"
    echo "device=${DEVICE}"
    echo "access_pattern=${ACCESS_PATTERN}"
    echo "access_op=${ACCESS_OP}"
    echo "producer=${PRODUCER}"
    echo "consumer=${CONSUMER}"
    echo "copy_direction=${COPY_DIRECTION}"
    echo "touch=${TOUCH}"
    echo "managed_policy=${MANAGED_POLICY}"
    echo "legacy_pattern=${PATTERN}"
    echo "size=${SIZE}"
    echo "data_type=${DATA_TYPE}"
    echo
    echo "csv_file=${CSV_FILE}"
    echo "summary_file=${SUMMARY_FILE}"
    echo "managed_gpu_file=${MANAGED_GPU_FILE}"
    echo
    echo "=== benchmark command ==="
    printf "%q " "${BENCH_CMD[@]}"
    echo
    echo
    echo "=== uname -a ==="
    uname -a || true
    echo
    echo "=== lscpu ==="
    lscpu || true
    echo
    echo "=== free -h ==="
    free -h || true
    echo
    echo "=== /proc/meminfo selected ==="
    grep -E "MemTotal|MemFree|MemAvailable|SwapTotal|SwapFree|HugePages_Total|HugePages_Free|Hugepagesize" /proc/meminfo || true
    echo
    echo "=== nvidia-smi ==="
    nvidia-smi || true
    echo
    echo "=== nvcc --version ==="
    nvcc --version || true
    echo
    echo "=== git status ==="
    git -C "${PROJECT_ROOT}" status --short || true
    echo
    echo "=== git rev-parse HEAD ==="
    git -C "${PROJECT_ROOT}" rev-parse HEAD || true
} > "${RUN_DIR}/metadata.txt"

echo "Metadata saved to: ${RUN_DIR}/metadata.txt"

# ------------------------------------------------------------
# Run benchmark
# ------------------------------------------------------------

"${BENCH_CMD[@]}" | tee "${RUN_DIR}/benchmark_stdout.log"

if [[ "${DRY_RUN}" == "1" ]]; then
    echo "============================================================"
    echo " Dry run completed"
    echo "============================================================"
    echo "No benchmark CSV was generated."
    echo "Run directory:"
    echo "  ${RUN_DIR}"
    echo
    echo "Files:"
    echo "  ${RUN_DIR}/metadata.txt"
    echo "  ${RUN_DIR}/benchmark_stdout.log"
    echo "============================================================"
    exit 0
fi

echo "Benchmark CSV saved to: ${CSV_FILE}"

# ------------------------------------------------------------
# Run analysis
# ------------------------------------------------------------

python3 "${PROJECT_ROOT}/scripts/summarize_results.py" \
    --input "${CSV_FILE}" \
    --output "${SUMMARY_FILE}" \
    | tee "${RUN_DIR}/summary_stdout.log"

python3 "${PROJECT_ROOT}/scripts/plot_bandwidth.py" \
    --input "${CSV_FILE}" \
    --output-dir "${RUN_DIR}/plots/bandwidth" \
    --mode "${MODE}" \
    --large-only \
    | tee "${RUN_DIR}/plot_bandwidth_stdout.log"

case "${MODE}" in
    single_device|all)
        python3 "${PROJECT_ROOT}/scripts/inspect_managed_gpu.py" \
            --input "${CSV_FILE}" \
            --output "${MANAGED_GPU_FILE}" \
            | tee "${RUN_DIR}/managed_gpu_stdout.log"

        python3 "${PROJECT_ROOT}/scripts/plot_allocation_times.py" \
            --input "${CSV_FILE}" \
            --output-dir "${RUN_DIR}/plots/times" \
            --mode "${MODE}" \
            --pattern sequential_write \
            --large-only \
            | tee "${RUN_DIR}/plot_times_stdout.log"
        ;;&
    producer_consumer|all)
        python3 "${PROJECT_ROOT}/scripts/plot_cross_device.py" \
            --input "${CSV_FILE}" \
            --output-dir "${RUN_DIR}/plots/cross_device" \
            --mode "${MODE}" \
            | tee "${RUN_DIR}/plot_cross_device_stdout.log"
        ;;&
    explicit_copy|all)
        for TRANSFER_PATTERN in transfer_h2d transfer_d2h transfer_roundtrip; do
            python3 "${PROJECT_ROOT}/scripts/plot_allocation_times.py" \
                --input "${CSV_FILE}" \
                --output-dir "${RUN_DIR}/plots/times_${TRANSFER_PATTERN}" \
                --mode "${MODE}" \
                --pattern "${TRANSFER_PATTERN}" \
                --large-only \
                | tee "${RUN_DIR}/plot_times_${TRANSFER_PATTERN}_stdout.log"
        done
        ;;
esac

# Optional focused single-device plots, only if the scripts exist.
if [[ "${MODE}" == "single_device" || "${MODE}" == "all" ]]; then
if [[ -f "${PROJECT_ROOT}/scripts/plot_managed_prefetch_comparison.py" ]]; then
    for PLOT_SIZE in 256MiB 1GiB 2GiB 4GiB 8GiB; do
        python3 "${PROJECT_ROOT}/scripts/plot_managed_prefetch_comparison.py" \
            --input "${CSV_FILE}" \
            --output-dir "${RUN_DIR}/plots/managed_prefetch" \
            --pattern sequential_write \
            --size "${PLOT_SIZE}" \
            | tee "${RUN_DIR}/plot_managed_prefetch_${PLOT_SIZE}_stdout.log" || true
    done
fi

if [[ -f "${PROJECT_ROOT}/scripts/plot_allocator_comparison.py" ]]; then
    python3 "${PROJECT_ROOT}/scripts/plot_allocator_comparison.py" \
        --input "${CSV_FILE}" \
        --output-dir "${RUN_DIR}/plots/allocator_comparison" \
        --pattern sequential_read \
        --touch-mode warm \
        --size 1GiB \
        | tee "${RUN_DIR}/plot_allocator_seq_read_stdout.log" || true

    python3 "${PROJECT_ROOT}/scripts/plot_allocator_comparison.py" \
        --input "${CSV_FILE}" \
        --output-dir "${RUN_DIR}/plots/allocator_comparison" \
        --pattern sequential_write \
        --touch-mode warm \
        --size 1GiB \
        | tee "${RUN_DIR}/plot_allocator_seq_write_stdout.log" || true

    python3 "${PROJECT_ROOT}/scripts/plot_allocator_comparison.py" \
        --input "${CSV_FILE}" \
        --output-dir "${RUN_DIR}/plots/allocator_comparison" \
        --pattern random_read \
        --touch-mode warm \
        --size 1GiB \
        | tee "${RUN_DIR}/plot_allocator_random_read_stdout.log" || true

    python3 "${PROJECT_ROOT}/scripts/plot_allocator_comparison.py" \
        --input "${CSV_FILE}" \
        --output-dir "${RUN_DIR}/plots/allocator_comparison" \
        --pattern random_write \
        --touch-mode warm \
        --size 1GiB \
        | tee "${RUN_DIR}/plot_allocator_random_write_stdout.log" || true
fi
fi

echo "============================================================"
echo " Done"
echo "============================================================"
echo "Run directory:"
echo "  ${RUN_DIR}"
echo
echo "Main files:"
echo "  ${CSV_FILE}"
echo "  ${SUMMARY_FILE}"
echo "  ${MANAGED_GPU_FILE}"
echo "  ${RUN_DIR}/metadata.txt"
echo
echo "Logs:"
echo "  ${RUN_DIR}/benchmark_stdout.log"
echo "  ${RUN_DIR}/summary_stdout.log"
echo "  ${RUN_DIR}/managed_gpu_stdout.log"
echo
echo "Plots:"
echo "  ${RUN_DIR}/plots/bandwidth"
echo "  ${RUN_DIR}/plots/times"
echo "  ${RUN_DIR}/plots/managed_prefetch"
echo "  ${RUN_DIR}/plots/allocator_comparison"
echo "============================================================"