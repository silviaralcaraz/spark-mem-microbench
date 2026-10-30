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
LARGE_ONLY="${LARGE_ONLY:-1}"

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
CPU_THREADS="${CPU_THREADS:-1}"
ACCESS_REPEATS="${ACCESS_REPEATS:-1}"
CPU_READ_KERNEL="${CPU_READ_KERNEL:-scalar}"
RANDOM_KERNEL="${RANDOM_KERNEL:-shuffle}"
POINTER_CHASE_CHAINS="${POINTER_CHASE_CHAINS:-auto}"
POINTER_CHASE_LAYOUT="${POINTER_CHASE_LAYOUT:-global}"
POINTER_CHASE_CHUNK_SIZE="${POINTER_CHASE_CHUNK_SIZE:-256MiB}"
ACCESS_PATTERN="${ACCESS_PATTERN:-all}"
ACCESS_OP="${ACCESS_OP:-all}"
PRODUCER="${PRODUCER:-all}"
CONSUMER="${CONSUMER:-all}"
COPY_DIRECTION="${COPY_DIRECTION:-all}"
COPY_BUFFER_MODE="${COPY_BUFFER_MODE:-all}"
TOUCH="${TOUCH:-all}"
MANAGED_POLICY="${MANAGED_POLICY:-all}"
SIZE="${SIZE:-all}"
DATA_TYPE="${DATA_TYPE:-int64}"


CAMPAIGN_NAME="${CAMPAIGN_NAME:-${MODE}}"
if [[ -n "${RESULTS_DIR:-}" ]]; then
    RUN_DIR="${RESULTS_DIR}"
else
    RUN_DIR="${BASE_RESULTS_DIR}/${RUN_ID}-${CAMPAIGN_NAME}"
fi

CSV_FILE="${RUN_DIR}/spark_cuda_memory_bench.csv"
SUMMARY_FILE="${RUN_DIR}/summary_memory_bench.csv"
MANAGED_GPU_FILE="${RUN_DIR}/managed_gpu_summary.csv"

mkdir -p "${RUN_DIR}"

has_cpu_thread_sweep()
{
    local csv_file="$1"

    [[ -f "${csv_file}" ]] || return 1

    awk -F, '
        NR == 1 {
            for (i = 1; i <= NF; ++i) {
                if ($i == "cpu_threads") {
                    col = i
                }
            }
            if (col == 0) {
                exit 1
            }
            next
        }
        col > 0 && ($col + 0) > 0 {
            seen[$col + 0] = 1
        }
        END {
            count = 0
            for (value in seen) {
                ++count
            }
            exit(count > 1 ? 0 : 1)
        }
    ' "${csv_file}"
}

has_access_repeat_sweep()
{
    local csv_file="$1"

    [[ -f "${csv_file}" ]] || return 1

    awk -F, '
        NR == 1 {
            for (i = 1; i <= NF; ++i) {
                if ($i == "access_repeats") {
                    col = i
                }
            }
            if (col == 0) {
                exit 1
            }
            next
        }
        col > 0 && ($col + 0) > 0 {
            seen[$col + 0] = 1
        }
        END {
            count = 0
            for (value in seen) {
                ++count
            }
            exit(count > 1 ? 0 : 1)
        }
    ' "${csv_file}"
}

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
echo "Large-only plots: ${LARGE_ONLY}"
echo "Element type:     bench::data_t (uint64_t)"
echo
echo "Mode:             ${MODE}"
echo "Allocator:        ${ALLOCATOR}"
echo "Device:           ${DEVICE}"
echo "CPU threads:      ${CPU_THREADS}"
echo "Access repeats:    ${ACCESS_REPEATS}"
echo "CPU read kernel:  ${CPU_READ_KERNEL}"
echo "Random kernel:    ${RANDOM_KERNEL}"
echo "Pointer chains:   ${POINTER_CHASE_CHAINS}"
echo "Pointer layout:   ${POINTER_CHASE_LAYOUT}"
echo "Chunk size:       ${POINTER_CHASE_CHUNK_SIZE} (ignored for global)"
echo "Access pattern:   ${ACCESS_PATTERN}"
echo "Access op:        ${ACCESS_OP}"
echo "Producer:         ${PRODUCER}"
echo "Consumer:         ${CONSUMER}"
echo "Copy direction:   ${COPY_DIRECTION}"
echo "Touch:            ${TOUCH}"
echo "Managed policy:   ${MANAGED_POLICY}"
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
    --cpu-threads "${CPU_THREADS}"
    --access-repeats "${ACCESS_REPEATS}"
    --cpu-read-kernel "${CPU_READ_KERNEL}"
    --random-kernel "${RANDOM_KERNEL}"
    --pointer-chase-chains "${POINTER_CHASE_CHAINS}"
    --pointer-chase-layout "${POINTER_CHASE_LAYOUT}"
    --pointer-chase-chunk-size "${POINTER_CHASE_CHUNK_SIZE}"
    --allocator "${ALLOCATOR}"
    --size "${SIZE}"
    --warmup "${WARMUP}"
    --repetitions "${REPETITIONS}"
    --random-seed "${RANDOM_SEED}"
    --output "${CSV_FILE}"
)

if [[ "${RANDOM_KERNEL}" == *chase* || "${RANDOM_KERNEL}" == "all" ]]; then
    BENCH_CMD+=(--pointer-chase-info-output "${CSV_FILE}.pointer_chase.jsonl")
fi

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
            --copy-buffer-mode "${COPY_BUFFER_MODE}"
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
            --copy-buffer-mode "${COPY_BUFFER_MODE}"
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


if [[ "${DRY_RUN}" == "1" ]]; then
    BENCH_CMD+=(--dry-run)
fi

if [[ "${VERBOSE}" == "1" ]]; then
    BENCH_CMD+=(--verbose)
fi

LARGE_ONLY_ARGS=()
if [[ "${LARGE_ONLY}" == "1" ]]; then
    LARGE_ONLY_ARGS+=(--large-only)
fi

should_run_managed_gpu_inspection()
{
    [[ "${ALLOCATOR}" == "all" || "${ALLOCATOR}" == *cudaMallocManaged* ]] || return 1
    [[ "${DEVICE}" == "all" || "${DEVICE}" == *gpu* ]] || return 1
    [[ "${SIZE}" == "all" || "${SIZE}" == *256MiB* || "${SIZE}" == *1GiB* ]] || return 1
    return 0
}

single_device_time_patterns()
{
    local patterns=()
    local orders=()
    local ops=()

    case "${ACCESS_PATTERN}" in
        all) orders=(sequential random) ;;
        *) IFS=',' read -r -a orders <<< "${ACCESS_PATTERN}" ;;
    esac

    case "${ACCESS_OP}" in
        all) ops=(write read) ;;
        *) IFS=',' read -r -a ops <<< "${ACCESS_OP}" ;;
    esac

    for order in "${orders[@]}"; do
        for op in "${ops[@]}"; do
            patterns+=("${order}_${op}")
        done
    done

    printf '%s\n' "${patterns[@]}"
}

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
    echo "large_only=${LARGE_ONLY}"
    echo "element_type=bench::data_t"
    echo "element_type_cpp=uint64_t"

    echo
    echo "mode=${MODE}"
    echo "allocator=${ALLOCATOR}"
    echo "device=${DEVICE}"
    echo "cpu_threads=${CPU_THREADS}"
    echo "access_repeats=${ACCESS_REPEATS}"
    echo "cpu_read_kernel=${CPU_READ_KERNEL}"
    echo "random_kernel=${RANDOM_KERNEL}"
    echo "pointer_chase_chains=${POINTER_CHASE_CHAINS}"
    echo "pointer_chase_layout=${POINTER_CHASE_LAYOUT}"
    echo "pointer_chase_chunk_size=${POINTER_CHASE_CHUNK_SIZE}"
    echo "omp_places=${OMP_PLACES:-}"
    echo "omp_proc_bind=${OMP_PROC_BIND:-}"
    echo "omp_dynamic=${OMP_DYNAMIC:-}"
    echo "gomp_cpu_affinity=${GOMP_CPU_AFFINITY:-}"
    echo "access_pattern=${ACCESS_PATTERN}"
    echo "access_op=${ACCESS_OP}"
    echo "producer=${PRODUCER}"
    echo "consumer=${CONSUMER}"
    echo "copy_direction=${COPY_DIRECTION}"
    echo "copy_buffer_mode=${COPY_BUFFER_MODE}"
    echo "touch=${TOUCH}"
    echo "managed_policy=${MANAGED_POLICY}"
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
    "${LARGE_ONLY_ARGS[@]}" \
    | tee "${RUN_DIR}/plot_bandwidth_stdout.log"

case "${MODE}" in
    single_device|all)
        if should_run_managed_gpu_inspection; then
            python3 "${PROJECT_ROOT}/scripts/inspect_managed_gpu.py" \
                --input "${CSV_FILE}" \
                --output "${MANAGED_GPU_FILE}" \
                | tee "${RUN_DIR}/managed_gpu_stdout.log"
        else
            echo "Skipping managed GPU inspection for this focused campaign." \
                | tee "${RUN_DIR}/managed_gpu_stdout.log"
        fi

        while IFS= read -r TIME_PATTERN; do
            python3 "${PROJECT_ROOT}/scripts/plot_allocation_times.py" \
                --input "${CSV_FILE}" \
                --output-dir "${RUN_DIR}/plots/times_${TIME_PATTERN}" \
                --mode "${MODE}" \
                --pattern "${TIME_PATTERN}" \
                "${LARGE_ONLY_ARGS[@]}" \
                | tee "${RUN_DIR}/plot_times_${TIME_PATTERN}_stdout.log"
        done < <(single_device_time_patterns)
        ;;&
    producer_consumer|all)
        python3 "${PROJECT_ROOT}/scripts/plot_cross_device.py" \
            --input "${CSV_FILE}" \
            --output-dir "${RUN_DIR}/plots/cross_device" \
            --mode "${MODE}" \
            | tee "${RUN_DIR}/plot_cross_device_stdout.log"
        ;;&
    explicit_copy|all)
        for TRANSFER_PATTERN in copy_h2d copy_d2h copy_roundtrip copy_h2d_gpu_read; do
            python3 "${PROJECT_ROOT}/scripts/plot_allocation_times.py" \
                --input "${CSV_FILE}" \
                --output-dir "${RUN_DIR}/plots/times_${TRANSFER_PATTERN}" \
                --mode "${MODE}" \
                --pattern "${TRANSFER_PATTERN}" \
                "${LARGE_ONLY_ARGS[@]}" \
                | tee "${RUN_DIR}/plot_times_${TRANSFER_PATTERN}_stdout.log"
        done
        ;;
esac

# Optional focused single-device plots, only if the scripts exist.
if [[ "${MODE}" == "single_device" || "${MODE}" == "all" ]]; then
if [[ -f "${PROJECT_ROOT}/scripts/plot_cpu_threads.py" ]] && has_cpu_thread_sweep "${SUMMARY_FILE}"; then
    python3 "${PROJECT_ROOT}/scripts/plot_cpu_threads.py" \
        --input "${SUMMARY_FILE}" \
        --output-dir "${RUN_DIR}/plots/multithreading" \
        | tee "${RUN_DIR}/plot_cpu_threads_stdout.log"
else
    echo "Skipping CPU multithreading plots: cpu_threads sweep not found." \
        | tee "${RUN_DIR}/plot_cpu_threads_stdout.log"
fi

if [[ -f "${PROJECT_ROOT}/scripts/plot_access_repeats.py" ]] && has_access_repeat_sweep "${SUMMARY_FILE}"; then
    python3 "${PROJECT_ROOT}/scripts/plot_access_repeats.py" \
        --input "${SUMMARY_FILE}" \
        --output-dir "${RUN_DIR}/plots/access_repeats" \
        | tee "${RUN_DIR}/plot_access_repeats_stdout.log"
else
    echo "Skipping access-repeat plots: access_repeats sweep not found." \
        | tee "${RUN_DIR}/plot_access_repeats_stdout.log"
fi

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
if [[ -d "${RUN_DIR}/plots" ]]; then
    find "${RUN_DIR}/plots" -mindepth 1 -maxdepth 2 -type d | sort | sed 's#^#  #'
else
    echo "  No plot directories were created."
fi
echo "============================================================"
