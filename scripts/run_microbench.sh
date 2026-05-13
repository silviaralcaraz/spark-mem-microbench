#!/usr/bin/env bash

set -euo pipefail

# ============================================================
# Default CUDA memory benchmark launcher
# ============================================================

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BENCHMARK_BIN="${PROJECT_ROOT}/build/cuda_memory_bench"

BASE_RESULTS_DIR="${PROJECT_ROOT}/results"
RUN_ID="$(date +%Y%m%d-%H%M%S)"
RUN_DIR="${BASE_RESULTS_DIR}/${RUN_ID}"

CSV_FILE="${RUN_DIR}/spark_cuda_memory_bench.csv"
SUMMARY_FILE="${RUN_DIR}/summary_memory_bench.csv"
MANAGED_GPU_FILE="${RUN_DIR}/managed_gpu_summary.csv"

WARMUP="${WARMUP:-5}"
REPETITIONS="${REPETITIONS:-10}"

mkdir -p "${RUN_DIR}"

echo "============================================================"
echo " CUDA Memory Benchmark"
echo "============================================================"
echo "Project root:     ${PROJECT_ROOT}"
echo "Benchmark binary: ${BENCHMARK_BIN}"
echo "Run directory:    ${RUN_DIR}"
echo "Warmup:           ${WARMUP}"
echo "Repetitions:      ${REPETITIONS}"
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
# Metadata
# ------------------------------------------------------------

{
    echo "run_id=${RUN_ID}"
    echo "date=$(date --iso-8601=seconds)"
    echo "hostname=$(hostname)"
    echo "user=$(whoami)"
    echo "project_root=${PROJECT_ROOT}"
    echo "benchmark_bin=${BENCHMARK_BIN}"
    echo "warmup=${WARMUP}"
    echo "repetitions=${REPETITIONS}"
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

"${BENCHMARK_BIN}" \
    --warmup "${WARMUP}" \
    --repetitions "${REPETITIONS}" \
    --output "${CSV_FILE}" \
    | tee "${RUN_DIR}/benchmark_stdout.log"

echo "Benchmark CSV saved to: ${CSV_FILE}"

# ------------------------------------------------------------
# Run analysis
# ------------------------------------------------------------

python3 "${PROJECT_ROOT}/scripts/summarize_results.py" \
    --input "${CSV_FILE}" \
    --output "${SUMMARY_FILE}" \
    | tee "${RUN_DIR}/summary_stdout.log"

python3 "${PROJECT_ROOT}/scripts/inspect_managed_gpu.py" \
    --input "${CSV_FILE}" \
    --output "${MANAGED_GPU_FILE}" \
    | tee "${RUN_DIR}/managed_gpu_stdout.log"

python3 "${PROJECT_ROOT}/scripts/plot_bandwidth.py" \
    --input "${CSV_FILE}" \
    --output-dir "${RUN_DIR}/plots/bandwidth" \
    --large-only \
    | tee "${RUN_DIR}/plot_bandwidth_stdout.log"

python3 "${PROJECT_ROOT}/scripts/plot_allocation_times.py" \
    --input "${CSV_FILE}" \
    --output-dir "${RUN_DIR}/plots/times" \
    --pattern sequential_write \
    --large-only \
    | tee "${RUN_DIR}/plot_times_stdout.log"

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
echo "Plots:"
echo "  ${RUN_DIR}/plots/bandwidth"
echo "  ${RUN_DIR}/plots/times"
echo "============================================================"