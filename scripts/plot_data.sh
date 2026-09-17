#!/usr/bin/env bash

set -euo pipefail

# ============================================================
# Plot-only helper for existing benchmark results
# ============================================================
#
# Usage:
#   ./scripts/plot_data.sh <run_directory_or_campaign_directory>
#
# Examples:
#   ./scripts/plot_data.sh results/20260518-121017-single_device
#   ./scripts/plot_data.sh results/20260703-103830-cache_ladder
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

if [[ $# -ne 1 ]]; then
    echo "Usage:"
    echo "  $0 <run_directory_or_campaign_directory>"
    echo
    echo "Examples:"
    echo "  $0 results/20260518-121017-single_device"
    echo "  $0 results/20260703-103830-cache_ladder"
    exit 1
fi

RUN_DIR="$1"

# Accept both absolute and relative paths.
if [[ "${RUN_DIR}" != /* ]]; then
    RUN_DIR="${PROJECT_ROOT}/${RUN_DIR}"
fi

if [[ ! -d "${RUN_DIR}" ]]; then
    echo "ERROR: directory does not exist:"
    echo "  ${RUN_DIR}"
    exit 1
fi

LARGE_ONLY_ARGS=()
if [[ "${LARGE_ONLY}" == "1" ]]; then
    LARGE_ONLY_ARGS+=(--large-only)
fi

resolve_mode()
{
    local run_dir="$1"
    local requested_mode="$2"
    local metadata_file="${run_dir}/metadata.txt"
    local resolved_mode="${requested_mode}"

    if [[ "${resolved_mode}" == "auto" && -f "${metadata_file}" ]]; then
        local detected_mode
        detected_mode="$(sed -n 's/^mode=//p' "${metadata_file}" | head -n 1)"
        resolved_mode="${detected_mode:-all}"
    fi

    if [[ "${resolved_mode}" == "auto" ]]; then
        resolved_mode="all"
    fi

    printf '%s\n' "${resolved_mode}"
}

plot_run_dir()
{
    local run_dir="$1"
    local requested_mode="$2"
    local csv_file="${run_dir}/spark_cuda_memory_bench.csv"
    local summary_file="${run_dir}/summary_memory_bench.csv"
    local mode

    if [[ ! -f "${csv_file}" ]]; then
        echo "ERROR: benchmark CSV not found:"
        echo "  ${csv_file}"
        return 1
    fi

    mode="$(resolve_mode "${run_dir}" "${requested_mode}")"

    echo "============================================================"
    echo " Plot CUDA Memory Benchmark Data"
    echo "============================================================"
    echo "Project root: ${PROJECT_ROOT}"
    echo "Run dir:      ${run_dir}"
    echo "CSV file:     ${csv_file}"
    echo "Python:       ${PYTHON}"
    echo "Mode:         ${mode}"
    echo "Large only:   ${LARGE_ONLY}"
    echo "All times:    ${PLOT_ALL_TIMES}"
    echo "============================================================"

    # ------------------------------------------------------------
    # Bandwidth plots
    # ------------------------------------------------------------

    "${PYTHON}" "${PROJECT_ROOT}/scripts/plot_bandwidth.py" \
        --input "${csv_file}" \
        --output-dir "${run_dir}/plots/bandwidth" \
        --mode "${mode}" \
        "${LARGE_ONLY_ARGS[@]}" \
        | tee "${run_dir}/plot_bandwidth_stdout.log"

    # ------------------------------------------------------------
    # Mode-specific plots
    # ------------------------------------------------------------

    local time_patterns=()
    case "${mode}" in
        single_device)
            time_patterns=(sequential_write sequential_read random_read random_write)
            ;;
        explicit_copy)
            time_patterns=(copy_h2d copy_d2h copy_roundtrip copy_h2d_gpu_read)
            ;;
        all)
            time_patterns=(
                sequential_write
                sequential_read
                random_read
                random_write
                copy_h2d
                copy_d2h
                copy_roundtrip
                copy_h2d_gpu_read
            )
            ;;
        producer_consumer)
            time_patterns=()
            ;;
        *)
            echo "ERROR: invalid MODE: ${mode}"
            echo "Valid values: auto, all, single_device, producer_consumer, explicit_copy"
            return 1
            ;;
    esac

    if [[ "${mode}" == "producer_consumer" || "${mode}" == "all" ]]; then
        "${PYTHON}" "${PROJECT_ROOT}/scripts/plot_cross_device.py" \
            --input "${csv_file}" \
            --output-dir "${run_dir}/plots/cross_device" \
            --mode "${mode}" \
            | tee "${run_dir}/plot_cross_device_stdout.log"
    fi

    if [[ "${PLOT_ALL_TIMES}" == "1" ]]; then
        local pattern
        for pattern in "${time_patterns[@]}"; do
            "${PYTHON}" "${PROJECT_ROOT}/scripts/plot_allocation_times.py" \
                --input "${csv_file}" \
                --output-dir "${run_dir}/plots/times_${pattern}" \
                --mode "${mode}" \
                --pattern "${pattern}" \
                "${LARGE_ONLY_ARGS[@]}" \
                | tee "${run_dir}/plot_times_${pattern}_stdout.log"
        done
    else
        local default_pattern
        if [[ "${mode}" == "explicit_copy" ]]; then
            default_pattern="copy_h2d"
        else
            default_pattern="sequential_write"
        fi

        "${PYTHON}" "${PROJECT_ROOT}/scripts/plot_allocation_times.py" \
            --input "${csv_file}" \
            --output-dir "${run_dir}/plots/times" \
            --mode "${mode}" \
            --pattern "${default_pattern}" \
            "${LARGE_ONLY_ARGS[@]}" \
            | tee "${run_dir}/plot_times_stdout.log"
    fi

    # ------------------------------------------------------------
    # Optional focused single-device plots
    # ------------------------------------------------------------

    if [[ "${mode}" == "single_device" || "${mode}" == "all" ]]; then
    if [[ -f "${PROJECT_ROOT}/scripts/plot_cpu_threads.py" ]] && has_cpu_thread_sweep "${summary_file}"; then
        "${PYTHON}" "${PROJECT_ROOT}/scripts/plot_cpu_threads.py" \
            --input "${summary_file}" \
            --output-dir "${run_dir}/plots/multithreading" \
            | tee "${run_dir}/plot_cpu_threads_stdout.log"
    else
        echo "Skipping CPU multithreading plots: cpu_threads sweep not found." \
            | tee "${run_dir}/plot_cpu_threads_stdout.log"
    fi

    if [[ -f "${PROJECT_ROOT}/scripts/plot_access_repeats.py" ]] && has_access_repeat_sweep "${summary_file}"; then
        "${PYTHON}" "${PROJECT_ROOT}/scripts/plot_access_repeats.py" \
            --input "${summary_file}" \
            --output-dir "${run_dir}/plots/access_repeats" \
            | tee "${run_dir}/plot_access_repeats_stdout.log"
    else
        echo "Skipping access-repeat plots: access_repeats sweep not found." \
            | tee "${run_dir}/plot_access_repeats_stdout.log"
    fi

    if [[ -f "${PROJECT_ROOT}/scripts/plot_managed_prefetch_comparison.py" ]]; then
        local plot_size
        for plot_size in 256MiB 1GiB 2GiB 4GiB 8GiB; do
            "${PYTHON}" "${PROJECT_ROOT}/scripts/plot_managed_prefetch_comparison.py" \
                --input "${csv_file}" \
                --output-dir "${run_dir}/plots/managed_prefetch" \
                --pattern sequential_write \
                --size "${plot_size}" \
                | tee "${run_dir}/plot_managed_prefetch_${plot_size}_stdout.log" || true
        done
    fi

    if [[ -f "${PROJECT_ROOT}/scripts/plot_allocator_comparison.py" ]]; then
        local allocator_pattern
        for allocator_pattern in sequential_read sequential_write random_read random_write; do
            "${PYTHON}" "${PROJECT_ROOT}/scripts/plot_allocator_comparison.py" \
                --input "${csv_file}" \
                --output-dir "${run_dir}/plots/allocator_comparison" \
                --pattern "${allocator_pattern}" \
                --touch-mode warm \
                --size 1GiB \
                | tee "${run_dir}/plot_allocator_${allocator_pattern}_stdout.log" || true
        done
    fi
    fi

    echo "============================================================"
    echo " Plotting completed"
    echo "============================================================"
    echo "Plots:"
    if [[ -d "${run_dir}/plots" ]]; then
        find "${run_dir}/plots" -mindepth 1 -maxdepth 2 -type d | sort | sed 's#^#  #'
    else
        echo "  No plot directories were created."
    fi
    echo "============================================================"
}

collect_campaign_run_dirs()
{
    local campaign_dir="$1"
    local requested_mode="$2"
    local mode_name
    local candidate
    local found=0

    if [[ "${requested_mode}" != "auto" && "${requested_mode}" != "all" ]]; then
        candidate="${campaign_dir}/${requested_mode}"
        if [[ -f "${candidate}/spark_cuda_memory_bench.csv" ]]; then
            printf '%s\n' "${candidate}"
            return 0
        fi
        return 1
    fi

    for mode_name in single_device producer_consumer explicit_copy; do
        candidate="${campaign_dir}/${mode_name}"
        if [[ -f "${candidate}/spark_cuda_memory_bench.csv" ]]; then
            printf '%s\n' "${candidate}"
            found=1
        fi
    done

    # Include any extra run-like child directories, while keeping the known modes first.
    while IFS= read -r candidate; do
        case "${candidate}" in
            "${campaign_dir}/single_device"|"${campaign_dir}/producer_consumer"|"${campaign_dir}/explicit_copy")
                continue
                ;;
        esac
        printf '%s\n' "${candidate}"
        found=1
    done < <(find "${campaign_dir}" -mindepth 2 -maxdepth 2 -name spark_cuda_memory_bench.csv -printf '%h\n' | sort)

    [[ "${found}" == "1" ]]
}

CSV_FILE="${RUN_DIR}/spark_cuda_memory_bench.csv"

if [[ -f "${CSV_FILE}" ]]; then
    plot_run_dir "${RUN_DIR}" "${MODE}"
    exit 0
fi

mapfile -t CAMPAIGN_RUN_DIRS < <(collect_campaign_run_dirs "${RUN_DIR}" "${MODE}" || true)

if [[ "${#CAMPAIGN_RUN_DIRS[@]}" -eq 0 ]]; then
    echo "ERROR: no benchmark CSV found."
    echo "Expected either:"
    echo "  ${RUN_DIR}/spark_cuda_memory_bench.csv"
    echo "or mode subdirectories such as:"
    echo "  ${RUN_DIR}/single_device/spark_cuda_memory_bench.csv"
    exit 1
fi

echo "============================================================"
echo " Plot CUDA Memory Benchmark Campaign"
echo "============================================================"
echo "Project root:  ${PROJECT_ROOT}"
echo "Campaign dir:  ${RUN_DIR}"
echo "Python:        ${PYTHON}"
echo "Requested mode: ${MODE}"
echo "Large only:    ${LARGE_ONLY}"
echo "All times:     ${PLOT_ALL_TIMES}"
echo "Runs found:"
printf '  %s\n' "${CAMPAIGN_RUN_DIRS[@]}"
echo "============================================================"

for MODE_RUN_DIR in "${CAMPAIGN_RUN_DIRS[@]}"; do
    plot_run_dir "${MODE_RUN_DIR}" auto
done

echo "============================================================"
echo " Campaign plotting completed"
echo "============================================================"
echo "Campaign dir:"
echo "  ${RUN_DIR}"
echo "Mode plot directories:"
for MODE_RUN_DIR in "${CAMPAIGN_RUN_DIRS[@]}"; do
    if [[ -d "${MODE_RUN_DIR}/plots" ]]; then
        echo "  ${MODE_RUN_DIR}/plots"
    else
        echo "  ${MODE_RUN_DIR}/plots (not created)"
    fi
done
echo "============================================================"
