#!/usr/bin/env bash
set -euo pipefail
PROJECT_ROOT="${BENCH_PROJECT_ROOT:-/opt/spark-mem-microbench}"
OUTPUT_DIR="${CONTAINER_OUTPUT_DIR:-/output}"
METADATA_FILE="${OUTPUT_DIR}/container_metadata.txt"
mkdir -p "${OUTPUT_DIR}"
write_metadata()
{
    {
        echo "generated_by=containers/entrypoint.sh"
        echo "date=$(date --iso-8601=seconds)"
        echo "container_image=${CONTAINER_IMAGE_NAME:-unknown}"
        echo "container_image_id=${CONTAINER_IMAGE_ID:-unknown}"
        echo "build_git_revision=${BUILD_GIT_REVISION:-unknown}"
        echo "build_git_dirty=${BUILD_GIT_DIRTY:-unknown}"
        echo "host_uid=${HOST_UID:-unknown}"
        echo "host_gid=${HOST_GID:-unknown}"
        echo "working_directory=${PROJECT_ROOT}"
        printf 'command='
        printf '%q ' "$@"
        printf '\n'
        echo
        echo "=== uname -a ==="; uname -a
        echo "=== architecture ==="; uname -m
        echo "=== CUDA compiler ==="; nvcc --version 2>&1 || true
        echo "=== Nsight Compute ==="; ncu --version 2>&1 || true
        echo "=== Nsight Systems ==="; nsys --version 2>&1 || true
        echo "=== NVIDIA driver and GPU ==="; nvidia-smi 2>&1 || true
        echo "=== CPU ==="; lscpu 2>&1 || true
        echo "=== memory ==="; free -h 2>&1 || true
        echo "=== cgroup ==="; cat /proc/self/cgroup 2>&1 || true
        echo "=== benchmark environment ==="
        env | grep -E '^(MODE|MODES|ALLOCATOR|DEVICE|CPU_THREADS|ACCESS_REPEATS|CPU_READ_KERNEL|RANDOM_KERNEL|POINTER_CHASE_CHAINS|POINTER_CHASE_LAYOUT|POINTER_CHASE_CHUNK_SIZE|ACCESS_PATTERN|ACCESS_OP|PRODUCER|CONSUMER|COPY_DIRECTION|TOUCH|MANAGED_POLICY|SIZE|WARMUP|REPETITIONS|RANDOM_SEED|OMP_|GOMP_|CAMPAIGN_NAME|RESULTS_DIR)=' | sort || true
    } > "${METADATA_FILE}"
}
restore_output_ownership()
{
    if [[ -n "${HOST_UID:-}" && -n "${HOST_GID:-}" && "$(id -u)" == "0" ]]; then
        chown -R "${HOST_UID}:${HOST_GID}" "${OUTPUT_DIR}" || true
    fi
}
run_and_restore()
{
    write_metadata "$@"
    set +e
    "$@"
    local status=$?
    set -e
    restore_output_ownership
    return "${status}"
}
cd "${PROJECT_ROOT}"
case "${1:-shell}" in
    campaign)
        shift
        export RESULTS_DIR="${OUTPUT_DIR}"
        run_and_restore "${PROJECT_ROOT}/scripts/run_microbench.sh" "$@"
        ;;
    profile)
        shift
        if [[ $# -eq 0 ]]; then echo "ERROR: profile mode requires an ncu command." >&2; exit 2; fi
        run_and_restore "$@"
        ;;
    shell)
        write_metadata bash
        exec bash
        ;;
    *)
        run_and_restore "$@"
        ;;
esac
