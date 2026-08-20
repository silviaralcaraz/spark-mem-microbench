#!/usr/bin/env bash
set -euo pipefail

SIZES="${SIZES:-4KiB,64KiB,1MiB,16MiB,24MiB,256MiB,1GiB,2GiB,4GiB,8GiB,16GiB,32GiB}"
CAMPAIGN_TAG="${CAMPAIGN_TAG:-until32GiB}"

run_cpu_campaign() {
    GOMP_CPU_AFFINITY="$1" \
    OMP_PLACES=cores OMP_PROC_BIND=close OMP_DYNAMIC=false \
    MODES="single_device" \
    ALLOCATOR=all \
    DEVICE=cpu \
    ACCESS_PATTERN=sequential,random \
    ACCESS_OP=read,write \
    CPU_THREADS="$2" \
    ACCESS_REPEATS=1 \
    CPU_READ_KERNEL=scalar \
    TOUCH=warm \
    MANAGED_POLICY=no_prefetch \
    SIZE="$SIZES" \
    WARMUP=1 \
    REPETITIONS=5 \
    LARGE_ONLY=0 \
    RANDOM_SEED=12345 \
    CAMPAIGN_NAME="$3_${CAMPAIGN_TAG}" \
    ./scripts/run_campaigns.sh
}

#run_cpu_campaign "0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19" 20 "cpu_all_20threads"
run_cpu_campaign "9" 1  "cpu_a725_1thread"
run_cpu_campaign "19" 1  "cpu_x925_1thread"
run_cpu_campaign "0 1 2 3 4 10 11 12 13 14" 10 "cpu_a725_10threads"
run_cpu_campaign "5 6 7 8 9 15 16 17 18 19" 10 "cpu_x925_10threads"