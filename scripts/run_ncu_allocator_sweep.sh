  set -euo pipefail

  BASE_DIR=/output/ncu_allocator_sweep
  SIZES=(16MiB 64MiB 256MiB 1GiB 4GiB 16GiB 32GiB)
  #ALLOCATORS=(malloc cudaMalloc cudaMallocManaged cudaHostAlloc mallocPlusCudaHostRegistered)
  ALLOCATORS=(malloc mallocPlusCudaHostRegistered)

  for size in "${SIZES[@]}"; do
    for allocator in "${ALLOCATORS[@]}"; do
      if [[ "${allocator}" == "cudaMallocManaged" ]]; then
        tag="cudaMallocManaged_no_prefetch_sequential_read_${size}"
      else
        tag="${allocator}_sequential_read_${size}"
      fi

      output_dir="${BASE_DIR}/${size}/${allocator}"
      report="${output_dir}/${tag}.ncu-rep"
      csv="${output_dir}/${tag}.csv"

      mkdir -p "${output_dir}"

      if [[ -f "${report}" && -f "${csv}" ]]; then
        echo "Skipping existing result: ${tag}"
        continue
      fi

      echo "Profiling ${allocator}, size=${size}"

      ncu \
        --force-overwrite \
        --kernel-name-base function \
        --kernel-name gpu_sequential_read_kernel \
        --launch-skip 1 \
        --launch-count 1 \
        --section SpeedOfLight \
        --section MemoryWorkloadAnalysis \
        --section MemoryWorkloadAnalysis_Tables \
        --section WarpStateStats \
        --section LaunchStats \
        --section Occupancy \
        -o "${output_dir}/${tag}" \
        ./build/cuda_memory_bench \
        --mode single_device \
        --allocator "${allocator}" \
        --device gpu \
        --access-pattern sequential \
        --access-op read \
        --touch warm \
        --managed-policy no_prefetch \
        --size "${size}" \
        --warmup 1 \
        --repetitions 1 \
        --output "${csv}"
      done
    done
