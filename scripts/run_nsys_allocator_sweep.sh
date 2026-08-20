NSYS=/opt/nvidia/nsight-systems/2025.3.2/target-linux-sbsa-armv8/nsys
BASE=/output/nsys_allocator_timeline
SIZES=(16MiB 64MiB 256MiB 1GiB 4GiB 16GiB 32GiB)
ALLOCATORS=(malloc cudaMalloc cudaMallocManaged cudaHostAlloc mallocPlusCudaHostRegistered)

for size in "${SIZES[@]}"; do
    for allocator in "${ALLOCATORS[@]}"; do
        if [[ "${allocator}" == "cudaMallocManaged" ]]; then
            tag="cudaMallocManaged_no_prefetch_sequential_read_${size}"
        else
            tag="${allocator}_sequential_read_${size}"
        fi

        output_dir="${BASE}/${size}/${allocator}"
        mkdir -p "${output_dir}"

        "${NSYS}" profile \
        --force-overwrite=true \
        --trace=cuda,osrt \
        --sample=none \
        --cuda-memory-usage=true \
        --cuda-um-cpu-page-faults=true \
        --cuda-um-gpu-page-faults=true \
        --stats=true \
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
        --warmup 0 \
        --repetitions 1 \
        --output "${output_dir}/${tag}.csv"
    done
done