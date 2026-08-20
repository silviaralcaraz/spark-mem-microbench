# DGX Spark benchmark container

The dgx-spark-benchs image is an ARM64 CUDA 13.0 environment for this project.

## Build

~~~bash
./scripts/build_container.sh
~~~

It targets GB10 (sm_121) and contains CUDA, CMake, C++17, OpenMP, Nsight
Compute, Python, and the pinned packages in `requirements.txt`.

## Normal campaign

~~~bash
./scripts/run_container_campaign.sh --output output/smoke-campaign \
  MODE=single_device ALLOCATOR=cudaMalloc DEVICE=gpu \
  ACCESS_PATTERN=sequential ACCESS_OP=read TOUCH=warm \
  MANAGED_POLICY=no_prefetch SIZE=4KiB WARMUP=1 REPETITIONS=1 LARGE_ONLY=0
~~~

## Profiling

~~~bash
./scripts/run_container_profile.sh --output output/smoke-profile -- \
  ncu --force-overwrite --kernel-name-base function \
  --kernel-name gpu_sequential_read_kernel --launch-skip 1 --launch-count 1 \
  --section SpeedOfLight --section MemoryWorkloadAnalysis \
  -o /output/ncu_cudaMalloc_4KiB ./build/cuda_memory_bench \
  --mode single_device --allocator cudaMalloc --device gpu \
  --access-pattern sequential --access-op read --touch warm \
  --managed-policy no_prefetch --size 4KiB --warmup 1 --repetitions 1 \
  --output /output/ncu_cudaMalloc_4KiB.csv
~~~

Profiling adds SYS_ADMIN only to the ephemeral profiling container.

## Safety and metadata

Runtime containers mount only the selected, initially empty host output folder
at /output. Source and existing campaigns are not mounted. Containers use
--rm and restore output ownership to the host UID and GID.

Each run writes container_metadata.txt with the image ID, source Git state,
command, architecture, toolchain, profiler, driver, GPU, CPU, memory, cgroup,
and benchmark environment. Containers reproduce userspace, not driver revision,
temperature, clocks, background load, or memory pressure.
