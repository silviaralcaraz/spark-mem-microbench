# Memory management using CUDA on NVIDIA Spark Box

## Goal of the study

Study the different CUDA methods for managing memory, which is specially interesting in new archs, such as the DGX Spark. This device uses UMA: CPU and GPU share system DRAM, and NVIDIA warns that cudaMemGetInfo() alone may underestimate allocatable memory because it does not account for DRAM that could be reclaimed through SWAP (check `doc/dgx-spark-user-guide_v080526.pdf`). The system has 128 GB LPDDR5x unified memory with a documented bandwidth of 273 GB/s, which is a useful reference point for bandwidth interpretation.

## Run the benchmark

```bash
WARMUP=5 REPETITIONS=10 ./scripts/run_microbench.sh
```

## Microbench coverage

    allocation and dealloc overhead
    CPU access | seq and rand 
    GPU access | seq and rand 
    managed memory first-touch (cold) / steady-state (warm) behavior
    managed memory prefetch behavior (explicit managed-mem preparation)
    data transfers (h2d, d2h, both)
    different data sizes

### Research questions

1. What is the fastest GPU access baseline?
2. What is the cheapest apparent allocation?
3. Where does cudaMallocManaged pay its cost?
4. Does prefetch improve total time or only access time?
5. Does managed memory behave like malloc on CPU?
6. Does managed memory approach cudaMalloc on GPU when warm?
7. How bad is random access?


## TODOs (last update: 18/05/2026)

- Improved random memory experiments
   1. bandwidth vs size
   2. access_time_us vs size
   3. CV% vs size
   4. per-repetition scatter plot for 4GiB and 8GiB
   5. comparison across random seeds if available
- Compare throughput results with NVBench, just for cheking. https://github.com/NVIDIA/nvbench/blob/main/examples/throughput.cu 
- Add NVIDIA metrics to improve the analysis
   - NCU (nvcc v13.1 on the Spark)
   - NVIDIA Nsights

   --- 

   # Preliminary results

   ## Profiling of the allocators: GPU sequential running

   ### NCU analysis

   ```bash
   # Running the container exposing the script for running the experiments
   docker run -it --rm --gpus all --cap-add=SYS_ADMIN -e HOST_UID="$(id -u)" -e HOST_GID="$(id -g)" -e CONTAINER_IMAGE_NAME=dgx-spark-benchs --mount type=bind,src="$(pwd)/output/ncu_allocator_comparison",dst=/output --mount type=bind,src="$(pwd)/scripts/run_ncu_allocator_sweep.sh",dst=/opt/run_ncu_allocator_sweep.sh,readonly dgx-spark-benchs shell

   bash -n /opt/run_ncu_allocator_sweep.sh
   ```

   NCU replays the kernel many times for get hardware metrics. The results are in `output/ncu_allocator_comparison`. The studied allocators were cudaMalloc, cudaHostAlloc and cudaMallocManager. Results were get 3 times to check stability of the profiler. Also with different data sizes. GPU sequential read execution.

   **Results with 1GB:**  
   | Allocator | Kernel Duration | Memory Throughput | L2 throughput|
   | -- | -- | -- | -- |
   | cudaMalloc |                 4.960 ms     |          10.99%    |       21.91% |
   | cudaHostAlloc     |          6.428 ms    |            8.50%   |        16.95% |
   | cudaMallocManaged  |         6.682 ms     |           9.45%   |       16.27% |

   Although the DGX Spark exposes physically unified memory, CUDA allocation mechanisms are not equivalent from the GPU’s perspective.
   `cudaMalloc` provides the most efficient steady-state GPU access path. CPU-accessible pinned and managed allocations show lower GPU-side throughput, likely due to differences in mapping, residency policy, address translation, and cache behavior.


   ### Nsight Systems

   ```bash
   docker run -it --rm --gpus all --cap-add=SYS_ADMIN -e HOST_UID="$(id -u)" -e HOST_GID="$(id -g)" -e CONTAINER_IMAGE_NAME=dgx-spark-benchs --mount type=bind,src="$(pwd)/output/ncu_allocator_comparison"
   ,dst=/output --mount type=bind,src=/opt/nvidia/nsight-systems,dst=/opt/nvidia/nsight-systems,readonly dgx-spark-benchs shell

   docker run -it --rm --gpus all --cap-add=SYS_ADMIN -e HOST_UID="$(id -u)" -e HOST_GID="$(id -g)" -e CONTAINER_IMAGE_NAME=dgx-spark-benchs --mount type=bind,src="$(pwd)/output/ncu_allocator_comparison",dst=/output --mount type=bind,src=/opt/nvidia/nsight-systems,dst=/opt/nvidia/nsight-systems,readonly --mount type=bind,src="$(pwd)/scripts/run_nsys_allocator_sweep.sh",dst=/opt/run_nsys_allocator_sweep.sh,readonly dgx-spark-benchs shell

   bash -n /opt/run_nsys_allocator_sweep.sh
   ```

   Results on `  output/ncu_allocator_comparison/nsys_allocator_timeline/`:

   | Size   | Allocator         | GPU Initialization | GPU Read Kernel |
   | ------ | ----------------- | -----------------: | --------------: |
   | 1 GiB  | cudaMalloc        |            5.41 ms |         4.88 ms |
   | 1 GiB  | cudaHostAlloc     |            5.51 ms |         6.24 ms |
   | 1 GiB  | cudaMallocManaged |          339.31 ms |         6.58 ms |
   | 32 GiB | cudaMalloc        |          178.43 ms |       176.16 ms |
   | 32 GiB | cudaHostAlloc     |          308.77 ms |       200.49 ms |
   | 32 GiB | cudaMallocManaged |       14,303.39 ms |       212.02 ms |

Main findings:

  - The Nsight Systems read-kernel times closely match the NCU results, validating the NCU steady-state measurements.
  - cudaMalloc remains the fastest GPU access path.
  - cudaHostAlloc has slower GPU reads and much higher allocation/free overhead.
  - cudaMallocManaged has a very large first GPU initialization cost: approximately 339 ms at 1 GiB and 14.3 seconds at 32 GiB.
  - After initialization, managed-memory read performance is only moderately slower than cudaMalloc.
  - The managed-memory cost is therefore mainly visible during first-touch/initialization, not in the steady-state read kernel.

Conclusions:
  1. Steady-state GPU bandwidth: cudaMalloc is best.
  2. First-touch/setup overhead: cudaMallocManaged can be extremely expensive without prefetching or prior placement.
  3. CPU accessibility cost: cudaHostAlloc provides CPU-visible pinned memory but increases allocation and GPU-access costs.

