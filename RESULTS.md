# Memory management using CUDA on NVIDIA Spark Box

## Goal of the study

Study the different CUDA methods for managing memory, which is specially interesting in new archs, such as the DGX Spark. This device uses UMA: CPU and GPU share system DRAM, and NVIDIA warns that cudaMemGetInfo() alone may underestimate allocatable memory because it does not account for DRAM that could be reclaimed through SWAP (check `doc/dgx-spark-user-guide_v080526.pdf`). The system has 128 GB LPDDR5x unified memory with a documented bandwidth of 273 GB/s, which is a useful reference point for bandwidth interpretation.

## Run the benchmark

```bash
WARMUP=5 REPETITIONS=10 ./scripts/run_default.sh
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

- Added pinned memory options
- Improved random memory experiments
   1. bandwidth vs size
   2. access_time_us vs size
   3. CV% vs size
   4. per-repetition scatter plot for 4GiB and 8GiB
   5. comparison across random seeds if available
- Include ATS (https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/understanding-memory.html#memory-unified-address-translation-services) to the comparison.
- Compare throughput results with NVBench, just for cheking. https://github.com/NVIDIA/nvbench/blob/main/examples/throughput.cu 
- Add NVIDIA metrics to improve the analysis
   - NCU (nvcc v13.1 on the Spark)
   - NVIDIA Nsights