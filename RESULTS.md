# Memory management using CUDA on NVIDIA Spark Box

## Goal of the study

Characterize the following things:
1. Allocation overhead
2. First-touch / cold-access cost
3. Warm steady-state bandwidth
4. Explicit managed-memory preparation using prefetch

On DGX Spark this is especially important because it uses UMA: CPU and GPU share system DRAM, and NVIDIA warns that cudaMemGetInfo() alone may underestimate allocatable memory because it does not account for DRAM that could be reclaimed through SWAP (check `doc/dgx-spark-user-guide_v080526.pdf`). The system has 128 GB LPDDR5x unified memory with a documented bandwidth of 273 GB/s, which is a useful reference point for bandwidth interpretation.

## Run the benchmark

```bash
WARMUP=5 REPETITIONS=10 ./scripts/run_default.sh
```