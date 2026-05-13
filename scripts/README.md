# CUDA memory benchmark scripts

This folder contains scripts to run and analyze the CUDA memory microbenchmark.

## Scripts

```text
scripts/
├── summarize_results.py
├── inspect_managed_gpu.py
├── plot_bandwidth.py
├── plot_allocation_times.py
└── run_default.sh
```

## Expected benchmark CSV columns

The scripts expect the benchmark CSV to contain:
```text
allocator
access_device
access_pattern
touch_mode
managed_policy
size_bytes
size_label
repetition
warmup
alloc_time_us
prefetch_time_us
free_time_us
access_time_us
bandwidth_gb_s
checksum
status
spark_mem_available_kb
spark_swap_free_kb
spark_estimated_allocatable_kb
cuda_mem_free_bytes
cuda_mem_total_bytes
```
