# spark-mem-microbench

## Compilation

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

## Simple execution

```bash
./build/cuda_memory_bench --help
```

## Run the microbench

```bash
./scripts/run_default.sh
```

## Analize the results

```bash
chmod +x scripts/*.py
chmod +x scripts/run_default.sh
```

1. Summarize your results
    ```bash
    python3 scripts/summarize_results.py \
    --input results/spark_cuda_memory_bench.csv \
    --output results/summary_memory_bench.csv
    ```

    The summary groups by:
    ```
    allocator
    access_device
    access_pattern
    touch_mode
    managed_policy
    size_label
    ```

    and computes:
    ```
    median
    mean
    CV percent
    ```
2. Analize GPU memory
    - Basic
        ```bash
        python3 scripts/inspect_managed_gpu.py \
        --input results/spark_cuda_memory_bench.csv
        ```
    - Focus on one pattern
        ```text
        cold + no_prefetch
        cold + prefetch_to_gpu
        warm + no_prefetch
        warm + prefetch_to_gpu
        ```

3. Plot bandwidth

    ```bash
    python3 scripts/plot_bandwidth.py \
    --input results/spark_cuda_memory_bench.csv \
    --output-dir results/plots/bandwidth 
    ```
    More options:
    - `[--large-only]`: Only large sizes.
    - `[--patterns]`: Only selected patterns ((e.g., `--patterns sequential_read sequential_write`)).
