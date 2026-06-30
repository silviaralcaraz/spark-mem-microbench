# CUDA Memory Microbenchmark Scripts

Helper scripts to run and analyze benchmark results.

## Organization

**C++ binary** does:
  - Parse experiment dimensions
  - Expand valid experiment combinations
  - Skip invalid combinations
  - Run benchmarks
  - Write raw CSV

**Scripts** do:
  - Launch benchmark campaigns
  - Collect system metadata
  - Run analysis
  - Generate plots


## Main launcher: `run_microbench.sh`

Runs one benchmark campaign, stores metadata, runs analysis, and generates plots.

Default usage:

    ./scripts/run_microbench.sh

This creates a timestamped directory:

    results/YYYYMMDD-HHMMSS/

This directory contains:

    spark_cuda_memory_bench.csv
    summary_memory_bench.csv
    managed_gpu_summary.csv
    metadata.txt
    benchmark_stdout.log
    summary_stdout.log
    managed_gpu_stdout.log
    plots/


### Environment variables

The launcher is configured through environment variables, such as:

    WARMUP
        Warmup repetitions per experiment case.
        Default: 5

    REPETITIONS
        Measured repetitions per experiment case.
        Default: 10

    RANDOM_SEED
        Seed for deterministic random-access permutations.
        Default: 12345

    DRY_RUN
        If 1, print experiment plan without execution.
        Default: 0
    ...


### Experiment dimensions

Each dimension accepts: `SIZE=all`, a single value (e.g., `SIZE=256MiB`), a comma-separated list without spaces (e.g., `SIZE=256MiB,1GiB`)

Valid options:

- **ALLOCATOR**: 
   - `all`
   - `malloc` — Host memory (CPU)
   - `cudaMalloc` — Device memory (GPU)
   - `cudaMallocManaged` — Unified memory (managed by CUDA)
   - `cudaHostAlloc` — Allocates pinned host memory, optionally with explicit properties
        - Options:
            - `cudaHostAllocDefault`: Allocates pinned/page-locked host memory using CUDA runtime (default version emulates `cudaMallocHost`)
            - `cudaHostAllocMapped`: Map the host allocation into the device address space so a kernel can directly access it.
            - `cudaHostAllocPortable`: Make the pinned-memory benefits available across CUDA contexts/devices. 
            - `cudaHostAllocWriteCombined`: Allocate write-combined host memory, potentially improving CPU→GPU transfers but making CPU reads very slow.
   - `mallocPlusCudaHostRegistered` — Converts an already existing host allocation into CUDA-registered host memory registration

- **DEVICE**:
  `all
  cpu
  gpu`
- **PATTERN**: `  all
  sequential_write
  sequential_read
  random_read
  random_write`
  - Aliases supported by the binary may include:
    `write
    read
    random
    rand_write`
- **TOUCH**:
`
  all
  cold
  warm`

- **MANAGED_POLICY**: 
  `all
  not_applicable
  no_prefetch
  prefetch_to_cpu
  prefetch_to_gpu`

  - Invalid managed-memory policies are skipped automatically depending on the
allocator and access device. For example:

        cudaMalloc uses only not_applicable.
        cudaMallocManaged + GPU can use no_prefetch or prefetch_to_gpu.
        cudaMallocManaged + CPU can use no_prefetch or prefetch_to_cpu.


- **SIZE**
`
  all
  4KiB
  64KiB
  1MiB
  16MiB
  256MiB
  1GiB
`
  - Accepted suffixes: `K, KiB, M, MiB, G, GiB`

The benchmark uses one fixed element type: `bench::data_t` (`uint64_t`). The launcher records this in `metadata.txt` for experiment provenance. Random writes use a deterministic shuffled permutation and write each element exactly once, avoiding collisions and atomic-write effects.


#### Invalid combinations


The benchmark binary skips invalid combinations automatically:

    malloc + GPU access
    cudaMalloc + CPU access
    non-managed allocators + managed prefetch policies
    cold sequential_read
    cold random_read


- **DRY_RUN**

  Use DRY_RUN=1 to preview a campaign without executing it:

      DRY_RUN=1 ./scripts/run_microbench.sh

  This is useful to check:

    - how many experiment cases will be generated
    - whether filters are working correctly
    - whether invalid combinations are being skipped
    - how many CSV rows would be produced



### Examples: Common campaigns of experiments

1. Full default campaign

        ./scripts/run_microbench.sh


2. Focused managed-memory GPU write campaign


        ALLOCATOR=cudaMallocManaged \
        DEVICE=gpu \
        PATTERN=sequential_write \
        TOUCH=cold,warm \
        MANAGED_POLICY=no_prefetch,prefetch_to_gpu \
        SIZE=256MiB,1GiB \
        WARMUP=2 \
        REPETITIONS=10 \
        ./scripts/run_microbench.sh


3. CUDA GPU baseline


        ALLOCATOR=cudaMalloc \
        DEVICE=gpu \
        PATTERN=sequential_read,sequential_write,random_read,random_write \
        TOUCH=warm \
        SIZE=256MiB,1GiB \
        WARMUP=5 \
        REPETITIONS=30 \
        ./scripts/run_microbench.sh


4. CPU baseline


        ALLOCATOR=malloc,cudaMallocManaged \
        DEVICE=cpu \
        PATTERN=sequential_read,sequential_write,random_read,random_write \
        TOUCH=warm \
        SIZE=256MiB,1GiB \
        WARMUP=5 \
        REPETITIONS=30 \
        ./scripts/run_microbench.sh


5. Managed-memory prefetch comparison


        ALLOCATOR=cudaMallocManaged \
        DEVICE=gpu \
        PATTERN=sequential_write \
        TOUCH=cold,warm \
        MANAGED_POLICY=no_prefetch,prefetch_to_gpu \
        SIZE=1GiB \
        WARMUP=5 \
        REPETITIONS=30 \
        ./scripts/run_microbench.sh


## Analysis scripts


- `summarize_results.py`


  Computes grouped statistics from the raw benchmark CSV.

  Typical usage:

      python3 scripts/summarize_results.py \
      --input results/YYYYMMDD-HHMMSS/spark_cuda_memory_bench.csv \
      --output results/YYYYMMDD-HHMMSS/summary_memory_bench.csv

  By default, the summary groups by:

      allocator
      access_device
      access_pattern
      touch_mode
      managed_policy
      size_label
      random_seed

  The random seed is included in the grouping to avoid silently mixing different
  random-access permutations. This is the safest default when analyzing
  random_read and random_write experiments.

  The summary includes median, mean, and coefficient of variation for:

      alloc_time_us
      prefetch_time_us
      access_time_us
      free_time_us
      total_time_us
      bandwidth_gb_s

  The total time is computed as:

      total_time_us = alloc_time_us + prefetch_time_us + access_time_us + free_time_us


  Aggregate across random seeds

  If you intentionally ran several campaigns or rows with different random seeds
  and want to aggregate them together, use:

      python3 scripts/summarize_results.py \
        --input results/YYYYMMDD-HHMMSS/spark_cuda_memory_bench.csv \
        --output results/YYYYMMDD-HHMMSS/summary_memory_bench.csv \
        --ignore-seed

  Use `--ignore-seed` only when you explicitly want to average/summarize across
  different random permutations.


- `inspect_managed_gpu.py`


  Prints a focused table for cudaMallocManaged + GPU cases.

  Example:

      python3 scripts/inspect_managed_gpu.py \
        --input results/YYYYMMDD-HHMMSS/spark_cuda_memory_bench.csv \
        --pattern sequential_write \
        --sizes 256MiB 1GiB

  Useful for comparing:

      cold + no_prefetch
      cold + prefetch_to_gpu
      warm + no_prefetch
      warm + prefetch_to_gpu


- `plot_bandwidth.py`

  Generates exploratory bandwidth plots.

  Example:

      python3 scripts/plot_bandwidth.py \
        --input results/YYYYMMDD-HHMMSS/spark_cuda_memory_bench.csv \
        --output-dir results/YYYYMMDD-HHMMSS/plots/bandwidth \
        --large-only


- `plot_allocation_times.py`

  Generates time plots for a selected access pattern.

  Example:

      python3 scripts/plot_allocation_times.py \
        --input results/YYYYMMDD-HHMMSS/spark_cuda_memory_bench.csv \
        --output-dir results/YYYYMMDD-HHMMSS/plots/times \
        --pattern sequential_write \
        --large-only

  It plots:

      allocation time
      prefetch time
      access time
      free time
      total time


- `plot_managed_prefetch_comparison.py`

  Focused plot for cudaMallocManaged + GPU prefetch behavior.

  Example:

      python3 scripts/plot_managed_prefetch_comparison.py \
        --input results/YYYYMMDD-HHMMSS/spark_cuda_memory_bench.csv \
        --output-dir results/YYYYMMDD-HHMMSS/plots/managed_prefetch \
        --pattern sequential_write \
        --size 1GiB


- `plot_allocator_comparison.py`

  Focused comparison across allocators for one access pattern, size, and touch mode.

  Example:

      python3 scripts/plot_allocator_comparison.py \
        --input results/YYYYMMDD-HHMMSS/spark_cuda_memory_bench.csv \
        --output-dir results/YYYYMMDD-HHMMSS/plots/allocator_comparison \
        --pattern sequential_read \
        --touch-mode warm \
        --size 1GiB


## Suggested workflow

1. Microbench compilation

        cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
        cmake --build build -j

2. Preview the campaign:

        DRY_RUN=1 ./scripts/run_microbench.sh

3. Run the campaign:

        ./scripts/run_microbench.sh

4. Inspect generated outputs:

        ls results/YYYYMMDD-HHMMSS/

5. Inspect focused managed-memory behavior:

        python3 scripts/inspect_managed_gpu.py \
          --input results/YYYYMMDD-HHMMSS/spark_cuda_memory_bench.csv \
          --pattern sequential_write \
          --sizes 256MiB 1GiB


## Interpretation notes

- For cudaMallocManaged on GPU:

  cold + no_prefetch
      Measures lazy first-touch behavior.

  cold + prefetch_to_gpu
      Moves managed-memory preparation before the timed kernel.

  warm + no_prefetch
      Measures access after explicit initialization.

  warm + prefetch_to_gpu
      Tests whether prefetch still helps after memory is already prepared.

- When comparing prefetch policies, do not look only at `access_time_us`, because prefetch may move part of the cost outside the timed access region. Use:

      total_time_us = alloc_time_us + prefetch_time_us + access_time_us + free_time_us


## Notes on reproducibility

Each run stores metadata in:

    results/YYYYMMDD-HHMMSS/metadata.txt

This includes:

    benchmark command
    selected campaign dimensions
    warmup/repetition count
    random seed
    hostname
    CPU information
    memory information
    nvidia-smi output
    nvcc version
    git revision
    git status

The random seed is deterministic by default. This is intentional: the random
access pattern should be reproducible when comparing allocators or policies.

To test sensitivity to different random permutations, run independent campaigns
with different RANDOM_SEED values.

Example:

    RANDOM_SEED=12345 ./scripts/run_microbench.sh
    RANDOM_SEED=67890 ./scripts/run_microbench.sh
    RANDOM_SEED=42 ./scripts/run_microbench.sh