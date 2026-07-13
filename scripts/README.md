# CUDA Mem Microbenchmark Scripts for NVIDIA DGX Spark

Helper scripts for launching benchmark campaigns, collecting metadata, summarizing CSV output, and generating plots.

## Workflow

The benchmark is organized around experiment modes:

- `single_device`: one CPU or GPU consumer accesses one allocation.
- `producer_consumer`: one device initializes data and the other consumes it.
- `explicit_copy`: explicit H2D, D2H, and roundtrip copy baselines.

Run one mode with:

```bash
MODE=single_device ./scripts/run_microbench.sh
MODE=producer_consumer ./scripts/run_microbench.sh
MODE=explicit_copy ./scripts/run_microbench.sh
```

Run all modes with:

```bash
./scripts/run_campaigns.sh
```

`run_campaigns.sh` defaults to:

```text
single_device producer_consumer explicit_copy
```

Use `MODES` only when you want a subset:

```bash
MODES="single_device explicit_copy" ./scripts/run_campaigns.sh
```

## Output Layout

A multi-mode campaign writes one timestamped root directory, with one subdirectory per mode:

```text
results/<timestamp>-<campaign_name>/
  summary_memory_bench.csv
  single_device/
  producer_consumer/
  explicit_copy/
```

The campaign-level `summary_memory_bench.csv` merges the per-mode summaries and adds `campaign_mode_dir` so each row can be traced back to its mode subdirectory.

Each mode directory contains:

```text
spark_cuda_memory_bench.csv
summary_memory_bench.csv
metadata.txt
benchmark_stdout.log
summary_stdout.log
plots/
```

Single-mode launches through `run_microbench.sh` still write one standalone timestamped run directory. Other logs may also appear (e.g., `managed_gpu_stdout.log`).

## Python Environment

Create the local analysis environment before running plotting or summary scripts:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The `.venv/` directory is ignored by git. Recreate it from `requirements.txt` when setting up a new machine or refreshing dependencies.

## Common Commands

Build the benchmark:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

Preview all modes without running kernels using `dry_run` option:

```bash
DRY_RUN=1 ./scripts/run_campaigns.sh
```

Small smoke campaign for all modes:

```bash
source .venv/bin/activate

LARGE_ONLY=0 \
SIZE=4KiB,64KiB \
WARMUP=1 \
REPETITIONS=3 \
./scripts/run_campaigns.sh
```

One focused single-device campaign:

```bash
LARGE_ONLY=0 \
MODE=single_device \
ALLOCATOR=malloc \
DEVICE=cpu \
ACCESS_PATTERN=sequential \
ACCESS_OP=read \
SIZE=4KiB \
WARMUP=0 \
REPETITIONS=1 \
./scripts/run_microbench.sh
```

One producer-consumer campaign:

```bash
MODE=producer_consumer \
PRODUCER=cpu \
CONSUMER=gpu \
ACCESS_PATTERN=sequential \
SIZE=256MiB,1GiB \
WARMUP=5 \
REPETITIONS=30 \
./scripts/run_microbench.sh
```

One explicit-copy campaign:

```bash
MODE=explicit_copy \
COPY_DIRECTION=h2d,d2h,roundtrip \
SIZE=256MiB,1GiB \
WARMUP=5 \
REPETITIONS=30 \
./scripts/run_microbench.sh
```

## Environment Variables

General controls:

```text
MODE             single_device, producer_consumer, explicit_copy, or all
MODES            space-separated list used by run_campaigns.sh
CAMPAIGN_NAME    optional name used in the result directory suffix
SIZE             all, one size, or a comma-separated list
WARMUP           warmup repetitions per experiment case
REPETITIONS      measured repetitions per experiment case
RANDOM_SEED      deterministic random-access seed
DRY_RUN          1 previews the expanded campaign without running kernels
VERBOSE          1 prints detailed benchmark progress
LARGE_ONLY       1 plots only sizes >= 16MiB, 0 plots all sizes
```

Single-device filters:

```text
ALLOCATOR        malloc,cudaMalloc,cudaMallocManaged,cudaHostAlloc,mallocPlusCudaHostRegistered,all
DEVICE           cpu,gpu,all
ACCESS_PATTERN   sequential,random,all
ACCESS_OP        read,write,all
TOUCH            cold,warm,all
MANAGED_POLICY   no_prefetch,prefetch_to_cpu,prefetch_to_gpu,not_applicable,all
```

Producer-consumer filters:

```text
ALLOCATOR        same allocator values as above
PRODUCER         cpu,gpu,all
CONSUMER         cpu,gpu,all
ACCESS_PATTERN   sequential,random,all
SIZE             all, one size, or a comma-separated list
```

Explicit-copy filters:

```text
COPY_DIRECTION   h2d,d2h,roundtrip,all
SIZE             all, one size, or a comma-separated list
```

Legacy compatibility:

```text
PATTERN
```

`PATTERN` is kept for compatibility with old commands and old mental models. Prefer `MODE`, `ACCESS_PATTERN`, `ACCESS_OP`, `PRODUCER`, `CONSUMER`, and `COPY_DIRECTION` for new campaigns.

## Validity Rules

The benchmark binary expands the selected campaign and skips invalid combinations automatically.

Important rules:

- `cudaMalloc + CPU` access is invalid and skipped.
- `malloc + GPU` access is valid on DGX Spark and is generated.
- Plain `malloc` producer-consumer cases are valid on DGX Spark and are generated.
- Producer-consumer skips `cudaMalloc`, because CPU access to `cudaMalloc` is invalid.
- Read experiments are warm-only; cold read cases are skipped.
- Managed prefetch policies are only generated for `cudaMallocManaged`.
- Non-managed allocators use non-managed policy labels.
- Explicit-copy baselines use `cudaMalloc`, GPU endpoint, warm touch mode, and `not_applicable` managed policy.

## CSV Notes

Raw benchmark CSVs include:

```text
experiment_mode
allocator
access_device
access_pattern
touch_mode
managed_policy
size_bytes
size_label
random_seed
timing columns
status
memory metadata columns
```

The `experiment_mode` column is the preferred way to identify the experiment family.

`access_pattern` still carries the specific operation label used by the current executor and plots:

```text
sequential_read
sequential_write
random_read
random_write
cross_device_cpu_write_gpu_read
cross_device_gpu_write_cpu_read
copy_h2d
copy_d2h
copy_roundtrip
```

## Analysis Scripts

Summarize a CSV:

```bash
python3 scripts/summarize_results.py \
  --input results/<run>/spark_cuda_memory_bench.csv \
  --output results/<run>/summary_memory_bench.csv
```

The summary groups by `experiment_mode` when the column exists. It also groups by `random_seed` by default to avoid silently mixing different random permutations. Use `--ignore-seed` only when you intentionally want to aggregate across seeds.

Merge an existing campaign's per-mode summaries:

```bash
python3 scripts/merge_campaign_summaries.py \
  --campaign-dir results/<campaign>
```

`run_campaigns.sh` runs this automatically at the end of non-dry-run campaigns.

Re-plot an existing campaign root or mode run directory:

```bash
LARGE_ONLY=0 ./scripts/plot_data.sh results/<campaign>
LARGE_ONLY=0 ./scripts/plot_data.sh results/<campaign>/single_device
```

`plot_data.sh` detects mode subdirectories from a campaign root and detects `mode=...` from each `metadata.txt` by default. You can override it:

```bash
MODE=producer_consumer ./scripts/plot_data.sh results/<campaign>
```

Bandwidth plots:

```bash
python3 scripts/plot_bandwidth.py \
  --input results/<run>/spark_cuda_memory_bench.csv \
  --output-dir results/<run>/plots/bandwidth \
  --mode single_device
```

For `single_device`, bandwidth plots are split by consumer device and operation, for example:

```text
bandwidth_cpu_sequential_read.png
bandwidth_gpu_sequential_read.png
bandwidth_cpu_sequential_write.png
bandwidth_gpu_sequential_write.png
```

Legends omit constant/default dimensions such as `warm`, `no_prefetch`, and `not_applicable`, and only show touch/prefetch when they distinguish lines.

Time plots for a specific CSV `access_pattern` label:

```bash
python3 scripts/plot_allocation_times.py \
  --input results/<run>/spark_cuda_memory_bench.csv \
  --output-dir results/<run>/plots/times_sequential_write \
  --mode single_device \
  --pattern sequential_write
```

Producer-consumer plots:

```bash
python3 scripts/plot_cross_device.py \
  --input results/<run>/spark_cuda_memory_bench.csv \
  --output-dir results/<run>/plots/cross_device \
  --mode producer_consumer
```

Managed-memory focused inspection:

```bash
python3 scripts/inspect_managed_gpu.py \
  --input results/<run>/spark_cuda_memory_bench.csv \
  --pattern sequential_write \
  --sizes 256MiB 1GiB
```

## Reproducibility

Each run stores metadata in:

```text
results/<timestamp>-<campaign>/metadata.txt
```

This includes:

- benchmark command
- selected campaign dimensions
- warmup and repetition count
- random seed
- host, CPU, memory, CUDA, and git metadata

The default random seed is deterministic. To test sensitivity to random permutations, run independent campaigns with different seeds:

```bash
RANDOM_SEED=12345 ./scripts/run_campaigns.sh
RANDOM_SEED=67890 ./scripts/run_campaigns.sh
RANDOM_SEED=42 ./scripts/run_campaigns.sh
```
