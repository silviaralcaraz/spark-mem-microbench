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


Cache-aware CPU read smoke:

```bash
GOMP_CPU_AFFINITY="0" OMP_PROC_BIND=true OMP_DYNAMIC=false \
MODE=single_device \
DEVICE=cpu \
ALLOCATOR=malloc \
ACCESS_PATTERN=sequential \
ACCESS_OP=read \
TOUCH=warm \
MANAGED_POLICY=no_prefetch \
SIZE=32KiB,64KiB,128KiB \
ACCESS_REPEATS=1,10,50 \
CPU_THREADS=1 \
CPU_READ_KERNEL=cache_aware \
WARMUP=1 \
REPETITIONS=3 \
LARGE_ONLY=0 \
./scripts/run_microbench.sh
```

CPU-thread sweep for CPU accesses:

```bash
OMP_PLACES=cores OMP_PROC_BIND=close OMP_DYNAMIC=false \
MODE=single_device \
DEVICE=cpu \
ACCESS_PATTERN=sequential,random \
ACCESS_OP=read,write \
CPU_THREADS=1,10,20 \
SIZE=8KiB,12MiB,256MiB,512MiB,1GiB,4GiB,8GiB \
WARMUP=1 \
REPETITIONS=3 \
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
COPY_DIRECTION=h2d,d2h,roundtrip,h2d_gpu_read \
SIZE=256MiB,1GiB \
WARMUP=5 \
REPETITIONS=30 \
./scripts/run_microbench.sh
```

## Random-access Controls

Select the random implementation with `RANDOM_KERNEL=shuffle`,
`RANDOM_KERNEL=pointer_chase`, or `RANDOM_KERNEL=all`. Pointer-chase chain
count defaults to `auto` (CPU threads on CPU cases; launch geometry and a
minimum useful chain length on GPU cases) and can be overridden with
`POINTER_CHASE_CHAINS=N`.

GPU single-device pointer chasing also accepts `POINTER_CHASE_LAYOUT=global`,
`chunked_concurrent`, or `chunked_serial` and `POINTER_CHASE_CHUNK_SIZE=256MiB`.
Chunked layouts require an explicit worker count.

Experimental `ALLOCATOR=mmap_small` and `ALLOCATOR=mmap_thp` compare dedicated
host mappings with small-page advice versus a huge-page request. They are
excluded from `all`.

## Explicit-copy Buffer Preparation

Explicit-copy experiments now run all three buffer modes by default. Select one
or a comma-separated list with `--copy-buffer-mode cold,pretouched,pinned` (or
`all`). This option is independent of `--touch`, which selects single-device
experiments.

```bash
./build/cuda_memory_bench --mode explicit_copy \
  --copy-direction h2d,d2h,roundtrip \
  --copy-buffer-mode all --size 256MiB,1GiB \
  --warmup 5 --repetitions 30 --output results/copy_modes.csv
```

| Mode | Host buffers | H2D device destination | D2H host destination |
|---|---|---|---|
| `cold` | Fresh pageable anonymous mappings | Newly allocated, untouched by benchmark | Newly mapped, untouched |
| `pretouched` | Fresh pageable anonymous mappings | Fully zeroed and synchronized before timing | Fully zeroed before timing |
| `pinned` | `cudaMallocHost`, released with `cudaFreeHost` | Fully zeroed and synchronized before timing | Fully zeroed before timing |

Sources always contain initialized data before copying: CPU writes the H2D
source; a synchronized GPU kernel writes the standalone D2H source.
`--cpu-threads` (launcher: `CPU_THREADS`) controls host source initialization and
host destination pre-touching in every copy direction. It also identifies each
case in the CSV and summary. Cold destinations remain untouched;
device initialization stays on the GPU. Set `OMP_DYNAMIC=FALSE` to disable
OpenMP dynamic team resizing when requesting an exact initialization team size. Cold means
**first copy into an untouched destination**, not an uninitialized source or a
flushed cache. Pageable buffers use `mmap`/`munmap` in both treatments rather than
`malloc`/`free`, so heap reuse cannot silently pre-populate a cold host destination.
The OS selects the default page policy for both pageable treatments.

Every repetition, including warmups, allocates and frees its own buffers. A fresh
`cudaMalloc` destination is untouched by benchmark code, but CUDA may commit or
reuse physical memory during allocation; the cold H2D case does not guarantee
that physical page allocation is deferred until the copy. Pinned allocation may
populate pages during `alloc_time_us`.

Each direction retains wall-clock timing around `cudaMemcpy` followed by
`cudaDeviceSynchronize`. Allocation, source initialization, destination
pre-touching, and checksum reads are outside the copy timers. Preparation is
reported in `initialization_time_us`; for `h2d_gpu_read`, CPU source production
remains in `producer_time_us` and destination preparation is outside its pipeline
timer.

Roundtrip runs H2D then D2H with separate host source and destination buffers.
In cold mode, both copy destinations start untouched; D2H reads the device data
just written by H2D. Its `access_time_us` is the sum of both copy times, and its
bandwidth counts `2 * size_bytes`.

The appended CSV column `copy_buffer_mode` identifies the treatment; other
experiment families use `not_applicable`. The `allocator` column continues to
identify the device allocation (`cudaMalloc`), while `touch_mode` is `cold` for
the cold treatment and `warm` otherwise. Summaries, bandwidth plots, and raw
campaign merging keep buffer modes separate. Older explicit-copy CSVs without
this column are labeled `legacy` because their preparation was asymmetric.

With the launcher:

```bash
MODE=explicit_copy COPY_DIRECTION=h2d,d2h,roundtrip COPY_BUFFER_MODE=all \
  SIZE=256MiB,1GiB ./scripts/run_microbench.sh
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
RANDOM_KERNEL    shuffle, pointer_chase, or all
POINTER_CHASE_CHAINS  auto or an explicit positive chain count
DRY_RUN          1 previews the expanded campaign without running kernels
VERBOSE          1 prints detailed benchmark progress
LARGE_ONLY       1 plots only sizes >= 16MiB, 0 plots all sizes
CPU_THREADS      CPU worker thread counts for CPU operations, e.g. 1 or 1,10,20
ACCESS_REPEATS   measured access repetitions for single-device read cases, e.g. 1 or 1,4,16
CPU_READ_KERNEL  CPU single-device read implementation: scalar or cache_aware
```

OpenMP controls for CPU-thread sweeps:

```text
OMP_PLACES       recommended: cores
OMP_PROC_BIND    recommended: close or true
OMP_DYNAMIC      recommended: false
GOMP_CPU_AFFINITY optional GCC/libgomp CPU affinity list
```

On the tested DGX Spark system, `lscpu -e` reports this CPU mapping:

```text
A725 CPUs: 0-4,10-14
X925 CPUs: 5-9,15-19
```

Example single-core affinity checks:

```bash
GOMP_CPU_AFFINITY="10" OMP_PROC_BIND=true OMP_DYNAMIC=false \
MODE=single_device DEVICE=cpu ACCESS_PATTERN=sequential ACCESS_OP=read CPU_THREADS=1 \
./scripts/run_microbench.sh  # A725

GOMP_CPU_AFFINITY="19" OMP_PROC_BIND=true OMP_DYNAMIC=false \
MODE=single_device DEVICE=cpu ACCESS_PATTERN=sequential ACCESS_OP=read CPU_THREADS=1 \
./scripts/run_microbench.sh  # X925
```

Example cluster sweeps:

```bash
GOMP_CPU_AFFINITY="0 1 2 3 4 10 11 12 13 14" OMP_PROC_BIND=true OMP_DYNAMIC=false \
MODE=single_device DEVICE=cpu CPU_THREADS=10 \
./scripts/run_microbench.sh

GOMP_CPU_AFFINITY="5 6 7 8 9 15 16 17 18 19" OMP_PROC_BIND=true OMP_DYNAMIC=false \
MODE=single_device DEVICE=cpu CPU_THREADS=10 \
./scripts/run_microbench.sh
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
COPY_DIRECTION   h2d,d2h,roundtrip,h2d_gpu_read,all
COPY_BUFFER_MODE cold,pretouched,pinned,all (default: all)
SIZE             all, one size, or a comma-separated list
```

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
- Explicit-copy baselines use `cudaMalloc`, a GPU endpoint, and `not_applicable` managed policy. `copy_buffer_mode` determines the preparation treatment; `touch_mode` is `cold` for cold buffers and `warm` otherwise.

## CSV Notes

Raw benchmark CSVs include:

```text
experiment_mode
random_kernel
cpu_threads
access_repeats
cpu_read_kernel
allocator
access_device
access_pattern
touch_mode
managed_policy
size_bytes
size_label
random_seed
pointer_chase_chains
timing columns
status
memory metadata columns
```

The `experiment_mode` column is the preferred way to identify the experiment family.

`cpu_threads` records the CPU worker thread count for CPU operations. In producer-consumer cases, it applies to the CPU producer for CPU->GPU and the CPU consumer for GPU->CPU. A value of `0` means the thread-count dimension is not applicable, for example GPU-only single-device cases. In explicit-copy cases, `cpu_threads` controls host source initialization and destination pre-touching.

`access_repeats` records repeated measured accesses inside one single-device read experiment. Writes, producer-consumer cases, and explicit-copy baselines use `1`. Bandwidth is computed with `size_bytes * access_repeats` for these repeated reads.

`cpu_read_kernel` records the CPU read implementation used by CPU single-device read cases. `scalar` preserves the original OpenMP loop behavior. `cache_aware` uses a NEON/ASIMD sequential-read kernel with access repeats inside one OpenMP region. Random reads are skipped for `cache_aware`. Non-CPU-read cases use `not_applicable`.

`random_kernel` records the random implementation: `shuffle` uses a
deterministic random permutation, while `pointer_chase` follows linked cycles
through a `next[]` index array. Non-random rows use `not_applicable`.
`pointer_chase_chains` records the actual number of independent chains used;
it is zero for shuffle and non-random rows. Summaries and campaign merges keep
these dimensions separate.

`producer_time_us`, `consumer_time_us`, and `end_to_end_time_us` are available for producer-consumer and `copy_h2d_gpu_read` rows. The end-to-end interval starts before production and ends after consumption; allocation and deallocation remain separate. The corresponding bandwidth columns are `producer_bandwidth_gb_s`, `consumer_bandwidth_gb_s`, and `end_to_end_throughput_gb_s`. The producer is currently a sequential write; the consumer may be sequential or random according to `access_pattern`. Existing `access_time_us` and `bandwidth_gb_s` remain aliases for the consumer metrics in producer-consumer rows.

`access_pattern` carries the concrete operation/direction label used by plots and focused analysis:

```text
sequential_read
sequential_write
random_read
random_write
cross_device_cpu_write_gpu_read
cross_device_gpu_write_cpu_read
cross_device_cpu_write_gpu_random_read
cross_device_gpu_write_cpu_random_read
copy_h2d
copy_d2h
copy_roundtrip
copy_h2d_gpu_read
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

Merge raw results from several existing campaigns into a new campaign:

```bash
python3 scripts/merge_campaign_results.py \
  --inputs results/<campaign-a> results/<campaign-b> \
  --output results/<merged-campaign> \
  --mode single_device \
  --overlap first
```

Inputs are listed in precedence order. The default overlap policy is `error` so
repeated case/repetition rows cannot be combined accidentally. Use `first` or
`last` to select which input owns overlapping rows, or `keep` to intentionally
retain all repetitions. The merged raw CSV includes `source_campaign`, and the
script writes mode metadata so `plot_data.sh` can process the output. Original
campaigns are read-only.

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

The script writes `cross_device_bandwidth.png` with producer bandwidth, consumer bandwidth, and end-to-end throughput, plus `cross_device_latency.png` with the corresponding latencies. CPU thread counts are kept as separate series. Older CSV files without the phase columns use the legacy consumer-only plot.


```bash
python3 scripts/plot_cross_device.py \
  --input results/<run>/spark_cuda_memory_bench.csv \
  --output-dir results/<run>/plots/cross_device \
  --mode producer_consumer
```

CPU multithreading heatmaps:

```bash
python3 scripts/plot_cpu_threads.py \
  --input results/<run>/summary_memory_bench.csv \
  --output-dir results/<run>/plots/multithreading
```

The script generates raw-bandwidth and speedup heatmaps for CPU single-device thread sweeps. Reads use a `2x2` allocator layout. Writes use one row per allocator and columns for `warm`, `cold`, and `prefetch` where those cases exist. Speedup is normalized against `cpu_threads=1`.

`run_microbench.sh` and `plot_data.sh` call this script automatically for `single_device` or `all` mode only when `summary_memory_bench.csv` contains more than one distinct nonzero `cpu_threads` value.

Access-repeat/cache-oriented read plots:

```bash
python3 scripts/plot_access_repeats.py \
  --input results/<run>/summary_memory_bench.csv \
  --output-dir results/<run>/plots/access_repeats
```

The script uses single-device read rows with more than one `access_repeats` value and writes four plot families: effective bandwidth versus size, speedup versus `access_repeats` normalized to `1`, heatmaps with size on the x-axis and access repetitions on the y-axis, and `by_repeat/` grouped heatmaps. The `by_repeat/` plots are split by CPU/GPU; CPU plots use allocator subplots with `cpu_threads` on the y-axis, while GPU plots use allocator on the y-axis.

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
