# spark-mem-microbench

Microbenchmarks for studying memory behavior on NVIDIA DGX Spark / unified-memory systems using CUDA.

## Key Features

- Experiment modes:
  - `single_device`: CPU or GPU accesses one allocation.
  - `producer_consumer`: one device produces data and the other consumes it.
  - `explicit_copy`: H2D, D2H, roundtrip, and CPU→H2D→GPU-read copy baselines.
- Allocators:
  - `malloc`
  - `cudaMalloc`
  - `cudaMallocManaged`
  - `cudaHostAlloc`
  - `mallocPlusCudaHostRegistered`
- Access orders and operations:
  - sequential read/write
  - random read/write using a deterministic shuffle or pointer-chase kernel
- CPU thread-count sweeps for CPU operations using OpenMP. In producer-consumer cases, the count applies to the CPU producer for CPU->GPU and the CPU consumer for GPU->CPU.
- Managed-memory policies:
  - no prefetch
  - prefetch to CPU
  - prefetch to GPU
- Fixed benchmark element type: `bench::data_t` (`uint64_t`).

## Build

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

## Benchmark CLI

```bash
./build/cuda_memory_bench --help
```

## Python Environment

The analysis and plotting scripts use a local virtual environment. Create it with:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

`.venv/` is local machine state and is ignored by git. `requirements.txt` is the reproducible environment spec.

## Scripted Campaigns

Run all default modes:

```bash
./scripts/run_campaigns.sh
```

Run one mode:

```bash
MODE=single_device ./scripts/run_microbench.sh
MODE=producer_consumer ./scripts/run_microbench.sh
MODE=explicit_copy ./scripts/run_microbench.sh
```

Repeated read experiments can use `ACCESS_REPEATS` / `--access-repeats` to execute several measured reads over the same allocation. This is only generated for `single_device` read cases, and reported bandwidth uses `size_bytes * access_repeats`. CPU single-device reads can select `CPU_READ_KERNEL=scalar` or `CPU_READ_KERNEL=cache_aware`; the default `scalar` preserves the original benchmark behavior. `cache_aware` is a NEON/ASIMD sequential-read path for cache-reuse studies.

Run a CPU-thread sweep for CPU single-device accesses:

```bash
OMP_PLACES=cores OMP_PROC_BIND=close OMP_DYNAMIC=false \
MODE=single_device DEVICE=cpu ACCESS_PATTERN=sequential,random ACCESS_OP=read,write \
CPU_THREADS=1,10,20 ACCESS_REPEATS=1 SIZE=8KiB,12MiB,256MiB,512MiB,1GiB,4GiB,8GiB \
WARMUP=1 REPETITIONS=3 \
./scripts/run_microbench.sh
```

Select the random implementation with `RANDOM_KERNEL=shuffle`,
`RANDOM_KERNEL=pointer_chase`, or `RANDOM_KERNEL=all`. Pointer-chase chain
count defaults to `auto` (CPU threads on CPU cases; launch geometry and a
minimum useful chain length on GPU cases) and can be overridden with
`POINTER_CHASE_CHAINS=N`.

GPU single-device pointer chasing also accepts `POINTER_CHASE_LAYOUT=global`,
`chunked_concurrent`, or `chunked_serial` and `POINTER_CHASE_CHUNK_SIZE=256MiB`.
Chunked layouts require an explicit worker count. See
[random-access kernels](doc/random_access_kernels.md#gpu-chunk-layouts) for
semantics, diagnostics and a campaign command through 1 GiB.

Experimental `ALLOCATOR=mmap_small` and `ALLOCATOR=mmap_thp` compare dedicated
host mappings with small-page advice versus a huge-page request. They are
excluded from `all`; see [verified host mappings](doc/random_access_kernels.md#verified-host-mappings)
for restrictions, backing verification and the first campaign.

Small smoke campaign with plots for small sizes:

```bash
source .venv/bin/activate

LARGE_ONLY=0 \
SIZE=4KiB,64KiB \
WARMUP=1 \
REPETITIONS=3 \
./scripts/run_campaigns.sh
```

Results are written as one campaign root with one subdirectory per mode and a merged campaign summary:

```text
results/<timestamp>-campaign/
  summary_memory_bench.csv
  single_device/
  producer_consumer/
  explicit_copy/
```

Use `CAMPAIGN_NAME=<name>` to replace the default `campaign` suffix.

See [scripts/README.md](scripts/README.md) for detailed workflow, clean filters, and plotting commands.

### Explicit-copy buffer preparation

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
