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
