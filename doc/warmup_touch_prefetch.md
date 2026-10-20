# Benchmark extended doc

## Touch Modes, Warmup, and Managed-Memory Prefetching

These options are easy to confuse because they all affect memory state before the measured access, but they operate at different levels.
This file aims to clarify how this benchmark implements each one.

**CLI options**
- `--warmup N`: Runs N full benchmark repetitions before the measured repetitions. These iters are stored in the final csv indicating in the "warmup" column "true".
- `--touch cold|warm`: Controls whether each allocation is pre-touched before the measured access.
- `--managed-policy`: Controls CUDA managed-memory prefetch before the measured access. Only affects `cudaMallocManager` allocations.


### Per-Run Execution Order

For each generated experiment case and each repetition, the benchmark runs this sequence:

```text
1. Allocate memory
2. If touch=warm, initialize/touch the allocation
   For a cold GPU read, prepare valid data before timing: cudaMalloc uses GPU initialization plus a GPU cache thrash; host-backed and managed allocations use CPU initialization.
3. If allocator=cudaMallocManaged, optionally prefetch managed memory
4. Run the measured access pattern
5. Compute bandwidth
6. Free memory
7. Write one CSV row
```

Every warmup repetition and every measured repetition gets a fresh allocation. The benchmark does not allocate once and then run multiple warmup iterations on the same buffer.
`initialization_time_us` records input preparation, including CPU initialization for cold managed GPU reads and the existing touch phase for warm cases. `cache_flush_time_us` records the separate GPU cache-thrashing phase and is nonzero for cudaMalloc cold GPU reads.


### Touch Mode: Cold vs Warm

`--touch` controls the state of the specific allocation before the measured access.

#### `--touch cold`

Cold means the benchmark does not pre-touch the newly allocated buffer before the measured access.

For a write pattern, this means:

```text
alloc -> measured write -> free
```

This is useful for observing first-touch costs, page setup, mapping, migration, and allocation-backed behavior.

#### `--touch warm`

Warm means the benchmark initializes/touches the full buffer before the measured access.

For CPU cases, the pre-touch is a CPU sequential write:

```cpp
cpu_sequential_write(data, n)
```

For GPU cases, the pre-touch is a GPU initialization kernel:

```cpp
gpu_initialize(data, n, gpu_config)
```

Flow with the GPU:

```text
alloc -> GPU init buff -> measured GPU random_write -> free
```

Warm mode lets the benchmark compare first-touch behavior against already-touched behavior.

#### Read Patterns and Cold Mode

Cold CPU reads remain skipped because they would consume uninitialized data. GPU cold reads are supported with allocator-specific preparation.
For cudaMalloc, cold means GPU initialization followed by cache thrashing. For cudaMallocManaged, cold means CPU initialization leaves pages CPU-resident before the first GPU read.

#### Write Patterns and Cold Mode

Write patterns can be cold or warm.

Cold write:

```text
allocate -> measured write -> free
```

Warm write:

```text
allocate -> pre-touch/init -> measured write -> free
```

For `random_write`, the benchmark uses a deterministic shuffled permutation. Each element is written exactly once, avoiding collisions, overwrites, and atomic-write effects.

Random reads and writes can select either `shuffle` or `pointer_chase` with
`--random-kernel`. The selected implementation is recorded in the
`random_kernel` CSV column; pointer-chase chain metadata is prepared before
the measured access.

#### Producer-Consumer Cases

Producer-consumer cases are staged producer/consumer phases, not concurrent producer/consumer execution.

`cross_device_cpu_write_gpu_read` means:

```text
allocate shared-visible memory -> CPU writes/prepares buffer -> GPU reads buffer -> free
```

`cross_device_gpu_write_cpu_read` means:

```text
allocate shared-visible memory -> GPU writes/prepares buffer -> CPU reads buffer -> free
```

The consumer read can be sequential or random. Random producer-consumer cases use the same deterministic shuffled permutation as single-device random reads.

Producer-consumer cases are generated as warm/no-prefetch cases because the producer write is the preparation step.

## `--warmup N`

`--warmup` is not the same as `--touch warm`.

`--warmup N` controls how many complete benchmark runs are executed before the measured repetitions.

Example:

```bash
./build/cuda_memory_bench \
  --touch warm \
  --warmup 5 \
  --repetitions 10
```

For each generated experiment case, this produces:

```text
5 full runs marked warmup=true
10 full runs marked warmup=false
```

Each of those 15 runs executes the full lifecycle:

```text
allocate -> optional touch -> optional prefetch -> measured access -> free
```

The warmup rows are still written to CSV with:

```text
warmup=true
```

Measured rows are written with:

```text
warmup=false
```

So `--warmup 5` warms the benchmark execution environment statistically: CUDA context, runtime paths, driver behavior, caches, and general system state. It does not mean five pre-access iterations inside one allocation.

## Managed-Memory Prefetching

Prefetching is controlled by `--managed-policy`:

```text
no_prefetch
prefetch_to_cpu
prefetch_to_gpu
```

In this benchmark, prefetching specifically means CUDA managed-memory prefetch via:

```cpp
cudaMemPrefetchAsync(...)
```

The benchmark performs prefetching after optional warm touch and before the measured access:

```text
allocate -> optional touch -> optional prefetch -> measured access -> free
```

For cold managed GPU access with prefetch:

```text
CPU initialize -> cudaMallocManaged -> prefetch_to_gpu -> measured GPU access
```

For cold managed CPU access with prefetch:

```text
cudaMallocManaged -> prefetch_to_cpu -> measured CPU access
```

The goal is to move managed-memory preparation outside the timed access region and compare explicit placement against lazy first-touch behavior.

## Why Prefetch Only Applies to `cudaMallocManaged`

`cudaMemPrefetchAsync` is a managed-memory API. It gives the CUDA runtime a placement/access hint for memory allocated with:

```cpp
cudaMallocManaged(...)
```

It does not have the same meaning for the other allocation modes.

### `malloc`

Plain CPU memory. CUDA managed-memory prefetch does not apply.

### `cudaMalloc`

Device allocation. Even on DGX Spark with physically shared LPDDR, the CUDA allocation semantics are still device-allocation semantics. Managed-memory prefetch is not the right abstraction.

### `cudaHostAlloc`

Pinned/page-locked host memory. The interesting behavior is pinned host access, mapping, and CPU/GPU visibility, not managed migration.

### `malloc + cudaHostRegister`

Registered host memory. The interesting behavior is registration and GPU visibility of host memory, not managed-memory placement.

Therefore the benchmark keeps prefetch policies restricted to:

```text
cudaMallocManaged
```

For non-managed allocators, the benchmark uses:

```text
no_prefetch
```

## Prefetch Restrictions in the Experiment Generator

The generator applies these rules:

```text
cudaMallocManaged + CPU -> no_prefetch or prefetch_to_cpu
cudaMallocManaged + GPU -> no_prefetch or prefetch_to_gpu
non-managed allocators -> no_prefetch only
producer-consumer cases -> no_prefetch only
warm touch + prefetch -> skipped
```

Warm touch plus prefetch is skipped because `touch=warm` already accessed the data before the measured phase. Prefetching afterward mixes two concepts:

```text
warm/resident behavior
explicit managed-memory prefetch behavior
```

Skipping that combination keeps the interpretation cleaner.

## How to Interpret Results

When comparing prefetch policies, do not look only at:

```text
access_time_us
```

Prefetch may move some cost out of the timed access region and into:

```text
prefetch_time_us
```

For end-to-end interpretation, consider:

```text
alloc_time_us + initialization_time_us + cache_flush_time_us + prefetch_time_us + access_time_us + free_time_us
```

Use `access_time_us` when the question is:

```text
How fast is the access after preparation?
```

Use the total when the question is:

```text
What is the full cost of this allocation/preparation/access/free path?
```

## Summary

Use this mental model:

```text
--touch cold|warm
    Controls whether this specific allocation is pre-touched before measured access.

--warmup N
    Controls how many full benchmark runs happen before measured repetitions.

--managed-policy prefetch_*
    Controls explicit CUDA managed-memory placement before measured access.
```

For DGX Spark unified LPDDR experiments, this separation is important: cold/warm explores first-touch versus already-touched behavior, warmup improves statistical stability, and managed prefetch isolates CUDA managed-memory placement behavior.
