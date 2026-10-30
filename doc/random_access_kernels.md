# Random-access kernels

Random experiments support two implementations, selected with:

```text
--random-kernel shuffle|pointer_chase|all
--pointer-chase-chains auto|N
```

`shuffle` constructs one deterministic random permutation of the element
indices. Each access loads the next index from that permutation and then
accesses the payload. This is the existing random-access baseline.

`pointer_chase` constructs a random permutation and splits it into balanced,
disjoint cycles. The resulting `next[]` array maps each element to the next
element in its cycle. A worker starts at its chain start and repeatedly
executes:

```cpp
index = next[index];
value = data[index];
```

After one cycle, the worker has visited every element in that chain exactly
once. Pointer-chase reads repeat the traversal for `access_repeats`; writes
traverse once and write `index + 1` to each visited element.

The CPU implementation assigns chains to OpenMP iterations. With `auto`, the
default chain count is the CPU thread count, clamped to the number of elements.
The GPU implementation assigns one chain to each launched worker when the
allocation is large enough. With `auto`, its chain count is bounded by the
current launch geometry (`grid_size * block_size`) and targets at least 1024
elements per chain; small allocations use fewer chains. The current GPU launch
geometry is documented in [gpu_launch_geometry.md](gpu_launch_geometry.md).

An explicit `N` overrides these defaults and is clamped to the element count.
Using `--pointer-chase-chains 1` creates one random cycle and therefore the
classic sequential pointer-chase dependency chain over a random layout.

The pointer-chase plan is generated before repetitions. Its construction time
is reported in `index_generation_time_us`, while copying the metadata to the
GPU is outside the timed access interval. The CSV records the selected
`random_kernel` and actual `pointer_chase_chains`, so summaries must keep those
columns in their grouping keys.

This is a pointer chase with a payload load: each step loads `next[index]` and
then `data[index]`. It is suitable for studying irregular dependent accesses,
but its timing should not be interpreted as the latency of a pointer load in
isolation.

## GPU chunk layouts

Single-device GPU pointer-chase reads and writes additionally support:

```text
--pointer-chase-layout global|chunked_concurrent|chunked_serial
--pointer-chase-chunk-size SIZE
```

`global` is the default and retains the original permutation and cycles. The
chunk size defaults to 256 MiB and is ignored for global access.

`chunked_concurrent` shuffles indices independently inside each contiguous
chunk. The explicit `--pointer-chase-chains N` is distributed evenly across
chunks, and all chains are eligible in one kernel launch. Actual residency and
which chunks overlap depend on GPU scheduling.

`chunked_serial` constructs N chains **per chunk** and launches the same number
of workers for each successive chunk. Thus N matches the worker-chain count of
a global run, while the total graph contains `N * chunk_count` cycles. Both
chunked layouts visit every payload element exactly once per pass; they do not
use identical cycle partitions. Their per-chunk permutations are identical for
the same seed and chunk size.

Chunks must divide the payload size exactly. Concurrent chunks require N to
divide evenly across chunks. Each chunk must contain enough elements for its
chains. Chunked layouts require an explicit N and only support
`single_device + gpu + random + pointer_chase`. GPU worker counts must fit the
launch geometry. Existing CPU, producer-consumer and transfer modes retain
global traversal.

The complete payload and all metadata are allocated and copied before access
timing. Serial traversal does not allocate, free or copy between chunks. Reads
repeat each chunk's traversal `access_repeats` times before advancing; writes
visit it once. Preparation still follows the original cold/warm policies.

The raw CSV header is unchanged. `pointer_chase_chains` is the **total graph
cycle count**, which differs from workers per launch for serial chunks.
`access_time_us` includes the entire serial launch sequence, including gaps;
bandwidth uses the complete payload size (times read repeats). Serial chunks
also perform more checksum atomics and launch work than a global traversal.

`--pointer-chase-info-output PATH` writes JSONL diagnostics. The launcher enables
it for pointer-chase campaigns; direct chunked runs default to
`<output-csv>.pointer_chase.jsonl`. Records contain the execution ID, one-based
CSV data-row number, case identity, layout, chunk count/size, workers per launch,
total graph cycles, launch count, planned GPU/host metadata footprints and the
sum of per-launch CUDA-event intervals. They are appended so NCU application
replay retains each execution's evidence. Ordinary runs should use fresh output
paths; one execution's CSV must be joined only to that execution's records.
These are useful-payload throughput measurements, not DRAM bandwidth or pure
pointer-load latency.

Keep each layout/chunk-size configuration in a separate run directory. Existing
plots/summaries describe that directory's treatment; inspect its metadata and
sidecar when comparing directories. Raw merging of chunked runs is rejected
because the legacy schema cannot preserve their treatment and timing evidence.

## Small campaign through 1 GiB

```bash
for pc_layout in global chunked_serial; do
  MODE=single_device DEVICE=gpu ALLOCATOR=all \
  ACCESS_PATTERN=random ACCESS_OP=read,write RANDOM_KERNEL=pointer_chase \
  POINTER_CHASE_LAYOUT="$pc_layout" POINTER_CHASE_CHUNK_SIZE=256MiB \
  POINTER_CHASE_CHAINS=98304 SIZE=256MiB,512MiB,1GiB \
  TOUCH=warm MANAGED_POLICY=no_prefetch ACCESS_REPEATS=1 RANDOM_SEED=12345 \
  WARMUP=1 REPETITIONS=3 LARGE_ONLY=0 \
  CAMPAIGN_NAME="pc-${pc_layout}-until1GiB" ./scripts/run_microbench.sh
done
```

This creates two directories: 60 cases and 240 runs including warmups. The
256 MiB serial case has one chunk, serving as a consistency control. Use
`DRY_RUN=1` to preview the settings without constructing graphs or running
access kernels. For a small pilot, use `SIZE=16MiB`, 4 MiB chunks and 32 workers;
also include `chunked_concurrent` in the layout loop to exercise all modes.

## Verified host mappings

`--allocator mmap_small` and `--allocator mmap_thp` are opt-in experimental
host mappings. They use the same anonymous private `mmap` allocation and PMD
alignment, followed by `MADV_NOHUGEPAGE` or `MADV_HUGEPAGE` before initialization.
They are mapping variants, not renamed `malloc` allocations. `--allocator all`
continues to expand to the original five allocators.

Both require Linux, GPU pageable-memory access support, and
`single_device + gpu + random + pointer_chase + warm + no_prefetch`. Reads and
writes work with all pointer-chase layouts. Payload sizes must be positive
multiples of the PMD huge-page size read from
`/sys/kernel/mm/transparent_hugepage/hpage_pmd_size`. The base page size comes
from `sysconf`; neither is hardcoded. Mapping release uses `munmap` with the
original payload size. There is no `MADV_COLLAPSE`, host registration, extra
CPU first-touch, reserved hugetlb allocation or system-setting change.

Preparation still initializes the complete payload on the GPU. The benchmark
inspects `/proc/self/smaps` after preparation, before the access call, and after
access. Advice, initialization and inspections are outside access timing;
index allocation/copies and traversal kernels retain their existing behavior.
Page faults caused by timed access remain part of access time.

The automatic `<output-csv>.pointer_chase.jsonl` sidecar is also enabled for
global-layout runs using either mapping. Each mapping record has a
`host_mapping` object with `requested_policy`, `before`, `after`, and
`backing_changed`. Snapshots report availability, classification, explanatory
reason, VMA address bounds, resident bytes, `anon_huge_bytes`, kernel/MMU
page-size fields, and VMA flags. `backing_changed` compares classification and
huge coverage; it is null if either inspection is unavailable. These two
observations do not establish that backing remained unchanged at every instant.
An `available` snapshot means its counters were readable and attributable; its
classification can still be `unavailable` for a page-backing comparison.

Verification requires an exactly attributable VMA and full payload residency:

- `verified_small`: no anonymous huge coverage, base-page size fields, and the
  `nh` flag prohibiting THP.
- `verified_huge`: anonymous huge coverage equals the full payload. Page-size
  fields alone cannot establish huge backing and may still show base-page size.
- `mixed`: nonzero huge coverage smaller than the full payload.
- `unavailable`: missing/ambiguous evidence, incomplete residency, or an
  unverified fallback. A huge request with zero huge coverage is retained as
  fallback evidence, not labelled verified small solely from zero PMD coverage.

Allocation/advice failures produce failed benchmark rows. Verification failure
or huge-page fallback preserves the timing and diagnostic result. No implicit
retry or promotion is attempted. CPU mapping evidence does not independently
establish GPU translation granularity.

Keep treatments and their sidecars in separate campaign directories. Raw
merging of these runs is rejected, including global runs, because the legacy
CSV does not contain backing verification. Only compare page-size treatments
whose before/after observations have the intended verified classification and
unchanged coverage. Read/write checksums validate the traversal, not backing.

### First page-mapping campaign

Run these unprofiled read treatments separately after building the executable:

```bash
for mapping in mmap_small mmap_thp; do
  MODE=single_device DEVICE=gpu ALLOCATOR="$mapping" \
  ACCESS_PATTERN=random ACCESS_OP=read RANDOM_KERNEL=pointer_chase \
  POINTER_CHASE_LAYOUT=chunked_serial POINTER_CHASE_CHUNK_SIZE=512MiB \
  POINTER_CHASE_CHAINS=98304 SIZE=1GiB \
  TOUCH=warm MANAGED_POLICY=no_prefetch ACCESS_REPEATS=1 RANDOM_SEED=12345 \
  WARMUP=1 REPETITIONS=3 LARGE_ONLY=0 \
  CAMPAIGN_NAME="pc-pages-${mapping}-1GiB" ./scripts/run_microbench.sh
done
```

Check all measured records in the JSONL files before interpreting the plots.
The initial comparison needs consistent `verified_small` versus
`verified_huge` backing. If the huge request falls back, this is not a completed
huge-page comparison. Retain existing `malloc`/`cudaMalloc` results as
references; profile a verified contrast only after this unprofiled check.

For a small correctness pilot, use 16 MiB payloads, 4 MiB chunks and 32 chains.
If using the container workflow, rebuild the image to include the new options.
