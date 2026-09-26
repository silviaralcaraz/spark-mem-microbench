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
