# GPU launch geometry and `n`

This document explains the CUDA launch geometry used by the benchmark and how
the requested allocation size is converted to the kernel argument `n`.

## Launch configuration

The kernel is launched in `src/gpu_access.cu` as:

```cpp
gpu_init_kernel<<<config.grid_size, config.block_size>>>(data, n);
```

The default structure is:

```cpp
struct GPULaunchConfig
{
    int grid_size = 1;
    int block_size = 256;
};
```

However, GPU benchmark paths call `make_gpu_launch_config()`. That function
reads the device properties and replaces the default grid size with:

```cpp
config.grid_size = std::max(1, prop.multiProcessorCount * 8);
```

Let `S` be `prop.multiProcessorCount`, the number of SMs reported by CUDA.
The resulting launch geometry is therefore:

| Quantity | Value |
|---|---:|
| Grids launched | 1 |
| Blocks in the grid | `8 × S` |
| Threads per block | 256 |
| Total launched threads | `2,048 × S` |
| Warps per block | 8 |
| Total launched warps | `64 × S` |
| SMs potentially available | `S` |

For a 48-SM GB10 configuration, this becomes:

| Quantity | Value |
|---|---:|
| Grids launched | 1 |
| Blocks | 384 |
| Threads | 98,304 |
| Warps | 3,072 |
| SMs potentially available | 48 |

The grid contains 384 blocks; it does not mean that block 0 through block 7
are permanently assigned to SM 0, block 8 through block 15 to SM 1, and so on.
CUDA schedules blocks dynamically. The code provides enough blocks to keep all
SMs eligible for work, but exact resident blocks, threads, and warps depend on
hardware limits and kernel resource usage.

The actual number of SMs active at a particular instant must be measured with
profiling tools such as Nsight Compute. The launch configuration alone only
gives the number of SMs that can potentially receive blocks.

## How `n` is calculated

The requested size is interpreted as bytes. The benchmark normalizes it with:

```cpp
n_elements = requested_bytes / sizeof(bench::data_t);
n_bytes = n_elements * sizeof(bench::data_t);
```

`bench::data_t` is `uint64_t`, so each element occupies 8 bytes:

```text
n = size_in_bytes / 8
```

The normalized `n_elements` value is passed to the GPU initialization and
access functions. The kernels then use a grid-stride loop:

```cpp
size_t tid = blockIdx.x * blockDim.x + threadIdx.x;
size_t stride = blockDim.x * gridDim.x;

for (size_t i = tid; i < n; i += stride)
{
    // Process data[i]
}
```

Consequently, the grid processes the complete allocation even when `n` is
larger than the number of launched threads.

## Complete table through 32 GiB

The following table uses the size sequence from the benchmark until-32-GiB
campaign. These values are binary sizes (`KiB`, `MiB`, and `GiB`). It assumes
the device reports 48 SMs. The grid, block, thread, warp, and SM columns are
therefore the same for every allocation size; only `n` changes.

| Allocation size | `n` elements | Grids | Blocks launched | Threads launched | Warps launched | SMs potentially used |
|---:|---:|---:|---:|---:|---:|---:|
| 4 KiB | 512 | 1 | 384 | 98,304 | 3,072 | 48 |
| 64 KiB | 8,192 | 1 | 384 | 98,304 | 3,072 | 48 |
| 1 MiB | 131,072 | 1 | 384 | 98,304 | 3,072 | 48 |
| 16 MiB | 2,097,152 | 1 | 384 | 98,304 | 3,072 | 48 |
| 24 MiB | 3,145,728 | 1 | 384 | 98,304 | 3,072 | 48 |
| 256 MiB | 33,554,432 | 1 | 384 | 98,304 | 3,072 | 48 |
| 1 GiB | 134,217,728 | 1 | 384 | 98,304 | 3,072 | 48 |
| 2 GiB | 268,435,456 | 1 | 384 | 98,304 | 3,072 | 48 |
| 4 GiB | 536,870,912 | 1 | 384 | 98,304 | 3,072 | 48 |
| 8 GiB | 1,073,741,824 | 1 | 384 | 98,304 | 3,072 | 48 |
| 16 GiB | 2,147,483,648 | 1 | 384 | 98,304 | 3,072 | 48 |
| 32 GiB | 4,294,967,296 | 1 | 384 | 98,304 | 3,072 | 48 |

For 32 GiB specifically:

```text
size in bytes = 34,359,738,368
n             = 4,294,967,296
```

With 48 SMs, the 32 GiB kernel still launches 384 blocks and 98,304 threads.
Each thread processes multiple elements using the grid-stride loop.

## Launched work versus useful data work

For a 48-SM configuration, the launch always contains 384 blocks, 98,304
threads, and 3,072 warps. For small allocations, some of those threads reach
the loop but find no element to process:

| Allocation size | `n` | Blocks with data | Threads processing data | Warps processing data | Maximum SMs with useful data work |
|---:|---:|---:|---:|---:|---:|
| 4 KiB | 512 | 2 | 512 | 16 | 2 |
| 64 KiB | 8,192 | 32 | 8,192 | 256 | 32 |
| 1 MiB and larger | at least 131,072 | 384 | 98,304 | 3,072 | 48 |

For 1 MiB and larger, every launched thread processes at least one element.
For larger allocations, the same threads make additional grid-stride loop
iterations.

These are upper-bound/work-coverage figures, not a measurement of simultaneous
occupancy. The CUDA scheduler may assign blocks differently, and the observed
active SM count should be obtained from a profiler.

## 32 GiB random-access consideration

Random-access experiments also create an index array. `bench::index_t` is a
`uint32_t`, so a 32 GiB allocation has 4,294,967,296 valid element indices and
the largest index (`n - 1`) is `UINT32_MAX`. The index array itself requires
approximately 16 GiB in addition to the 32 GiB data allocation.
