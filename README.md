# spark-mem-microbench

Microbenchmarks for studying the memory system of the NVIDIA DGX Spark using CUDA.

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
- CPU kernels are parallelized with OpenMP.
- Managed-memory policies:
  - no prefetch
  - prefetch to CPU
  - prefetch to GPU
- Fixed benchmark element type: `bench::data_t` (`uint64_t`).

## Requirements
- C++17
- OpenMP
- CUDA Toolkit + a compatible NVIDIA driver.
- CMake 3.22 or newer and Make or Ninja.
- Target platform: Linux on NVIDIA DGX Spark (ARM64/GB10).


## Tested platform

The software was tested on a NVIDIA DGX Spark using:
| Component | Version |
|---|---|
| Operating system | Ubuntu 24.04.3 LTS, ARM64 (`aarch64`) |
| CUDA Toolkit | 13.0 (`nvcc` 13.0.88) |
| NVIDIA driver | 580.95.05 |
| C++ / CUDA C++ standard | C++17 |
| C++ compiler | GNU GCC/G++ 13.3.0 |
| CMake | 3.28.3 |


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

The analysis and plotting scripts require Python 3.11 or newer with `pip` and `venv`, plus
NumPy, pandas, and Matplotlib pinned in [requirements.txt](requirements.txt).
Create the local virtual environment with:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

`.venv/` is local machine state and is ignored by git. `requirements.txt` is the reproducible environment spec.

## Scripts

Run all default modes (`run_campaigns.sh`):

```bash
./scripts/run_campaigns.sh
```

Run one mode (`run_microbench.sh`):

```bash
MODE=single_device ./scripts/run_microbench.sh
MODE=producer_consumer ./scripts/run_microbench.sh
MODE=explicit_copy ./scripts/run_microbench.sh
```

Results are saved under `results/<timestamp>-campaign/`, with one subdirectory
per mode and a merged `summary_memory_bench.csv`. Set `CAMPAIGN_NAME=<name>`
to change the campaign suffix.

See [scripts/README.md](scripts/README.md) for campaign options, examples,
measurement details, and analysis commands.

## Profiling on DGX Spark

The provided [Dockerfile](containers/Dockerfile.spark) and
[container instructions](doc/container_reproducibility.md) support GPU profiling
on the DGX Spark, where our user accounts lack direct access to GPU performance
counters. The image uses CUDA 13.0 and includes Nsight Compute.

The profiling wrapper starts the container with `--gpus all --cap-add=SYS_ADMIN`
to grant the required profiling capability. This requires Docker with NVIDIA GPU
support and permission to launch containers with that capability. See
[NVIDIA's profiling permissions guide](https://developer.nvidia.com/ERR_NVGPUCTRPERM)
for details.
