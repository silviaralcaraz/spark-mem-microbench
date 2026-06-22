# spark-mem-microbench

CUDA memory benchmark for testing different memory allocation strategies, access patterns, and architectures (Discrete GPU, Spark with ATS, GraceHopper with NVLink+ATS).

## Key features
- Multiple allocators: `malloc`, `cudaMalloc`, `cudaMallocManaged`, `cudaHostAlloc (default -> emulates cudaMallocHost)`, `malloc` + `cudaHostRegistered`
- Multiple access patterns:
    - Sequential read/write
    - Random read
    - Cross-device access patterns (CPU↔GPU transfers)
    - Explicit transfers (H2D, D2H, roundtrip)
- Multiple data types: int16, int32, int64, float32, float64
- Architecture support: Discrete, Unified Memory.
- Touch modes: Cold (uninitialized) and Warm (pre-initialized)
- Managed memory policies: No prefetch, prefetch to CPU, prefetch to GPU.

## Compilation

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

## Simple execution

```bash
./build/cuda_memory_bench --help
```


## Automatize the experiments

```bash
chmod +x scripts/*.py
chmod +x scripts/run_microbench.sh
```

```bash
./scripts/run_microbench.sh
```

See `scripts/README.txt` for detailed documentation on experiment configuration and analysis.