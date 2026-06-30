# spark-mem-microbench

Microbenchmarks for studying the memory system of the NVIDIA DGX Spark Box.

## Key features
- Multiple allocators: `malloc`, `cudaMalloc`, `cudaMallocManaged`, `cudaHostAlloc (default -> emulates cudaMallocHost)`, `malloc` + `cudaHostRegistered`
- Multiple access patterns:
    - Sequential read/write
    - Random read/write. Random writes use a deterministic shuffled permutation and write each element exactly once.
    - Cross-device access patterns (CPU↔GPU transfers)
    - Explicit transfers (H2D, D2H, roundtrip)
- Single benchmark element type: `bench::data_t` (`uint64_t`)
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