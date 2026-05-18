# spark-mem-microbench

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

Check `scripts/README.txt` for getting more info about how to use the scripts.