# Refactor Status

The benchmark now uses a mode-oriented experiment model. The old legacy access-pattern enum and helper APIs have been removed.

## Implemented

- Internal experiment model based on `ExperimentCase` and `ExperimentMode`.
- Benchmark CLI supports clean experiment dimensions:
  - `--mode single_device`
  - `--mode producer_consumer`
  - `--mode explicit_copy`
  - `--access-pattern sequential|random`
  - `--access-op read|write`
  - `--producer cpu|gpu`
  - `--consumer cpu|gpu`
  - `--copy-direction h2d|d2h|roundtrip`
- `--pattern` / `PATTERN` remains as a compatibility alias for old commands, but it is translated into clean experiment filters at the CLI boundary.
- CSV output includes `experiment_mode`.
- Summary and plotting scripts are mode-aware.
- `scripts/run_microbench.sh` launches one campaign mode at a time.
- `scripts/run_campaigns.sh` orchestrates all default modes.
- `run_campaigns.sh` creates one campaign root with per-mode subdirectories and a merged root `summary_memory_bench.csv`.
- `plot_data.sh` can replay either a campaign root or a mode subdirectory and infer mode from `metadata.txt`.

## Current Compatibility

The CSV `access_pattern` column still stores specific operation/direction labels used by plots and analysis:

```text
sequential_read
sequential_write
random_read
random_write
cross_device_cpu_write_gpu_read
cross_device_gpu_write_cpu_read
copy_h2d
copy_d2h
copy_roundtrip
```

New scripts should use `experiment_mode` for experiment-family selection. Use `access_pattern` only as the concrete case label inside a mode.

## Remaining Cleanup Ideas

- Decide later whether to remove the `--pattern` / `PATTERN` compatibility alias from user-facing scripts.
- Make focused plotting scripts gracefully no-op when a focused campaign has no matching rows.
