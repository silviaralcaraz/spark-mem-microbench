# Refactor Status

The benchmark has moved from a legacy pattern-first workflow to a mode-oriented workflow.

## Implemented

- Internal experiment model based on `ExperimentCase` and `ExperimentMode`.
- Benchmark CLI supports:
  - `--mode single_device`
  - `--mode producer_consumer`
  - `--mode explicit_copy`
  - `--access-pattern`
  - `--access-op`
  - `--producer`
  - `--consumer`
  - `--copy-direction`
- CSV output includes `experiment_mode`.
- Summary and plotting scripts are mode-aware.
- `scripts/run_microbench.sh` launches one campaign mode at a time.
- `scripts/run_campaigns.sh` orchestrates all default modes.
- `run_campaigns.sh` creates one campaign root with per-mode subdirectories and a merged root `summary_memory_bench.csv`.
- `plot_data.sh` can replay either a campaign root or a mode subdirectory and infer mode from `metadata.txt`.

## Compatibility

- Legacy `--pattern` / `PATTERN` remains available for old commands.
- Legacy access-pattern labels are still present in CSV `access_pattern` and are used as specific operation/direction labels.
- New scripts should prefer `experiment_mode` for experiment-family selection.

## Remaining Cleanup Ideas

- Make focused plotting scripts gracefully no-op when a focused campaign has no matching rows.
- Update or remove legacy-only helper scripts if they become unused.
- Eventually shrink or remove `LegacyAccessPattern` once old CSV/CLI compatibility is no longer needed.
