# Refactor (June'26): TODOs

- Launcher script support for MODE=....
- Named experiment/campaign scripts.
- Analysis scripts updated around independent experiment CSVs.

-----

- Optional CSV column like experiment_mode.

Because of this change some python scripts would be modify in the future to include that column:
- scripts/summarize_results.py
- scripts/plot_bandwidth.py
- scripts/plot_allocation_times.py
- scripts/inspect_managed_gpu.py
- scripts/plot_cross_device.py
- scripts/compare_managed_prefetch.py

Those will still run, but they will not include experiment_mode in their summaries/plot grouping. It's no problematic if -> one CSV per mode. Problematic if --mode is used (in this case names of experiments must be added).