import argparse
from pathlib import Path

import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare cudaMallocManaged GPU prefetch policies."
    )

    parser.add_argument(
        "--input",
        required=True,
        help="Input benchmark CSV file.",
    )

    parser.add_argument(
        "--pattern",
        default="sequential_write",
        help="Access pattern to inspect.",
    )

    parser.add_argument(
        "--sizes",
        nargs="+",
        default=["256MiB", "1GiB"],
        help="Sizes to inspect.",
    )

    args = parser.parse_args()

    df = pd.read_csv(args.input)
    if "random_kernel" not in df.columns:
        df["random_kernel"] = "not_applicable"
    if "pointer_chase_chains" not in df.columns:
        df["pointer_chase_chains"] = 0
    if "cache_flush_time_us" not in df.columns:
        df["cache_flush_time_us"] = 0.0

    df = df[
        (df["warmup"] == False)
        & (df["status"] == "ok")
        & (df["allocator"] == "cudaMallocManaged")
        & (df["access_device"] == "GPU")
        & (df["access_pattern"] == args.pattern)
        & (df["size_label"].isin(args.sizes))
    ].copy()

    if df.empty:
        print("No rows matched the selected managed-prefetch filters; skipping comparison.")
        return

    df["total_time_us"] = (
        df["alloc_time_us"]
        + df["prefetch_time_us"]
        + df["cache_flush_time_us"]
        + df["access_time_us"]
        + df["free_time_us"]
    )

    group_cols = [
        "size_label",
        "touch_mode",
        "managed_policy",
        "random_kernel",
        "pointer_chase_chains",
    ]

    summary = (
        df.groupby(group_cols)
        .agg(
            reps=("access_time_us", "count"),
            alloc_median_us=("alloc_time_us", "median"),
            prefetch_median_us=("prefetch_time_us", "median"),
            cache_flush_median_us=("cache_flush_time_us", "median"),
            access_median_us=("access_time_us", "median"),
            free_median_us=("free_time_us", "median"),
            total_median_us=("total_time_us", "median"),
            bandwidth_median_gb_s=("bandwidth_gb_s", "median"),
        )
        .reset_index()
    )

    print("\n=== Managed-memory GPU summary ===\n")
    print(summary.round(3).to_string(index=False))

    rows = []

    for size_label in args.sizes:
        for touch_mode in ["cold", "warm"]:
            kernels = summary[
                (summary["size_label"] == size_label)
                & (summary["touch_mode"] == touch_mode)
                & (summary["managed_policy"] == "no_prefetch")
            ][["random_kernel", "pointer_chase_chains"]].drop_duplicates()

            for random_kernel, chains in kernels.itertuples(index=False):
                base = summary[
                    (summary["size_label"] == size_label)
                    & (summary["touch_mode"] == touch_mode)
                    & (summary["managed_policy"] == "no_prefetch")
                    & (summary["random_kernel"] == random_kernel)
                    & (summary["pointer_chase_chains"] == chains)
                ]

                pref = summary[
                    (summary["size_label"] == size_label)
                    & (summary["touch_mode"] == touch_mode)
                    & (summary["managed_policy"] == "prefetch_to_gpu")
                    & (summary["random_kernel"] == random_kernel)
                    & (summary["pointer_chase_chains"] == chains)
                ]

                if base.empty or pref.empty:
                    continue

                base = base.iloc[0]
                pref = pref.iloc[0]

                rows.append(
                    {
                    "size_label": size_label,
                    "touch_mode": touch_mode,
                    "random_kernel": base["random_kernel"],
                    "pointer_chase_chains": base["pointer_chase_chains"],
                    "no_prefetch_access_us": base["access_median_us"],
                    "prefetch_access_us": pref["access_median_us"],
                    "access_speedup": base["access_median_us"] / pref["access_median_us"],
                    "no_prefetch_total_us": base["total_median_us"],
                    "prefetch_total_us": pref["total_median_us"],
                    "total_speedup": base["total_median_us"] / pref["total_median_us"],
                    "prefetch_cost_us": pref["prefetch_median_us"],
                }
            )

    comparison = pd.DataFrame(rows)

    if comparison.empty:
        print("\nNo complete no_prefetch/prefetch_to_gpu pairs found; skipping speedup comparison.")
        return

    print("\n=== Prefetch speedups ===\n")
    print(comparison.round(3).to_string(index=False))


if __name__ == "__main__":
    main()