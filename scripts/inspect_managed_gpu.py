#!/usr/bin/env python3

import argparse
from pathlib import Path

import pandas as pd


SIZE_ORDER = {
    "4KiB": 4 * 1024,
    "64KiB": 64 * 1024,
    "1MiB": 1 * 1024**2,
    "16MiB": 16 * 1024**2,
    "256MiB": 256 * 1024**2,
    "1GiB": 1 * 1024**3,
}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Inspect key cudaMallocManaged GPU cases."
    )

    parser.add_argument(
        "--input",
        required=True,
        help="Input benchmark CSV file.",
    )

    parser.add_argument(
        "--sizes",
        nargs="+",
        default=["256MiB", "1GiB"],
        help="Sizes to inspect.",
    )

    parser.add_argument(
        "--pattern",
        default=None,
        help="Optional access pattern filter, e.g. sequential_write.",
    )

    parser.add_argument(
        "--output",
        default=None,
        help="Optional output CSV file.",
    )

    args = parser.parse_args()

    input_path = Path(args.input)

    df = pd.read_csv(input_path)
    if "random_kernel" not in df.columns:
        df["random_kernel"] = "not_applicable"
    if "pointer_chase_chains" not in df.columns:
        df["pointer_chase_chains"] = 0
    if "cache_flush_time_us" not in df.columns:
        df["cache_flush_time_us"] = 0.0
    df = df[(df["warmup"] == False) & (df["status"] == "ok")].copy()

    df = df[
        (df["allocator"] == "cudaMallocManaged")
        & (df["access_device"] == "GPU")
        & (df["size_label"].isin(args.sizes))
    ]

    if args.pattern is not None:
        df = df[df["access_pattern"] == args.pattern]

    if df.empty:
        print("No rows matched the selected managed-GPU filters; skipping inspection.")
        return

    df = df.assign(
        total_time_us=lambda x:
            x["alloc_time_us"]
            + x["prefetch_time_us"]
            + x["cache_flush_time_us"]
            + x["access_time_us"]
            + x["free_time_us"],
        size_order=lambda x: x["size_label"].map(SIZE_ORDER),
    )

    group_cols = [
        "access_pattern",
        "random_kernel",
        "pointer_chase_chains",
        "touch_mode",
        "managed_policy",
        "size_label",
        "size_order",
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
        .sort_values(
            [
                "access_pattern",
                "random_kernel",
                "pointer_chase_chains",
                "size_order",
                "touch_mode",
                "managed_policy",
            ]
        )
        .drop(columns=["size_order"])
    )

    float_cols = summary.select_dtypes(include=["float64", "float32"]).columns
    summary[float_cols] = summary[float_cols].round(3)

    print(summary.to_string(index=False))

    if args.output is not None:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        summary.to_csv(output_path, index=False)
        print(f"\nSaved: {output_path}")


if __name__ == "__main__":
    main()