#!/usr/bin/env python3

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


SIZE_ORDER = {
    "4KiB": 4 * 1024,
    "64KiB": 64 * 1024,
    "1MiB": 1 * 1024**2,
    "16MiB": 16 * 1024**2,
    "256MiB": 256 * 1024**2,
    "1GiB": 1 * 1024**3,
}


REQUIRED_COLUMNS = {
    "allocator",
    "access_device",
    "access_pattern",
    "touch_mode",
    "managed_policy",
    "size_bytes",
    "size_label",
    "repetition",
    "warmup",
    "alloc_time_us",
    "initialization_time_us",
    "prefetch_time_us",
    "free_time_us",
    "access_time_us",
    "bandwidth_gb_s",
    "checksum",
    "status",
}


def parse_bool_series(series: pd.Series) -> pd.Series:
    if series.dtype == bool:
        return series

    return (
        series.astype(str)
        .str.strip()
        .str.lower()
        .map({"true": True, "false": False, "1": True, "0": False})
        .fillna(False)
        .astype(bool)
    )


def cv_percent(x: pd.Series) -> float:
    mean = x.mean()
    if mean == 0 or pd.isna(mean):
        return np.nan
    return 100.0 * x.std(ddof=1) / mean


def validate_columns(df: pd.DataFrame) -> None:
    missing = sorted(REQUIRED_COLUMNS - set(df.columns))
    if missing:
        raise RuntimeError(
            "Input CSV is missing required columns: " + ", ".join(missing)
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Summarize CUDA memory benchmark CSV results."
    )

    parser.add_argument(
        "--input",
        required=True,
        help="Input benchmark CSV file.",
    )

    parser.add_argument(
        "--output",
        default="results/summary_memory_bench.csv",
        help="Output summary CSV file.",
    )

    parser.add_argument(
        "--ignore-seed",
        action="store_true",
        help=(
            "Do not include random_seed in the grouping. "
            "Use only if you intentionally want to aggregate across seeds."
        ),
    )

    args = parser.parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(input_path)
    validate_columns(df)
    # Old explicit-copy results used an initialized source and untouched host
    # destination. Keep that asymmetric baseline separate from the new modes.
    legacy_mode = (df["experiment_mode"].eq("explicit_copy")
                   if "experiment_mode" in df.columns
                   else df["access_pattern"].str.startswith("copy_"))
    fallback_mode = pd.Series("not_applicable", index=df.index)
    fallback_mode.loc[legacy_mode] = "legacy"
    if "copy_buffer_mode" not in df.columns:
        df["copy_buffer_mode"] = fallback_mode
    else:
        df["copy_buffer_mode"] = df["copy_buffer_mode"].fillna(fallback_mode)

    # Keep older CSVs readable while ensuring new random implementations are
    # always separated in the summary grouping.
    if "random_kernel" not in df.columns:
        df["random_kernel"] = "not_applicable"
    if "pointer_chase_chains" not in df.columns:
        df["pointer_chase_chains"] = 0
    if "cache_flush_time_us" not in df.columns:
        df["cache_flush_time_us"] = 0.0

    df["warmup"] = parse_bool_series(df["warmup"])

    df = df[(df["warmup"] == False) & (df["status"] == "ok")].copy()

    if df.empty:
        raise RuntimeError("No valid non-warmup rows found.")

    df["size_order"] = df["size_label"].map(SIZE_ORDER)

    # Fallback for custom sizes not listed in SIZE_ORDER.
    df["size_order"] = df["size_order"].fillna(df["size_bytes"])

    df["total_time_us"] = (
        df["alloc_time_us"]
        + df["prefetch_time_us"]
        + df["cache_flush_time_us"]
        + df["access_time_us"]
        + df["free_time_us"]
    )

    phase_columns = {
        "producer_time_us",
        "consumer_time_us",
        "end_to_end_time_us",
        "producer_bandwidth_gb_s",
        "consumer_bandwidth_gb_s",
        "end_to_end_throughput_gb_s",
    }
    phase_metrics_available = phase_columns.issubset(df.columns)

    if phase_metrics_available:
        measured_time_us = df["end_to_end_time_us"].where(
            df["end_to_end_time_us"] > 0,
            df["access_time_us"],
        )
        df["total_time_us"] = (
            df["alloc_time_us"]
            + df["prefetch_time_us"]
        + df["cache_flush_time_us"]
            + measured_time_us
            + df["free_time_us"]
        )

    group_cols = []

    if "experiment_mode" in df.columns:
        group_cols.append("experiment_mode")

    if "cpu_threads" in df.columns:
        group_cols.append("cpu_threads")

    if "access_repeats" in df.columns:
        group_cols.append("access_repeats")

    if "cpu_read_kernel" in df.columns:
        group_cols.append("cpu_read_kernel")

    group_cols.extend([
        "allocator",
        "access_device",
        "random_kernel",
        "access_pattern",
        "touch_mode",
        "managed_policy",
        "copy_buffer_mode",
        "pointer_chase_chains",
        "size_label",
        "size_order",
    ])

    if "random_seed" in df.columns and not args.ignore_seed:
        group_cols.append("random_seed")

    summary = (
        df.groupby(group_cols)
        .agg(
            reps=("access_time_us", "count"),

            alloc_median_us=("alloc_time_us", "median"),
            alloc_mean_us=("alloc_time_us", "mean"),
            alloc_cv_percent=("alloc_time_us", cv_percent),
            initialization_median_us=("initialization_time_us", "median"),
            initialization_mean_us=("initialization_time_us", "mean"),
            initialization_cv_percent=("initialization_time_us", cv_percent),
            cache_flush_median_us=("cache_flush_time_us", "median"),
            cache_flush_mean_us=("cache_flush_time_us", "mean"),
            cache_flush_cv_percent=("cache_flush_time_us", cv_percent),

            prefetch_median_us=("prefetch_time_us", "median"),
            prefetch_mean_us=("prefetch_time_us", "mean"),
            prefetch_cv_percent=("prefetch_time_us", cv_percent),

            access_median_us=("access_time_us", "median"),
            access_mean_us=("access_time_us", "mean"),
            access_cv_percent=("access_time_us", cv_percent),

            free_median_us=("free_time_us", "median"),
            free_mean_us=("free_time_us", "mean"),
            free_cv_percent=("free_time_us", cv_percent),

            total_median_us=("total_time_us", "median"),
            total_mean_us=("total_time_us", "mean"),
            total_cv_percent=("total_time_us", cv_percent),

            bandwidth_median_gb_s=("bandwidth_gb_s", "median"),
            bandwidth_mean_gb_s=("bandwidth_gb_s", "mean"),
            bandwidth_cv_percent=("bandwidth_gb_s", cv_percent),
        )
        .reset_index()
        .sort_values(group_cols)
    )

    if phase_metrics_available:
        phase_summary = (
            df.groupby(group_cols)
            .agg(
                producer_median_us=("producer_time_us", "median"),
                producer_mean_us=("producer_time_us", "mean"),
                producer_bandwidth_median_gb_s=("producer_bandwidth_gb_s", "median"),
                consumer_median_us=("consumer_time_us", "median"),
                consumer_mean_us=("consumer_time_us", "mean"),
                consumer_bandwidth_median_gb_s=("consumer_bandwidth_gb_s", "median"),
                end_to_end_median_us=("end_to_end_time_us", "median"),
                end_to_end_mean_us=("end_to_end_time_us", "mean"),
                end_to_end_throughput_median_gb_s=("end_to_end_throughput_gb_s", "median"),
            )
            .reset_index()
        )
        summary = summary.merge(phase_summary, on=group_cols, how="left")

    summary = summary.drop(columns=["size_order"])

    float_cols = summary.select_dtypes(include=["float64", "float32"]).columns
    summary[float_cols] = summary[float_cols].round(3)

    print("\n=== FULL SUMMARY ===\n")
    print(summary.to_string(index=False))

    summary.to_csv(output_path, index=False)
    print(f"\nSaved: {output_path}")


if __name__ == "__main__":
    main()