#!/usr/bin/env python3

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


SIZE_ORDER = {
    "4KiB": 4 * 1024,
    "64KiB": 64 * 1024,
    "1MiB": 1 * 1024**2,
    "16MiB": 16 * 1024**2,
    "256MiB": 256 * 1024**2,
    "1GiB": 1 * 1024**3,
}


def sanitize_filename(value: str) -> str:
    return (
        value.replace(" ", "_")
        .replace("/", "-")
        .replace(":", "-")
        .replace("+", "plus")
    )


def label_for_row(row: pd.Series) -> str:
    base = f"{row['allocator']} | {row['access_device']} | {row['touch_mode']}"

    if row.get("copy_buffer_mode", "not_applicable") != "not_applicable":
        base += f" | {row['copy_buffer_mode']}"
    if row["managed_policy"] != "not_applicable":
        base += f" | {row['managed_policy']}"
    if row.get("random_kernel", "not_applicable") != "not_applicable":
        base += f" | random={row['random_kernel']}"
    if int(row.get("pointer_chase_chains", 0)) > 0:
        base += f" | chains={int(row['pointer_chase_chains'])}"

    return base


def plot_metric(summary: pd.DataFrame, metric: str, ylabel: str, output_file: Path) -> None:
    fig, ax = plt.subplots(figsize=(11, 6))

    combo_cols = [
        "allocator",
        "access_device",
        "touch_mode",
        "managed_policy",
        "copy_buffer_mode",
        "random_kernel",
        "pointer_chase_chains",
    ]

    for combo, combo_df in summary.groupby(combo_cols):
        combo_df = combo_df.sort_values("size_order")
        first_row = combo_df.iloc[0]
        label = label_for_row(first_row)

        ax.plot(
            combo_df["size_label"],
            combo_df[metric],
            marker="o",
            label=label,
        )

    ax.set_title(ylabel)
    ax.set_xlabel("Buffer size")
    ax.set_ylabel(ylabel)
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()

    fig.savefig(output_file, dpi=200)
    plt.close(fig)

    print(f"Saved: {output_file}")


def filter_by_mode(df: pd.DataFrame, mode: str) -> pd.DataFrame:
    if mode == "all":
        return df

    if "experiment_mode" not in df.columns:
        raise RuntimeError("Input CSV is missing required column for --mode: experiment_mode")

    return df[df["experiment_mode"] == mode].copy()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Plot allocation, cache-flush, prefetch, free, and total times."
    )

    parser.add_argument(
        "--input",
        required=True,
        help="Input benchmark CSV file.",
    )

    parser.add_argument(
        "--output-dir",
        default="results/plots/times",
        help="Directory where PNG plots will be written.",
    )

    parser.add_argument(
        "--pattern",
        default="sequential_write",
        help="Access pattern to use for time plots.",
    )

    parser.add_argument(
        "--large-only",
        action="store_true",
        help="Only plot 16MiB and larger.",
    )

    parser.add_argument(
        "--mode",
        choices=["all", "single_device", "producer_consumer", "explicit_copy"],
        default="all",
        help="Experiment mode to plot.",
    )

    args = parser.parse_args()

    input_path = Path(args.input)
    output_dir = Path(args.output_dir)

    df = pd.read_csv(input_path)
    legacy_mode = (df["experiment_mode"].eq("explicit_copy")
                   if "experiment_mode" in df.columns
                   else df["access_pattern"].str.startswith("copy_"))
    fallback_mode = pd.Series("not_applicable", index=df.index)
    fallback_mode.loc[legacy_mode] = "legacy"
    if "copy_buffer_mode" not in df.columns:
        df["copy_buffer_mode"] = fallback_mode
    else:
        df["copy_buffer_mode"] = df["copy_buffer_mode"].fillna(fallback_mode)
    if "random_kernel" not in df.columns:
        df["random_kernel"] = "not_applicable"
    if "pointer_chase_chains" not in df.columns:
        df["pointer_chase_chains"] = 0
    if "cache_flush_time_us" not in df.columns:
        df["cache_flush_time_us"] = 0.0
    df = df[(df["warmup"] == False) & (df["status"] == "ok")].copy()
    df = filter_by_mode(df, args.mode)

    if df.empty:
        print("No rows left after warmup/status/mode filtering; skipping time plots.")
        return

    df = df[df["access_pattern"] == args.pattern].copy()

    if df.empty:
        print(f"No rows found for access pattern {args.pattern}; skipping time plots.")
        return

    df["size_order"] = df["size_bytes"]

    if args.large_only:
        df = df[df["size_order"] >= 16 * 1024**2]

    if df.empty:
        print("No rows left after size filtering; skipping time plots.")
        return

    output_dir.mkdir(parents=True, exist_ok=True)

    df["lifecycle_phase_time_us"] = df["access_time_us"]
    pipeline_mask = df["access_pattern"] == "copy_h2d_gpu_read"
    df.loc[pipeline_mask, "lifecycle_phase_time_us"] = df.loc[
        pipeline_mask, "end_to_end_time_us"
    ]

    df["total_time_us"] = (
        df["alloc_time_us"]
        + df["prefetch_time_us"]
        + df["cache_flush_time_us"]
        + df["lifecycle_phase_time_us"]
        + df["free_time_us"]
    )

    group_cols = [
        "allocator",
        "access_device",
        "touch_mode",
        "managed_policy",
        "copy_buffer_mode",
        "random_kernel",
        "pointer_chase_chains",
        "size_label",
        "size_order",
    ]

    summary = (
        df.groupby(group_cols)
        .agg(
            alloc_median_us=("alloc_time_us", "median"),
            prefetch_median_us=("prefetch_time_us", "median"),
            cache_flush_median_us=("cache_flush_time_us", "median"),
            access_median_us=("access_time_us", "median"),
            free_median_us=("free_time_us", "median"),
            total_median_us=("total_time_us", "median"),
            reps=("access_time_us", "count"),
        )
        .reset_index()
        .sort_values(["size_order"])
    )

    suffix = sanitize_filename(args.pattern)

    plot_metric(
        summary,
        "alloc_median_us",
        f"Median allocation time [us] - {args.pattern}",
        output_dir / f"allocation_time_{suffix}.png",
    )

    plot_metric(
        summary,
        "prefetch_median_us",
        f"Median prefetch time [us] - {args.pattern}",
        output_dir / f"prefetch_time_{suffix}.png",
    )

    plot_metric(
        summary,
        "cache_flush_median_us",
        f"Median GPU cache flush time [us] - {args.pattern}",
        output_dir / f"cache_flush_time_{suffix}.png",
    )

    plot_metric(
        summary,
        "access_median_us",
        f"Median access time [us] - {args.pattern}",
        output_dir / f"access_time_{suffix}.png",
    )

    plot_metric(
        summary,
        "free_median_us",
        f"Median free time [us] - {args.pattern}",
        output_dir / f"free_time_{suffix}.png",
    )

    plot_metric(
        summary,
        "total_median_us",
        f"Median total time [us] - {args.pattern}",
        output_dir / f"total_time_{suffix}.png",
    )


if __name__ == "__main__":
    main()
