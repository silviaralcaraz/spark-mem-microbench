#!/usr/bin/env python3

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def sanitize_filename(value: str) -> str:
    return (
        value.replace(" ", "_")
        .replace("/", "-")
        .replace(":", "-")
        .replace("+", "plus")
    )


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


def label_for_row(row: pd.Series) -> str:
    base = f"{row['allocator']} | {row['access_device']} | {row['touch_mode']}"

    if row["managed_policy"] != "not_applicable":
        base += f" | {row['managed_policy']}"

    return base


def filter_by_mode(df: pd.DataFrame, mode: str) -> pd.DataFrame:
    if mode == "all":
        return df

    if "experiment_mode" not in df.columns:
        raise RuntimeError("Input CSV is missing required column for --mode: experiment_mode")

    return df[df["experiment_mode"] == mode].copy()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Plot bandwidth results from CUDA memory benchmark CSV."
    )

    parser.add_argument(
        "--input",
        required=True,
        help="Input benchmark CSV file.",
    )

    parser.add_argument(
        "--output-dir",
        default="results/plots/bandwidth",
        help="Directory where PNG plots will be written.",
    )

    parser.add_argument(
        "--patterns",
        nargs="+",
        default=None,
        help="Optional list of access patterns to plot.",
    )

    parser.add_argument(
        "--sizes",
        nargs="+",
        default=None,
        help="Optional list of size labels to include.",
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

    if "warmup" not in df.columns:
        raise RuntimeError("Input CSV is missing required column: warmup")

    df["warmup"] = parse_bool_series(df["warmup"])
    df = df[(df["warmup"] == False) & (df["status"] == "ok")].copy()
    df = filter_by_mode(df, args.mode)

    if df.empty:
        print("No rows left after warmup/status/mode filtering; skipping bandwidth plots.")
        return

    if "size_bytes" not in df.columns:
        raise RuntimeError("Input CSV is missing required column: size_bytes")

    df["size_order"] = df["size_bytes"]

    if args.patterns is not None:
        df = df[df["access_pattern"].isin(args.patterns)]

    if args.sizes is not None:
        df = df[df["size_label"].isin(args.sizes)]

    if args.large_only:
        df = df[df["size_order"] >= 16 * 1024**2]

    if df.empty:
        print("No rows left after selected filters; skipping bandwidth plots.")
        return

    output_dir.mkdir(parents=True, exist_ok=True)

    group_cols = [
        "allocator",
        "access_device",
        "access_pattern",
        "touch_mode",
        "managed_policy",
        "size_label",
        "size_order",
    ]

    if "random_seed" in df.columns:
        group_cols.append("random_seed")

    summary = (
        df.groupby(group_cols)
        .agg(
            bandwidth_median_gb_s=("bandwidth_gb_s", "median"),
            bandwidth_mean_gb_s=("bandwidth_gb_s", "mean"),
            reps=("bandwidth_gb_s", "count"),
        )
        .reset_index()
        .sort_values(["access_pattern", "size_order"])
    )

    for pattern, pattern_df in summary.groupby("access_pattern"):
        fig, ax = plt.subplots(figsize=(12, 6))

        combo_cols = [
            "allocator",
            "access_device",
            "touch_mode",
            "managed_policy",
        ]

        for _, combo_df in pattern_df.groupby(combo_cols):
            combo_df = combo_df.sort_values("size_order")

            first_row = combo_df.iloc[0]
            label = label_for_row(first_row)

            ax.plot(
                combo_df["size_label"],
                combo_df["bandwidth_median_gb_s"],
                marker="o",
                label=label,
            )

        ax.set_title(f"Bandwidth - {pattern}")
        ax.set_xlabel("Buffer size")
        ax.set_ylabel("Median bandwidth [GB/s]")
        ax.grid(True, axis="y", alpha=0.3)
        ax.legend(fontsize=8)
        fig.tight_layout()

        output_file = output_dir / f"bandwidth_{sanitize_filename(pattern)}.png"
        fig.savefig(output_file, dpi=200)
        plt.close(fig)

        print(f"Saved: {output_file}")


if __name__ == "__main__":
    main()