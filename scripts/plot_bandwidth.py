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

    if row["managed_policy"] != "not_applicable":
        base += f" | {row['managed_policy']}"

    return base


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

    args = parser.parse_args()

    input_path = Path(args.input)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(input_path)
    df = df[(df["warmup"] == False) & (df["status"] == "ok")].copy()

    if df.empty:
        raise RuntimeError("No valid non-warmup rows found.")

    df["size_order"] = df["size_label"].map(SIZE_ORDER)

    if args.patterns is not None:
        df = df[df["access_pattern"].isin(args.patterns)]

    if args.sizes is not None:
        df = df[df["size_label"].isin(args.sizes)]

    if args.large_only:
        df = df[df["size_order"] >= 16 * 1024**2]

    if df.empty:
        raise RuntimeError("No rows left after filtering.")

    group_cols = [
        "allocator",
        "access_device",
        "access_pattern",
        "touch_mode",
        "managed_policy",
        "size_label",
        "size_order",
    ]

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
        fig, ax = plt.subplots(figsize=(11, 6))

        combo_cols = [
            "allocator",
            "access_device",
            "touch_mode",
            "managed_policy",
        ]

        for combo, combo_df in pattern_df.groupby(combo_cols):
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