#!/usr/bin/env python3

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


QUIET_LEGEND_VALUES = {
    "warm",
    "no_prefetch",
    "not_applicable",
}


def sanitize_filename(value: str) -> str:
    return (
        str(value)
        .replace(" ", "_")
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


def unique_values(df: pd.DataFrame, column: str) -> list[str]:
    if column not in df.columns:
        return []
    return sorted(str(value) for value in df[column].dropna().unique())


def should_show_column(df: pd.DataFrame, column: str) -> bool:
    values = unique_values(df, column)
    if len(values) > 1:
        return True
    if len(values) == 1 and values[0] not in QUIET_LEGEND_VALUES:
        return True
    return False


def label_value(row: pd.Series, column: str) -> str:
    if column == "cpu_threads":
        return f"threads={int(row[column])}"
    if column == "cpu_read_kernel":
        return f"kernel={row[column]}"
    if column == "random_kernel":
        return f"random={row[column]}"
    if column == "pointer_chase_chains":
        return f"chains={int(row[column])}"
    return str(row[column])


def label_for_row(row: pd.Series, label_cols: list[str]) -> str:
    parts = [label_value(row, column) for column in label_cols]
    return " | ".join(parts) if parts else "measurement"


def filter_by_mode(df: pd.DataFrame, mode: str) -> pd.DataFrame:
    if mode == "all":
        return df

    if "experiment_mode" not in df.columns:
        raise RuntimeError("Input CSV is missing required column for --mode: experiment_mode")

    return df[df["experiment_mode"] == mode].copy()


def is_single_device_summary(summary: pd.DataFrame, mode: str) -> bool:
    if mode == "single_device":
        return True
    if mode != "all":
        return False
    if "experiment_mode" not in summary.columns:
        return False
    return set(summary["experiment_mode"].dropna().unique()) == {"single_device"}


def title_for_plot(pattern: str, device: str | None = None) -> str:
    pretty_pattern = pattern.replace("_", " ")
    if device is None:
        return f"Bandwidth - {pretty_pattern}"
    return f"Bandwidth - {device} {pretty_pattern}"

def should_show_cpu_threads(df):
    if "cpu_threads" not in df.columns:
        return False
    values = sorted({
        int(v) for v in df["cpu_threads"].dropna().unique()
        if int(v) > 0
    })
    return len(values) > 1


def bandwidth_label_cols(df: pd.DataFrame, candidate_cols: list[str]) -> list[str]:
    label_cols: list[str] = ["allocator"]

    for column in candidate_cols:
        if should_show_column(df, column):
            label_cols.append(column)

    if should_show_cpu_threads(df):
        label_cols.append("cpu_threads")

    if "cpu_read_kernel" in df.columns and should_show_column(df, "cpu_read_kernel"):
        label_cols.append("cpu_read_kernel")

    if "random_kernel" in df.columns and should_show_column(df, "random_kernel"):
        label_cols.append("random_kernel")

    if "copy_buffer_mode" in df.columns and (df["copy_buffer_mode"] != "not_applicable").any():
        label_cols.append("copy_buffer_mode")

    return label_cols


def plot_bandwidth_group(
    group_df: pd.DataFrame,
    output_file: Path,
    title: str,
    label_cols: list[str],
) -> None:
    fig, ax = plt.subplots(figsize=(12, 6))

    group_keys = label_cols if label_cols else ["allocator"]

    for _, combo_df in group_df.groupby(group_keys, dropna=False):
        combo_df = combo_df.sort_values("size_order")

        first_row = combo_df.iloc[0]
        label = label_for_row(first_row, label_cols)

        ax.plot(
            combo_df["size_label"],
            combo_df["bandwidth_median_gb_s"],
            marker="o",
            label=label,
        )

    ax.set_title(title)
    ax.set_xlabel("Buffer size")
    ax.set_ylabel("Median bandwidth [GB/s]")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()

    output_file.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_file, dpi=200)
    plt.close(fig)

    print(f"Saved: {output_file}")


def plot_single_device_bandwidth(summary: pd.DataFrame, output_dir: Path) -> None:
    if "experiment_mode" in summary.columns:
        summary = summary[summary["experiment_mode"] == "single_device"].copy()

    if summary.empty:
        print("No single_device rows found; skipping split single-device bandwidth plots.")
        return

    for (device, pattern), group_df in summary.groupby(["access_device", "access_pattern"]):
        label_cols = bandwidth_label_cols(
            group_df,
            ["touch_mode", "managed_policy"],
        )

        output_file = output_dir / (
            f"bandwidth_{sanitize_filename(str(device).lower())}_"
            f"{sanitize_filename(pattern)}.png"
        )

        plot_bandwidth_group(
            group_df=group_df,
            output_file=output_file,
            title=title_for_plot(pattern, str(device)),
            label_cols=label_cols,
        )


def plot_default_bandwidth(summary: pd.DataFrame, output_dir: Path) -> None:
    for pattern, pattern_df in summary.groupby("access_pattern"):
        label_cols = bandwidth_label_cols(
            pattern_df,
            ["access_device", "touch_mode", "managed_policy"],
        )

        output_file = output_dir / f"bandwidth_{sanitize_filename(pattern)}.png"

        plot_bandwidth_group(
            group_df=pattern_df,
            output_file=output_file,
            title=title_for_plot(pattern),
            label_cols=label_cols,
        )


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

    if "random_kernel" not in df.columns:
        df["random_kernel"] = "not_applicable"
    if "pointer_chase_chains" not in df.columns:
        df["pointer_chase_chains"] = 0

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
        "random_kernel",
        "touch_mode",
        "managed_policy",
        "copy_buffer_mode",
        "size_label",
        "size_order",
    ]

    # The automatic chain count changes with buffer size, so it must not
    # split one allocator/kernel curve into one-point series.

    if "experiment_mode" in df.columns:
        group_cols.insert(0, "experiment_mode")

    if "random_seed" in df.columns:
        group_cols.append("random_seed")

    if "cpu_threads" in df.columns:
        group_cols.append("cpu_threads")

    if "cpu_read_kernel" in df.columns:
        group_cols.append("cpu_read_kernel")

    summary = (
        df.groupby(group_cols)
        .agg(
            bandwidth_median_gb_s=("bandwidth_gb_s", "median"),
            bandwidth_mean_gb_s=("bandwidth_gb_s", "mean"),
            reps=("bandwidth_gb_s", "count"),
        )
        .reset_index()
        .sort_values(["access_pattern", "access_device", "size_order"])
    )

    if is_single_device_summary(summary, args.mode):
        plot_single_device_bandwidth(summary, output_dir)
    else:
        plot_default_bandwidth(summary, output_dir)


if __name__ == "__main__":
    main()
