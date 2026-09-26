#!/usr/bin/env python3
"""Analyze cross-device memory access patterns."""

import argparse
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

CROSS_DEVICE_PATTERNS = [
    "cross_device_cpu_write_gpu_read",
    "cross_device_gpu_write_cpu_read",
    "cross_device_cpu_write_gpu_random_read",
    "cross_device_gpu_write_cpu_random_read",
]


def filter_producer_consumer_rows(df: pd.DataFrame, mode: str) -> pd.DataFrame:
    if "experiment_mode" in df.columns:
        if mode not in {"all", "producer_consumer"}:
            return df.iloc[0:0].copy()
        return df[df["experiment_mode"] == "producer_consumer"].copy()

    if mode not in {"all", "producer_consumer"}:
        return df.iloc[0:0].copy()

    return df[df["access_pattern"].isin(CROSS_DEVICE_PATTERNS)].copy()


def main():
    parser = argparse.ArgumentParser(
        description="Analyze CPU write GPU read and GPU write CPU read patterns."
    )
    
    parser.add_argument("--input", required=True, help="Input benchmark CSV")
    parser.add_argument("--output-dir", default="results/plots/cross_device",
                        help="Output directory for plots")
    parser.add_argument("--sizes", nargs="+", default=None,
                        help="Optional size labels to include")
    parser.add_argument("--mode", choices=["all", "producer_consumer"],
                        default="all", help="Experiment mode to plot")
    
    args = parser.parse_args()
    
    df = pd.read_csv(args.input)
    if "random_kernel" not in df.columns:
        df["random_kernel"] = "not_applicable"
    if "pointer_chase_chains" not in df.columns:
        df["pointer_chase_chains"] = 0
    df = df[(df["warmup"] == False) & (df["status"] == "ok")].copy()
    df = filter_producer_consumer_rows(df, args.mode)

    # Direction and consumer access order are represented by the access_pattern label.
    cross_device = df[df["access_pattern"].isin(CROSS_DEVICE_PATTERNS)].copy()

    if args.sizes is not None:
        cross_device = cross_device[cross_device["size_label"].isin(args.sizes)]
    
    if cross_device.empty:
        print("No cross-device pattern rows found.")
        return
    
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    group_cols = []
    if "experiment_mode" in cross_device.columns:
        group_cols.append("experiment_mode")

    group_cols.extend([
        "access_pattern",
        "allocator",
        "managed_policy",
        "size_label",
    ])

    phase_columns = {
        "producer_time_us",
        "consumer_time_us",
        "end_to_end_time_us",
        "producer_bandwidth_gb_s",
        "consumer_bandwidth_gb_s",
        "end_to_end_throughput_gb_s",
    }

    group_cols = [
        "access_pattern",
        "allocator",
        "random_kernel",
        "pointer_chase_chains",
        "managed_policy",
        "size_label",
    ]
    if "experiment_mode" in cross_device.columns:
        group_cols.insert(0, "experiment_mode")
    if "cpu_threads" in cross_device.columns:
        group_cols.append("cpu_threads")

    if not phase_columns.issubset(cross_device.columns):
        summary = cross_device.groupby(group_cols).agg({
            "bandwidth_gb_s": "median",
            "access_time_us": ["median", "std"],
            "alloc_time_us": "median",
        }).reset_index()

        print("\n=== Legacy cross-device summary ===\n")
        print(summary.round(3).to_string(index=False))

        output_dir = Path(args.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

        for pattern in CROSS_DEVICE_PATTERNS:
            data = summary[summary["access_pattern"] == pattern]
            for allocator, group in data.groupby("allocator"):
                group = group.sort_values("size_label")
                label = f"{pattern} | {allocator}"
                ax1.plot(group["size_label"], group["bandwidth_gb_s"], marker="o", label=label)
                ax2.plot(group["size_label"], group[("access_time_us", "median")] / 1000.0, marker="o", label=label)

        ax1.set_title("Cross-device consumer bandwidth")
        ax1.set_xlabel("Size")
        ax1.set_ylabel("Median bandwidth [GB/s]")
        ax1.grid(True, alpha=0.3)
        ax1.legend(fontsize=8)
        ax2.set_title("Cross-device consumer latency")
        ax2.set_xlabel("Size")
        ax2.set_ylabel("Median access time [ms]")
        ax2.grid(True, alpha=0.3)
        ax2.legend(fontsize=8)
        fig.tight_layout()
        output_file = output_dir / "cross_device_bandwidth_and_time.png"
        fig.savefig(output_file, dpi=200)
        plt.close(fig)
        print(f"\nSaved: {output_file}")
        return

    summary = (
        cross_device.groupby(group_cols, dropna=False)
        .agg(
            producer_time_us=("producer_time_us", "median"),
            consumer_time_us=("consumer_time_us", "median"),
            end_to_end_time_us=("end_to_end_time_us", "median"),
            producer_bandwidth_gb_s=("producer_bandwidth_gb_s", "median"),
            consumer_bandwidth_gb_s=("consumer_bandwidth_gb_s", "median"),
            end_to_end_throughput_gb_s=("end_to_end_throughput_gb_s", "median"),
            size_order=("size_bytes", "median"),
        )
        .reset_index()
    )
    summary = summary.sort_values("size_order")

    print("\n=== Producer-consumer phase summary ===\n")
    print(summary.drop(columns=["size_order"]).round(3).to_string(index=False))

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    show_threads = "cpu_threads" in summary.columns and summary["cpu_threads"].nunique() > 1

    pattern_names = {
        "cross_device_cpu_write_gpu_read": "CPU->GPU sequential",
        "cross_device_cpu_write_gpu_random_read": "CPU->GPU random",
        "cross_device_gpu_write_cpu_read": "GPU->CPU sequential",
        "cross_device_gpu_write_cpu_random_read": "GPU->CPU random",
    }

    def plot_metrics(metrics, ylabel, title, output_name, scale=1.0):
        fig, axes = plt.subplots(1, len(metrics), figsize=(6 * len(metrics), 5), squeeze=False)
        axes = axes[0]

        plot_group_cols = ["access_pattern", "allocator", "random_kernel", "pointer_chase_chains"]
        if show_threads:
            plot_group_cols.append("cpu_threads")

        for axis, (column, metric_title) in zip(axes, metrics):
            for _, group in summary.groupby(plot_group_cols, dropna=False):
                first_row = group.iloc[0]
                pattern = first_row["access_pattern"]
                label_parts = [pattern_names.get(pattern, pattern), str(first_row["allocator"])]
                if first_row["random_kernel"] != "not_applicable":
                    label_parts.append(f"random={first_row['random_kernel']}")
                if int(first_row["pointer_chase_chains"]) > 0:
                    label_parts.append(f"chains={int(first_row['pointer_chase_chains'])}")
                if show_threads:
                    label_parts.append(f"threads={int(first_row['cpu_threads'])}")
                label = " | ".join(label_parts)
                group = group.sort_values("size_order")
                axis.plot(group["size_label"], group[column] * scale, marker="o", label=label)

            axis.set_title(metric_title)
            axis.set_xlabel("Size")
            axis.set_ylabel(ylabel)
            axis.grid(True, axis="y", alpha=0.3)
            axis.legend(fontsize=7)

        fig.suptitle(title)
        fig.tight_layout()
        output_file = output_dir / output_name
        fig.savefig(output_file, dpi=200)
        plt.close(fig)
        print(f"Saved: {output_file}")

    plot_metrics(
        [
            ("producer_bandwidth_gb_s", "Producer bandwidth"),
            ("consumer_bandwidth_gb_s", "Consumer bandwidth"),
            ("end_to_end_throughput_gb_s", "End-to-end throughput"),
        ],
        "Median throughput [GB/s]",
        "Producer-consumer bandwidth",
        "cross_device_bandwidth.png",
    )
    plot_metrics(
        [
            ("producer_time_us", "Producer latency"),
            ("consumer_time_us", "Consumer latency"),
            ("end_to_end_time_us", "End-to-end latency"),
        ],
        "Median time [ms]",
        "Producer-consumer latency",
        "cross_device_latency.png",
        scale=1.0 / 1000.0,
    )

if __name__ == "__main__":
    main()
