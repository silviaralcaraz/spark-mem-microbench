#!/usr/bin/env python3
"""Analyze cross-device memory access patterns."""

import argparse
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

def filter_by_mode(df: pd.DataFrame, mode: str) -> pd.DataFrame:
    if mode == "all":
        return df

    if "experiment_mode" not in df.columns:
        raise RuntimeError("Input CSV is missing required column for --mode: experiment_mode")

    return df[df["experiment_mode"] == mode].copy()


def main():
    parser = argparse.ArgumentParser(
        description="Analyze CPU write GPU read and GPU write CPU read patterns."
    )
    
    parser.add_argument("--input", required=True, help="Input benchmark CSV")
    parser.add_argument("--output-dir", default="results/plots/cross_device",
                        help="Output directory for plots")
    parser.add_argument("--sizes", nargs="+", default=["256MiB", "1GiB", "2GiB", "4GiB", "8GiB"],
                        help="Sizes to include")
    parser.add_argument("--mode", choices=["all", "single_device", "producer_consumer", "explicit_copy"],
                        default="all", help="Experiment mode to plot")
    
    args = parser.parse_args()
    
    df = pd.read_csv(args.input)
    df = df[(df["warmup"] == False) & (df["status"] == "ok")].copy()
    df = filter_by_mode(df, args.mode)
    
    # Filter for cross-device patterns
    cross_device = df[
        df["access_pattern"].isin([
            "cross_device_cpu_write_gpu_read",
            "cross_device_gpu_write_cpu_read"
        ]) & 
        df["size_label"].isin(args.sizes)
    ]
    
    if cross_device.empty:
        print("No cross-device pattern rows found.")
        return
    
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Group by pattern and allocator
    summary = cross_device.groupby([
        "access_pattern",
        "allocator",
        "managed_policy",
        "size_label"
    ]).agg({
        "bandwidth_gb_s": "median",
        "access_time_us": ["median", "std"],
        "alloc_time_us": "median"
    }).reset_index()
    
    print("\n=== Cross-device pattern summary ===\n")
    print(summary.round(3).to_string(index=False))
    
    # Plot cross-device bandwidth
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    for pattern in ["cross_device_cpu_write_gpu_read", "cross_device_gpu_write_cpu_read"]:
        data = summary[summary["access_pattern"] == pattern]
        
        for allocator, group in data.groupby("allocator"):
            group = group.sort_values("size_label")
            label = f"{allocator}"
            ax1.plot(group["size_label"], group["bandwidth_gb_s"], marker="o", label=label)
    
    ax1.set_title("Cross-device bandwidth comparison")
    ax1.set_xlabel("Size")
    ax1.set_ylabel("Median bandwidth [GB/s]")
    ax1.grid(True, alpha=0.3)
    ax1.legend()
    
    # Plot access time comparison
    for pattern in ["cross_device_cpu_write_gpu_read", "cross_device_gpu_write_cpu_read"]:
        data = summary[summary["access_pattern"] == pattern]
        
        for allocator, group in data.groupby("allocator"):
            group = group.sort_values("size_label")
            ax2.plot(group["size_label"], group["access_time_us"] / 1000.0, 
                     marker="o", label=f"{pattern} | {allocator}")
    
    ax2.set_title("Cross-device access time")
    ax2.set_xlabel("Size")
    ax2.set_ylabel("Median access time [ms]")
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=8)
    
    fig.tight_layout()
    output_file = output_dir / "cross_device_bandwidth_and_time.png"
    fig.savefig(output_file, dpi=200)
    print(f"\nSaved: {output_file}")

if __name__ == "__main__":
    main()