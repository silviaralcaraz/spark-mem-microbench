#!/usr/bin/env python3

import argparse
from pathlib import Path

import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Merge per-mode benchmark summaries into one campaign summary CSV."
    )
    parser.add_argument(
        "--campaign-dir",
        required=True,
        help="Campaign root containing mode subdirectories.",
    )
    parser.add_argument(
        "--output",
        help="Output CSV path. Defaults to <campaign-dir>/summary_memory_bench.csv.",
    )
    args = parser.parse_args()

    campaign_dir = Path(args.campaign_dir)
    output_path = Path(args.output) if args.output else campaign_dir / "summary_memory_bench.csv"

    if not campaign_dir.is_dir():
        raise RuntimeError(f"Campaign directory does not exist: {campaign_dir}")

    summary_paths = sorted(campaign_dir.glob("*/summary_memory_bench.csv"))
    if not summary_paths:
        raise RuntimeError(f"No per-mode summary CSV files found in: {campaign_dir}")

    frames = []
    for summary_path in summary_paths:
        frame = pd.read_csv(summary_path)
        frame.insert(0, "campaign_mode_dir", summary_path.parent.name)
        frames.append(frame)

    merged = pd.concat(frames, ignore_index=True, sort=False)

    sort_cols = [
        col
        for col in [
            "campaign_mode_dir",
            "experiment_mode",
            "allocator",
            "access_device",
            "random_kernel",
            "access_pattern",
            "touch_mode",
            "managed_policy",
            "pointer_chase_chains",
            "size_label",
            "random_seed",
        ]
        if col in merged.columns
    ]
    if sort_cols:
        merged = merged.sort_values(sort_cols)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(output_path, index=False)

    print("Merged summary files:")
    for summary_path in summary_paths:
        print(f"  {summary_path}")
    print(f"\nRows: {len(merged)}")
    print(f"Saved: {output_path}")


if __name__ == "__main__":
    main()
