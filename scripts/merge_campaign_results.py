#!/usr/bin/env python3
"""Merge raw benchmark campaign CSVs while preserving source provenance."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable

import pandas as pd


CSV_NAME = "spark_cuda_memory_bench.csv"
KNOWN_MODES = ("single_device", "producer_consumer", "explicit_copy")
IDENTITY_COLUMNS = (
    "experiment_mode",
    "allocator",
    "access_device",
    "random_kernel",
    "access_pattern",
    "touch_mode",
    "managed_policy",
    "copy_buffer_mode",
    "pointer_chase_chains",
    "cpu_threads",
    "access_repeats",
    "cpu_read_kernel",
    "size_bytes",
    "size_label",
    "repetition",
    "warmup",
    "random_seed",
)


def resolve_csv(campaign_dir: Path, requested_mode: str | None) -> tuple[Path, str]:
    direct_csv = campaign_dir / CSV_NAME
    if direct_csv.is_file():
        frame = pd.read_csv(direct_csv, nrows=1)
        modes = frame.get("experiment_mode", pd.Series(dtype=str)).dropna().unique()
        detected_mode = str(modes[0]) if len(modes) == 1 else requested_mode
        if not detected_mode:
            raise RuntimeError(
                f"Cannot determine experiment mode from {direct_csv}; pass --mode."
            )
        return direct_csv, detected_mode

    if requested_mode:
        mode_csv = campaign_dir / requested_mode / CSV_NAME
        if mode_csv.is_file():
            return mode_csv, requested_mode
        raise RuntimeError(
            f"Campaign does not contain {requested_mode}/{CSV_NAME}: {campaign_dir}"
        )

    candidates = [
        (campaign_dir / mode / CSV_NAME, mode)
        for mode in KNOWN_MODES
        if (campaign_dir / mode / CSV_NAME).is_file()
    ]
    if len(candidates) == 1:
        return candidates[0]
    if not candidates:
        raise RuntimeError(f"No benchmark CSV found under campaign: {campaign_dir}")
    raise RuntimeError(
        f"Campaign contains multiple experiment modes: {campaign_dir}; pass --mode."
    )


def ordered_union(column_sets: Iterable[Iterable[str]]) -> list[str]:
    result: list[str] = []
    seen: set[str] = set()
    for columns in column_sets:
        for column in columns:
            if column not in seen:
                result.append(column)
                seen.add(column)
    return result


def duplicate_identity_mask(frame: pd.DataFrame, identity_columns: list[str]) -> pd.Series:
    return frame.duplicated(subset=identity_columns, keep=False)


def write_metadata(
    output_mode_dir: Path,
    mode: str,
    inputs: list[Path],
    overlap: str,
    rows_before: int,
    rows_after: int,
) -> None:
    metadata_path = output_mode_dir / "metadata.txt"
    lines = [
        "generated_by=scripts/merge_campaign_results.py",
        f"mode={mode}",
        f"overlap_policy={overlap}",
        f"input_rows={rows_before}",
        f"output_rows={rows_after}",
        f"excluded_overlap_rows={rows_before - rows_after}",
    ]
    lines.extend(f"source_campaign={path.resolve()}" for path in inputs)
    metadata_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Merge raw benchmark campaign results into a new campaign directory. "
            "Original campaign files are only read."
        )
    )
    parser.add_argument(
        "--inputs",
        nargs="+",
        required=True,
        metavar="CAMPAIGN_DIR",
        help="Campaign/run directories in precedence order.",
    )
    parser.add_argument(
        "--output",
        required=True,
        help="New output campaign directory.",
    )
    parser.add_argument(
        "--mode",
        choices=KNOWN_MODES,
        help="Mode to merge. Auto-detected when every input contains one mode.",
    )
    parser.add_argument(
        "--overlap",
        choices=("error", "first", "last", "keep"),
        default="error",
        help=(
            "How to handle duplicate case/repetition identities across inputs: "
            "error (default), keep the first input, keep the last input, or keep all."
        ),
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite an existing merged CSV and metadata file, without deleting other files.",
    )
    args = parser.parse_args()

    input_dirs = [Path(value).resolve() for value in args.inputs]
    output_dir = Path(args.output).resolve()

    resolved: list[tuple[Path, str, Path]] = []
    for campaign_dir in input_dirs:
        if not campaign_dir.is_dir():
            raise RuntimeError(f"Input campaign directory does not exist: {campaign_dir}")
        csv_path, mode = resolve_csv(campaign_dir, args.mode)
        resolved.append((csv_path, mode, campaign_dir))

    modes = {mode for _, mode, _ in resolved}
    if len(modes) != 1:
        raise RuntimeError(f"Inputs resolve to different modes: {sorted(modes)}")
    mode = modes.pop()

    output_mode_dir = output_dir / mode
    output_csv = output_mode_dir / CSV_NAME
    metadata_path = output_mode_dir / "metadata.txt"
    for generated_path in (output_csv, metadata_path):
        if generated_path.exists() and not args.force:
            raise RuntimeError(
                f"Output already exists: {generated_path}. Pass --force to overwrite it."
            )

    frames: list[pd.DataFrame] = []
    input_columns: list[list[str]] = []
    source_counts: list[tuple[str, int]] = []
    for input_order, (csv_path, resolved_mode, campaign_dir) in enumerate(resolved):
        # Chunk layout is deliberately outside the legacy raw CSV schema.
        # Keep the original run directory and sidecar together rather than lose
        # treatment identity or mix layouts through --overlap first/last.
        metadata = csv_path.parent / "metadata.txt"
        if metadata.is_file():
            settings = dict(
                line.split("=", 1) for line in metadata.read_text().splitlines()
                if "=" in line and not line.startswith("===")
            )
            if settings.get("pointer_chase_layout", "global").strip() != "global":
                raise RuntimeError(f"Keep chunked runs and their sidecars separate: {campaign_dir}")
        sidecar = Path(str(csv_path) + ".pointer_chase.jsonl")
        if sidecar.is_file():
            with sidecar.open() as stream:
                if any(json.loads(line).get("layout", "global") != "global"
                       for line in stream if line.strip()):
                    raise RuntimeError(f"Keep chunked runs and their sidecars separate: {campaign_dir}")
        frame = pd.read_csv(csv_path)
        fallback_mode = "legacy" if resolved_mode == "explicit_copy" else "not_applicable"
        if "copy_buffer_mode" not in frame.columns:
            frame["copy_buffer_mode"] = fallback_mode
        else:
            frame["copy_buffer_mode"] = frame["copy_buffer_mode"].fillna(fallback_mode)
        if frame.empty:
            raise RuntimeError(f"Input CSV is empty: {csv_path}")
        if "allocator" in frame.columns and frame["allocator"].isin(["mmap_small", "mmap_thp"]).any():
            raise RuntimeError(f"Keep page-mapping runs and their verification sidecars separate: {campaign_dir}")
        if "experiment_mode" in frame.columns:
            actual_modes = set(frame["experiment_mode"].dropna().astype(str).unique())
            if actual_modes != {resolved_mode}:
                raise RuntimeError(
                    f"Unexpected experiment modes in {csv_path}: {sorted(actual_modes)}"
                )

        source_name = campaign_dir.name
        if "source_campaign" not in frame.columns:
            frame["source_campaign"] = source_name
        else:
            frame["source_campaign"] = frame["source_campaign"].fillna(source_name)
        frame["_merge_input_order"] = input_order
        frame["_merge_row_order"] = range(len(frame))
        frames.append(frame)
        input_columns.append(list(frame.columns))
        source_counts.append((source_name, len(frame)))

    merged = pd.concat(frames, ignore_index=True, sort=False)
    rows_before = len(merged)
    identity_columns = [column for column in IDENTITY_COLUMNS if column in merged.columns]
    required_identity = {"size_bytes", "repetition", "warmup"}
    if not required_identity.issubset(identity_columns):
        missing = sorted(required_identity - set(identity_columns))
        raise RuntimeError("Cannot identify overlapping rows; missing columns: " + ", ".join(missing))

    duplicate_mask = duplicate_identity_mask(merged, identity_columns)
    duplicate_rows = int(duplicate_mask.sum())
    if duplicate_rows and args.overlap == "error":
        duplicate_sources = (
            merged.loc[duplicate_mask, identity_columns + ["source_campaign"]]
            .sort_values(identity_columns)
            .head(20)
        )
        raise RuntimeError(
            f"Found {duplicate_rows} overlapping rows. Select --overlap first, last, or keep.\n"
            + duplicate_sources.to_string(index=False)
        )
    if args.overlap in {"first", "last"}:
        merged = merged.drop_duplicates(
            subset=identity_columns,
            keep=args.overlap,
        )

    sort_columns = [
        column
        for column in (
            "experiment_mode",
            "size_bytes",
            "allocator",
            "access_device",
            "random_kernel",
            "access_pattern",
            "touch_mode",
            "managed_policy",
            "copy_buffer_mode",
            "pointer_chase_chains",
            "cpu_threads",
            "access_repeats",
            "random_seed",
            "warmup",
            "repetition",
            "_merge_input_order",
            "_merge_row_order",
        )
        if column in merged.columns
    ]
    merged = merged.sort_values(sort_columns, kind="stable")
    merged = merged.drop(columns=["_merge_input_order", "_merge_row_order"])

    output_columns = ordered_union(input_columns)
    output_columns = [
        column
        for column in output_columns
        if column not in {"_merge_input_order", "_merge_row_order", "source_campaign"}
    ] + ["source_campaign"]
    merged = merged.reindex(columns=output_columns)

    output_mode_dir.mkdir(parents=True, exist_ok=True)
    merged.to_csv(output_csv, index=False)
    write_metadata(
        output_mode_dir,
        mode,
        input_dirs,
        args.overlap,
        rows_before,
        len(merged),
    )

    print("Merged campaign results:")
    for source_name, count in source_counts:
        print(f"  {source_name}: {count} rows")
    print(f"Mode:                  {mode}")
    print(f"Input rows:            {rows_before}")
    print(f"Overlapping rows:      {duplicate_rows}")
    print(f"Excluded overlap rows: {rows_before - len(merged)}")
    print(f"Output rows:           {len(merged)}")
    print(f"Saved: {output_csv}")
    print(f"Metadata: {metadata_path}")


if __name__ == "__main__":
    main()
