#!/usr/bin/env python3

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


KEY_CANDIDATES = [
    "experiment_mode",
    "campaign_mode_dir",
    "cpu_threads",
    "access_repeats",
    "cpu_read_kernel",
    "allocator",
    "access_device",
    "random_kernel",
    "access_pattern",
    "touch_mode",
    "managed_policy",
    "copy_buffer_mode",
    "pointer_chase_chains",
    "size_label",
    "random_seed",
]

METRIC_COLUMNS = [
    "bandwidth_median_gb_s",
    "access_median_us",
    "alloc_median_us",
    "prefetch_median_us",
    "free_median_us",
    "total_median_us",
]


def summary_path(input_path: Path) -> Path:
    if input_path.is_file():
        return input_path

    path = input_path / "summary_memory_bench.csv"
    if path.is_file():
        return path

    raise FileNotFoundError(f"summary_memory_bench.csv not found in {input_path}")


def load_summary(input_path: Path) -> pd.DataFrame:
    path = summary_path(input_path)
    frame = pd.read_csv(path)
    fallback_mode = pd.Series("not_applicable", index=frame.index)
    if "experiment_mode" in frame.columns:
        fallback_mode.loc[frame["experiment_mode"].eq("explicit_copy")] = "legacy"
    if "copy_buffer_mode" not in frame.columns:
        frame["copy_buffer_mode"] = fallback_mode
    else:
        frame["copy_buffer_mode"] = frame["copy_buffer_mode"].fillna(fallback_mode)
    return frame


def key_columns(before: pd.DataFrame, after: pd.DataFrame) -> list[str]:
    columns = [
        column
        for column in KEY_CANDIDATES
        if column in before.columns and column in after.columns
    ]

    required = [
        "experiment_mode",
        "allocator",
        "access_device",
        "access_pattern",
        "touch_mode",
        "managed_policy",
        "size_label",
    ]
    missing = [column for column in required if column not in columns]
    if missing:
        raise RuntimeError(f"Missing required key columns: {', '.join(missing)}")

    return columns


def normalize_key_columns(df: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    normalized = df.copy()
    for column in keys:
        normalized[column] = normalized[column].astype(str)
    return normalized


def duplicate_rows(df: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    mask = df.duplicated(subset=keys, keep=False)
    return df.loc[mask].sort_values(keys)


def case_diff(
    left: pd.DataFrame,
    right: pd.DataFrame,
    keys: list[str],
    side_name: str,
) -> pd.DataFrame:
    merged = left[keys].drop_duplicates().merge(
        right[keys].drop_duplicates(),
        on=keys,
        how="left",
        indicator=True,
    )
    diff = merged[merged["_merge"] == "left_only"].drop(columns=["_merge"])
    if diff.empty:
        return diff
    diff.insert(0, "side", side_name)
    return diff.sort_values(keys)


def matched_metric_deltas(
    before: pd.DataFrame,
    after: pd.DataFrame,
    keys: list[str],
) -> pd.DataFrame:
    metrics = [
        column
        for column in METRIC_COLUMNS
        if column in before.columns and column in after.columns
    ]
    if not metrics:
        return pd.DataFrame()

    merged = before[keys + metrics].merge(
        after[keys + metrics],
        on=keys,
        how="inner",
        suffixes=("_before", "_after"),
    )

    for metric in metrics:
        before_col = f"{metric}_before"
        after_col = f"{metric}_after"
        abs_col = f"{metric}_abs_delta"
        rel_col = f"{metric}_rel_delta_percent"

        merged[abs_col] = merged[after_col] - merged[before_col]
        denominator = merged[before_col].replace(0, np.nan).abs()
        merged[rel_col] = (merged[abs_col].abs() / denominator) * 100.0

    return merged


def metric_summary(deltas: pd.DataFrame) -> list[str]:
    lines: list[str] = []
    for metric in METRIC_COLUMNS:
        rel_col = f"{metric}_rel_delta_percent"
        if rel_col not in deltas.columns:
            continue

        values = deltas[rel_col].replace([np.inf, -np.inf], np.nan).dropna()
        if values.empty:
            continue

        lines.append(
            f"{metric}: median={values.median():.3f}% "
            f"p95={values.quantile(0.95):.3f}% max={values.max():.3f}%"
        )
    return lines


def write_if_requested(df: pd.DataFrame, output_dir: Path | None, filename: str) -> None:
    if output_dir is None:
        return
    output_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_dir / filename, index=False)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Compare benchmark summary case identities before/after a refactor."
    )
    parser.add_argument("--before", required=True, help="Before campaign/run directory or summary CSV.")
    parser.add_argument("--after", required=True, help="After campaign/run directory or summary CSV.")
    parser.add_argument("--output", default=None, help="Optional output directory for diff CSVs.")
    parser.add_argument(
        "--fail-on-metric-delta",
        type=float,
        default=None,
        metavar="PERCENT",
        help="Fail if any relative metric delta exceeds this percentage.",
    )
    args = parser.parse_args()

    before_input = Path(args.before)
    after_input = Path(args.after)
    output_dir = Path(args.output) if args.output else None

    before = load_summary(before_input)
    after = load_summary(after_input)
    keys = key_columns(before, after)

    before = normalize_key_columns(before, keys)
    after = normalize_key_columns(after, keys)

    before_dupes = duplicate_rows(before, keys)
    after_dupes = duplicate_rows(after, keys)
    only_before = case_diff(before, after, keys, "before")
    only_after = case_diff(after, before, keys, "after")
    deltas = matched_metric_deltas(before, after, keys)

    write_if_requested(before_dupes, output_dir, "duplicate_keys_before.csv")
    write_if_requested(after_dupes, output_dir, "duplicate_keys_after.csv")
    write_if_requested(only_before, output_dir, "case_diff_only_before.csv")
    write_if_requested(only_after, output_dir, "case_diff_only_after.csv")
    write_if_requested(deltas, output_dir, "matched_metric_deltas.csv")

    summary: list[str] = [
        "============================================================",
        " Campaign Case Comparison",
        "============================================================",
        f"Before: {summary_path(before_input)}",
        f"After:  {summary_path(after_input)}",
    ]
    if output_dir is not None:
        summary.append(f"Output: {output_dir}")
    summary.extend(["", "Key columns:"])
    summary.extend(f"  {column}" for column in keys)
    summary.extend([
        "",
        f"Before rows:         {len(before)}",
        f"After rows:          {len(after)}",
        f"Before unique cases: {len(before[keys].drop_duplicates())}",
        f"After unique cases:  {len(after[keys].drop_duplicates())}",
        f"Duplicate before:    {len(before_dupes)}",
        f"Duplicate after:     {len(after_dupes)}",
        f"Only before:         {len(only_before)}",
        f"Only after:          {len(only_after)}",
        f"Matched cases:       {len(deltas) if not deltas.empty else 0}",
        "",
    ])

    summary_lines = metric_summary(deltas)
    if summary_lines:
        summary.append("Metric relative deltas:")
        summary.extend(f"  {line}" for line in summary_lines)
        summary.append("")

    case_mismatch = (
        not before_dupes.empty
        or not after_dupes.empty
        or not only_before.empty
        or not only_after.empty
    )

    metric_mismatch = False
    if args.fail_on_metric_delta is not None and not deltas.empty:
        for metric in METRIC_COLUMNS:
            rel_col = f"{metric}_rel_delta_percent"
            if rel_col not in deltas.columns:
                continue
            max_delta = deltas[rel_col].replace([np.inf, -np.inf], np.nan).max()
            if pd.notna(max_delta) and max_delta > args.fail_on_metric_delta:
                metric_mismatch = True

    exit_code = 0
    if case_mismatch:
        summary.append("Case identity: FAIL")
        exit_code = 1
    elif metric_mismatch:
        summary.append("Case identity: PASS")
        summary.append("Metric threshold: FAIL")
        exit_code = 1
    else:
        summary.append("Case identity: PASS")
        if args.fail_on_metric_delta is not None:
            summary.append("Metric threshold: PASS")

    summary_text = "\n".join(summary) + "\n"
    print(summary_text, end="")

    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "comparison_summary.txt").write_text(summary_text)

    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
