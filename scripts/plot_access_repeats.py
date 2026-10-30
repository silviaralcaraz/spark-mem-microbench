#!/usr/bin/env python3

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


READ_PATTERNS = {"sequential_read", "random_read"}
QUIET_VALUES = {"warm", "no_prefetch", "not_applicable"}
ALLOCATOR_ORDER = [
    "malloc",
    "cudaMallocManaged",
    "cudaHostAlloc",
    "mallocPlusCudaHostRegistered",
    "cudaMalloc",
]
ALLOCATOR_LABELS = {
    "malloc": "malloc",
    "cudaMalloc": "cudaMalloc",
    "cudaMallocManaged": "cudaMallocManaged",
    "cudaHostAlloc": "cudaHostAlloc",
    "mallocPlusCudaHostRegistered": "malloc+register",
}

_SIZE_UNITS = {
    "kib": 1024,
    "kb": 1024,
    "k": 1024,
    "mib": 1024**2,
    "mb": 1024**2,
    "m": 1024**2,
    "gib": 1024**3,
    "gb": 1024**3,
    "g": 1024**3,
}


REQUIRED_COLUMNS = {
    "experiment_mode",
    "access_device",
    "access_pattern",
    "allocator",
    "touch_mode",
    "managed_policy",
    "cpu_threads",
    "access_repeats",
    "size_label",
    "bandwidth_median_gb_s",
}


def parse_size_label(label: str) -> int:
    text = str(label).strip()
    number = ""
    suffix = ""
    for char in text:
        if char.isdigit():
            number += char
        else:
            suffix += char
    if not number:
        return 0
    return int(number) * _SIZE_UNITS.get(suffix.lower(), 1)


def sanitize_filename(value: str) -> str:
    return (
        str(value)
        .replace(" ", "_")
        .replace("/", "-")
        .replace(":", "-")
        .replace("+", "plus")
    )


def pretty_pattern(value: str) -> str:
    return str(value).replace("_", " ").title()


def compact_title(parts: list[tuple[str, str]]) -> str:
    visible = []
    for key, value in parts:
        if value in QUIET_VALUES:
            continue
        visible.append(f"{key}={value}")
    return " | ".join(visible)


def ordered_allocators(values) -> list[str]:
    values = list(dict.fromkeys(str(value) for value in values))
    preferred = [value for value in ALLOCATOR_ORDER if value in values]
    extra = sorted(value for value in values if value not in set(ALLOCATOR_ORDER))
    return preferred + extra


def ordered_sizes(df: pd.DataFrame) -> list[str]:
    return [
        row.size_label
        for row in df[["size_label", "size_order"]]
        .drop_duplicates()
        .sort_values("size_order")
        .itertuples()
    ]


def table_range(tables: list[pd.DataFrame]) -> tuple[float, float]:
    arrays = [table.to_numpy(dtype=float).ravel() for table in tables if table is not None]
    if not arrays:
        return 0.0, 1.0
    values = np.concatenate(arrays)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return 0.0, 1.0
    vmin = float(values.min())
    vmax = float(values.max())
    if vmin == vmax:
        vmax = vmin + 1.0
    return vmin, vmax


def draw_table_heatmap(
    ax,
    table: pd.DataFrame,
    cmap: str,
    vmin: float,
    vmax: float,
    annotate: bool = True,
) -> object:
    data = table.to_numpy(dtype=float)
    image = ax.imshow(np.ma.masked_invalid(data), aspect="auto", cmap=cmap, vmin=vmin, vmax=vmax)

    ax.set_xticks(np.arange(len(table.columns)))
    ax.set_xticklabels(table.columns, rotation=35, ha="right", fontsize=8)
    ax.set_yticks(np.arange(len(table.index)))
    ax.set_yticklabels([str(value) for value in table.index], fontsize=8)
    ax.tick_params(length=0)

    for spine in ax.spines.values():
        spine.set_visible(False)

    ax.set_xticks(np.arange(data.shape[1] + 1) - 0.5, minor=True)
    ax.set_yticks(np.arange(data.shape[0] + 1) - 0.5, minor=True)
    ax.grid(which="minor", color="white", linewidth=0.8)
    ax.tick_params(which="minor", bottom=False, left=False)

    if annotate:
        for y in range(data.shape[0]):
            for x in range(data.shape[1]):
                value = data[y, x]
                if not np.isfinite(value):
                    continue
                ax.text(
                    x,
                    y,
                    f"{value:.2f}",
                    ha="center",
                    va="center",
                    fontsize=7,
                    color=annotation_color(cmap, vmin, vmax, value),
                )

    return image


def annotation_color(cmap_name: str, vmin: float, vmax: float, value: float) -> str:
    if not np.isfinite(value):
        return "black"
    normalized = 0.5 if vmax <= vmin else np.clip((value - vmin) / (vmax - vmin), 0.0, 1.0)
    red, green, blue, _ = plt.get_cmap(cmap_name)(normalized)
    luminance = 0.299 * red + 0.587 * green + 0.114 * blue
    return "black" if luminance > 0.55 else "white"


def load_data(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    if "random_kernel" not in df.columns:
        df["random_kernel"] = "not_applicable"
    if "pointer_chase_chains" not in df.columns:
        df["pointer_chase_chains"] = 0
    missing = sorted(REQUIRED_COLUMNS - set(df.columns))
    if missing:
        raise RuntimeError(f"Input CSV is missing required columns: {', '.join(missing)}")

    df = df[df["experiment_mode"] == "single_device"].copy()
    df = df[df["access_pattern"].isin(READ_PATTERNS)].copy()
    df["access_repeats"] = df["access_repeats"].fillna(1).astype(int)
    df = df[df["access_repeats"] > 0].copy()
    df["cpu_threads"] = df["cpu_threads"].fillna(0).astype(int)
    if "cpu_read_kernel" not in df.columns:
        df["cpu_read_kernel"] = "unknown"
    df["size_order"] = df["size_label"].map(parse_size_label)

    if df.empty:
        raise RuntimeError("No single-device read rows with access_repeats found.")

    return df


def apply_filters(df: pd.DataFrame, args: argparse.Namespace) -> pd.DataFrame:
    filters = {
        "access_device": args.device,
        "allocator": args.allocator,
        "access_pattern": args.access_pattern,
    }
    for column, value in filters.items():
        if value is not None:
            df = df[df[column] == value].copy()

    if args.cpu_threads is not None:
        wanted = {int(v) for v in args.cpu_threads.split(",")}
        df = df[df["cpu_threads"].isin(wanted)].copy()

    if args.min_repeats is not None:
        df = df[df["access_repeats"] >= args.min_repeats].copy()

    if args.max_repeats is not None:
        df = df[df["access_repeats"] <= args.max_repeats].copy()

    return df


def plot_bandwidth_vs_size(group: pd.DataFrame, output_file: Path, title: str) -> bool:
    if group["access_repeats"].nunique() <= 1:
        return False

    fig, ax = plt.subplots(figsize=(8, 4.8))
    sizes = [
        row.size_label
        for row in group[["size_label", "size_order"]]
        .drop_duplicates()
        .sort_values("size_order")
        .itertuples()
    ]

    for repeats, part in group.groupby("access_repeats"):
        table = (
            part.pivot_table(
                index="size_label",
                values="bandwidth_median_gb_s",
                aggfunc="median",
            )
            .reindex(sizes)
            .reset_index()
        )
        ax.plot(
            table["size_label"],
            table["bandwidth_median_gb_s"],
            marker="o",
            label=f"repeats={int(repeats)}",
        )

    ax.set_title(title)
    ax.set_xlabel("Buffer size")
    ax.set_ylabel("Median effective bandwidth [GB/s]")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(fontsize=8, title="Measured reads")
    fig.autofmt_xdate(rotation=35, ha="right")
    fig.tight_layout()
    output_file.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_file, dpi=220)
    plt.close(fig)
    print(f"Saved: {output_file}")
    return True


def plot_speedup_vs_repeats(group: pd.DataFrame, output_file: Path, title: str) -> bool:
    if 1 not in set(group["access_repeats"].unique()):
        return False
    if group["access_repeats"].nunique() <= 1:
        return False

    pivot = group.pivot_table(
        index="access_repeats",
        columns="size_label",
        values="bandwidth_median_gb_s",
        aggfunc="median",
    )
    sizes = [
        row.size_label
        for row in group[["size_label", "size_order"]]
        .drop_duplicates()
        .sort_values("size_order")
        .itertuples()
    ]
    pivot = pivot.reindex(index=sorted(pivot.index), columns=sizes)
    base = pivot.loc[1].replace(0, np.nan)
    speedup = pivot.div(base, axis=1)

    fig, ax = plt.subplots(figsize=(8, 4.8))
    for size in sizes:
        ax.plot(speedup.index, speedup[size], marker="o", label=size)

    ax.axhline(1.0, color="black", linewidth=0.8, alpha=0.5)
    ax.set_title(title)
    ax.set_xlabel("Measured read repetitions")
    ax.set_ylabel("Bandwidth speedup vs repeats=1 [x]")
    ax.set_xscale("log", base=2)
    ax.set_xticks(speedup.index)
    ax.set_xticklabels([str(int(v)) for v in speedup.index])
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(fontsize=8, title="Size")
    fig.tight_layout()
    output_file.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_file, dpi=220)
    plt.close(fig)
    print(f"Saved: {output_file}")
    return True


def plot_heatmap(group: pd.DataFrame, output_file: Path, title: str) -> bool:
    if group["access_repeats"].nunique() <= 1:
        return False

    sizes = [
        row.size_label
        for row in group[["size_label", "size_order"]]
        .drop_duplicates()
        .sort_values("size_order")
        .itertuples()
    ]
    repeats = sorted(group["access_repeats"].unique())
    table = group.pivot_table(
        index="access_repeats",
        columns="size_label",
        values="bandwidth_median_gb_s",
        aggfunc="median",
    ).reindex(index=repeats, columns=sizes)

    data = table.to_numpy(dtype=float)
    finite = data[np.isfinite(data)]
    if finite.size == 0:
        return False
    vmin = float(finite.min())
    vmax = float(finite.max())
    if vmin == vmax:
        vmax = vmin + 1.0

    cmap = "viridis"
    fig, ax = plt.subplots(figsize=(8, 4.8))
    image = ax.imshow(np.ma.masked_invalid(data), aspect="auto", cmap=cmap, vmin=vmin, vmax=vmax)

    ax.set_title(title)
    ax.set_xlabel("Buffer size")
    ax.set_ylabel("Measured read repetitions")
    ax.set_xticks(np.arange(len(sizes)))
    ax.set_xticklabels(sizes, rotation=35, ha="right")
    ax.set_yticks(np.arange(len(repeats)))
    ax.set_yticklabels([str(int(v)) for v in repeats])
    ax.tick_params(length=0)

    for spine in ax.spines.values():
        spine.set_visible(False)

    ax.set_xticks(np.arange(data.shape[1] + 1) - 0.5, minor=True)
    ax.set_yticks(np.arange(data.shape[0] + 1) - 0.5, minor=True)
    ax.grid(which="minor", color="white", linewidth=0.8)
    ax.tick_params(which="minor", bottom=False, left=False)

    for y in range(data.shape[0]):
        for x in range(data.shape[1]):
            value = data[y, x]
            if not np.isfinite(value):
                continue
            ax.text(
                x,
                y,
                f"{value:.2f}",
                ha="center",
                va="center",
                fontsize=7,
                color=annotation_color(cmap, vmin, vmax, value),
            )

    fig.colorbar(image, ax=ax, label="Median effective bandwidth [GB/s]")
    fig.tight_layout()
    output_file.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_file, dpi=220)
    plt.close(fig)
    print(f"Saved: {output_file}")
    return True


def plot_cpu_by_repeat(group: pd.DataFrame, output_file: Path, title: str) -> bool:
    cpu = group[group["access_device"] == "CPU"].copy()
    if cpu.empty:
        return False

    sizes = ordered_sizes(cpu)
    allocators = ordered_allocators(cpu["allocator"].unique())
    tables = []
    for allocator in allocators:
        part = cpu[cpu["allocator"] == allocator]
        table = part.pivot_table(
            index="cpu_threads",
            columns="size_label",
            values="bandwidth_median_gb_s",
            aggfunc="median",
        ).reindex(index=sorted(part["cpu_threads"].unique()), columns=sizes)
        if not table.empty:
            tables.append((allocator, table))

    if not tables:
        return False

    vmin, vmax = table_range([table for _, table in tables])
    cmap = "viridis"
    ncols = min(2, len(tables))
    nrows = int(np.ceil(len(tables) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(5.4 * ncols, 3.3 * nrows), constrained_layout=True)
    axes = np.atleast_1d(axes).ravel()

    image = None
    for ax, (allocator, table) in zip(axes, tables):
        image = draw_table_heatmap(ax, table, cmap, vmin, vmax)
        ax.set_title(ALLOCATOR_LABELS.get(allocator, allocator), fontsize=10)
        ax.set_xlabel("Buffer size", fontsize=9)
        ax.set_ylabel("CPU threads", fontsize=9)

    for ax in axes[len(tables):]:
        ax.axis("off")

    fig.suptitle(title, fontsize=12)
    fig.colorbar(image, ax=axes.tolist(), shrink=0.86, label="Median effective bandwidth [GB/s]")
    output_file.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_file, dpi=220)
    plt.close(fig)
    print(f"Saved: {output_file}")
    return True


def plot_gpu_by_repeat(group: pd.DataFrame, output_file: Path, title: str) -> bool:
    gpu = group[group["access_device"] == "GPU"].copy()
    if gpu.empty:
        return False

    sizes = ordered_sizes(gpu)
    allocators = ordered_allocators(gpu["allocator"].unique())
    table = gpu.pivot_table(
        index="allocator",
        columns="size_label",
        values="bandwidth_median_gb_s",
        aggfunc="median",
    ).reindex(index=allocators, columns=sizes)
    if table.empty:
        return False

    table = table.rename(index=lambda value: ALLOCATOR_LABELS.get(value, value))
    vmin, vmax = table_range([table])
    cmap = "viridis"

    height = max(3.4, 0.55 * len(table.index) + 2.0)
    width = max(7.2, 0.9 * len(table.columns) + 2.8)
    fig, ax = plt.subplots(figsize=(width, height), constrained_layout=True)
    image = draw_table_heatmap(ax, table, cmap, vmin, vmax)
    ax.set_title(title, fontsize=12)
    ax.set_xlabel("Buffer size", fontsize=9)
    ax.set_ylabel("Allocator", fontsize=9)
    fig.colorbar(image, ax=ax, label="Median effective bandwidth [GB/s]")
    output_file.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_file, dpi=220)
    plt.close(fig)
    print(f"Saved: {output_file}")
    return True


def plot_by_repeat_figures(df: pd.DataFrame, output_dir: Path) -> int:
    saved = 0
    group_cols = [
        "access_pattern", "random_kernel", "pointer_chase_chains",
        "access_repeats", "touch_mode", "managed_policy", "cpu_read_kernel",
    ]

    for key, group in df.groupby(group_cols, dropna=False):
        pattern, random_kernel, chains, repeats, touch, policy, cpu_read_kernel = key
        suffix = compact_title([
            ("random", str(random_kernel)),
            ("chains", str(int(chains)) if int(chains) > 0 else "not_applicable"),
            ("touch", str(touch)),
            ("policy", str(policy)),
            ("kernel", str(cpu_read_kernel)),
        ])
        suffix_text = f" | {suffix}" if suffix else ""
        stem_suffix = "" if not suffix else "_" + sanitize_filename(suffix.replace(" | ", "_"))

        saved += plot_cpu_by_repeat(
            group,
            output_dir / "by_repeat" / f"cpu_{pattern}_repeats{int(repeats)}{stem_suffix}.png",
            f"CPU {pretty_pattern(pattern)} - repeats={int(repeats)}{suffix_text}",
        )
        saved += plot_gpu_by_repeat(
            group,
            output_dir / "by_repeat" / f"gpu_{pattern}_repeats{int(repeats)}{stem_suffix}.png",
            f"GPU {pretty_pattern(pattern)} - repeats={int(repeats)}{suffix_text}",
        )

    return saved


def group_title(key: tuple) -> str:
    device, pattern, random_kernel, chains, allocator, cpu_threads, touch, policy, cpu_read_kernel = key
    title = f"{device} {pretty_pattern(pattern)} - {allocator}"
    suffix = compact_title([
        ("threads", str(int(cpu_threads))),
        ("random", str(random_kernel)),
        ("chains", str(int(chains)) if int(chains) > 0 else "not_applicable"),
        ("touch", str(touch)),
        ("policy", str(policy)),
        ("kernel", str(cpu_read_kernel)),
    ])
    if suffix:
        title = f"{title} | {suffix}"
    return title


def group_filename(key: tuple) -> str:
    device, pattern, random_kernel, chains, allocator, cpu_threads, touch, policy, cpu_read_kernel = key
    return "_".join(
        sanitize_filename(value)
        for value in [
            str(device).lower(),
            str(pattern),
            str(allocator),
            str(random_kernel),
            f"chains{int(chains)}",
            f"threads{int(cpu_threads)}",
            str(touch),
            str(policy),
            str(cpu_read_kernel),
        ]
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Plot single-device read bandwidth as a function of access repeats."
    )
    parser.add_argument("--input", required=True, help="Input summary_memory_bench.csv file.")
    parser.add_argument(
        "--output-dir",
        default="results/plots/access_repeats",
        help="Directory where PNG plots will be written.",
    )
    parser.add_argument("--device", choices=["CPU", "GPU"], default=None)
    parser.add_argument("--allocator", default=None)
    parser.add_argument("--access-pattern", choices=sorted(READ_PATTERNS), default=None)
    parser.add_argument("--cpu-threads", default=None, help="Optional comma-separated CPU thread filter.")
    parser.add_argument("--min-repeats", type=int, default=None)
    parser.add_argument("--max-repeats", type=int, default=None)
    args = parser.parse_args()

    df = load_data(Path(args.input))
    df = apply_filters(df, args)
    if df.empty:
        print("No rows left after filtering; no access-repeat plots generated.")
        return

    output_dir = Path(args.output_dir)
    group_cols = [
        "access_device",
        "access_pattern",
        "random_kernel",
        "pointer_chase_chains",
        "allocator",
        "cpu_threads",
        "touch_mode",
        "managed_policy",
        "cpu_read_kernel",
    ]

    saved = plot_by_repeat_figures(df, output_dir)
    for key, group in df.groupby(group_cols, dropna=False):
        if group["access_repeats"].nunique() <= 1:
            continue

        title = group_title(key)
        stem = group_filename(key)
        saved += plot_bandwidth_vs_size(
            group,
            output_dir / "bandwidth_vs_size" / f"access_repeats_bandwidth_{stem}.png",
            f"Effective bandwidth vs size - {title}",
        )
        saved += plot_speedup_vs_repeats(
            group,
            output_dir / "speedup_vs_repeats" / f"access_repeats_speedup_{stem}.png",
            f"Speedup vs repeats - {title}",
        )
        saved += plot_heatmap(
            group,
            output_dir / "heatmaps" / f"access_repeats_heatmap_{stem}.png",
            f"Effective bandwidth heatmap - {title}",
        )

    if saved == 0:
        print("No groups with more than one access_repeats value found; no plots generated.")


if __name__ == "__main__":
    main()
