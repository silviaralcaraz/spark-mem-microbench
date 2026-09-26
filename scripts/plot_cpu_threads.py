#!/usr/bin/env python3

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ALLOCATOR_ORDER = [
    "malloc",
    "cudaMallocManaged",
    "cudaHostAlloc",
    "mallocPlusCudaHostRegistered",
]

ALLOCATOR_LABELS = {
    "malloc": "malloc",
    "cudaMallocManaged": "cudaMallocManaged",
    "cudaHostAlloc": "cudaHostAlloc",
    "mallocPlusCudaHostRegistered": "malloc+register",
}


def sanitize_filename(value: str) -> str:
    return (
        str(value)
        .replace(" ", "_")
        .replace("/", "-")
        .replace(":", "-")
        .replace("+", "plus")
    )

PATTERN_LABELS = {
    "sequential_read": "Sequential read",
    "random_read": "Random read",
    "sequential_write": "Sequential write",
    "random_write": "Random write",
}

WRITE_CONDITIONS = [
    ("warm", "no_prefetch", "warm"),
    ("cold", "no_prefetch", "cold"),
    ("cold", "prefetch_to_cpu", "prefetch"),
]

READ_CONDITIONS = [
    ("warm", "no_prefetch", "warm"),
]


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


def ordered(values, preferred=None):
    values = list(dict.fromkeys(values))
    if preferred is None:
        return sorted(values)
    preferred_set = set(preferred)
    return [value for value in preferred if value in values] + sorted(
        value for value in values if value not in preferred_set
    )


def prepare_df(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    if "random_kernel" not in df.columns:
        df["random_kernel"] = "not_applicable"
    if "pointer_chase_chains" not in df.columns:
        df["pointer_chase_chains"] = 0
    required = {
        "cpu_threads",
        "allocator",
        "access_device",
        "access_pattern",
        "touch_mode",
        "managed_policy",
        "size_label",
        "bandwidth_median_gb_s",
    }
    missing = sorted(required - set(df.columns))
    if missing:
        raise RuntimeError(f"Input CSV is missing required columns: {', '.join(missing)}")

    if "experiment_mode" in df.columns:
        df = df[df["experiment_mode"] == "single_device"].copy()
    df = df[df["access_device"] == "CPU"].copy()
    df = df[df["cpu_threads"].fillna(0).astype(int) > 0].copy()

    if df.empty:
        raise RuntimeError("No CPU single-device rows with cpu_threads > 0 found.")

    df["cpu_threads"] = df["cpu_threads"].astype(int)
    df["size_order"] = df["size_label"].map(parse_size_label)
    return df


def pivot_bandwidth(df: pd.DataFrame, pattern: str, allocator: str, touch: str, policy: str, random_kernel: str | None = None):
    part = df[
        (df["access_pattern"] == pattern)
        & (df["allocator"] == allocator)
        & (df["touch_mode"] == touch)
        & (df["managed_policy"] == policy)
    ].copy()
    if random_kernel is not None:
        part = part[part["random_kernel"] == random_kernel].copy()
    if part.empty:
        return None

    threads = sorted(part["cpu_threads"].unique())
    sizes = [row.size_label for row in part[["size_label", "size_order"]].drop_duplicates().sort_values("size_order").itertuples()]
    table = part.pivot_table(
        index="cpu_threads",
        columns="size_label",
        values="bandwidth_median_gb_s",
        aggfunc="median",
    ).reindex(index=threads, columns=sizes)
    return table


def pivot_speedup(df: pd.DataFrame, pattern: str, allocator: str, touch: str, policy: str, random_kernel: str | None = None):
    bw = pivot_bandwidth(df, pattern, allocator, touch, policy, random_kernel)
    if bw is None or 1 not in bw.index:
        return None
    base = bw.loc[1]
    speedup = bw.div(base.replace(0, np.nan), axis=1)
    speedup = speedup.drop(index=1, errors="ignore")
    if speedup.empty:
        return None
    return speedup


def annotation_color(cmap_name: str, vmin: float, vmax: float, value: float) -> str:
    if not np.isfinite(value):
        return "black"
    if vmax <= vmin:
        normalized = 0.5
    else:
        normalized = np.clip((value - vmin) / (vmax - vmin), 0.0, 1.0)
    red, green, blue, _ = plt.get_cmap(cmap_name)(normalized)
    luminance = 0.299 * red + 0.587 * green + 0.114 * blue
    return "black" if luminance > 0.55 else "white"


def draw_heatmap(ax, table, cmap, vmin, vmax, annotate, fmt):
    data = table.to_numpy(dtype=float)
    masked = np.ma.masked_invalid(data)
    image = ax.imshow(masked, aspect="auto", cmap=cmap, vmin=vmin, vmax=vmax)

    ax.set_xticks(np.arange(len(table.columns)))
    ax.set_xticklabels(table.columns, rotation=35, ha="right", fontsize=8)
    ax.set_yticks(np.arange(len(table.index)))
    ax.set_yticklabels([str(v) for v in table.index], fontsize=8)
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
                if np.isnan(value):
                    continue
                color = annotation_color(cmap, vmin, vmax, value)
                ax.text(x, y, format(value, fmt), ha="center", va="center", fontsize=7, color=color)

    return image


def table_range(tables):
    values = np.concatenate([table.to_numpy(dtype=float).ravel() for table in tables if table is not None])
    values = values[~np.isnan(values)]
    if values.size == 0:
        return 0.0, 1.0
    lo = float(values.min())
    hi = float(values.max())
    if lo == hi:
        hi = lo + 1.0
    return lo, hi


def save_read_figure(df, output_dir: Path, metric: str, pattern: str, random_kernel: str | None = None):
    tables = []
    allocators = ordered(df["allocator"].unique(), ALLOCATOR_ORDER)
    for allocator in allocators:
        if metric == "bandwidth":
            table = pivot_bandwidth(df, pattern, allocator, "warm", "no_prefetch", random_kernel)
        else:
            table = pivot_speedup(df, pattern, allocator, "warm", "no_prefetch", random_kernel)
        tables.append((allocator, table))

    tables = [(a, t) for a, t in tables if t is not None]
    if not tables:
        return

    vmin, vmax = table_range([table for _, table in tables])
    if metric == "speedup":
        vmin = min(vmin, 1.0)

    fig, axes = plt.subplots(2, 2, figsize=(10, 6), constrained_layout=True)
    axes = axes.ravel()
    image = None
    for ax, (allocator, table) in zip(axes, tables):
        image = draw_heatmap(
            ax,
            table,
            cmap="viridis",
            vmin=vmin,
            vmax=vmax,
            annotate=True,
            fmt=".1f" if metric == "speedup" else ".2f",
        )
        ax.set_title(ALLOCATOR_LABELS.get(allocator, allocator), fontsize=10)
        ax.set_ylabel("threads", fontsize=9)

    for ax in axes[len(tables):]:
        ax.axis("off")

    kernel_suffix = "" if random_kernel is None else f" | random={random_kernel}"
    fig.suptitle(f"{PATTERN_LABELS[pattern]}{kernel_suffix} - {'bandwidth' if metric == 'bandwidth' else 'speedup vs 1 thread'}", fontsize=12)
    color_label = "Bandwidth [GB/s]" if metric == "bandwidth" else "Speedup [x]"
    fig.colorbar(image, ax=axes.tolist(), shrink=0.86, label=color_label)

    output_suffix = "" if random_kernel is None else f"_{sanitize_filename(random_kernel)}"
    output = output_dir / f"cpu_threads_{metric}_{pattern}{output_suffix}.png"
    fig.savefig(output, dpi=220)
    plt.close(fig)
    print(f"Saved: {output}")


def save_write_figure(df, output_dir: Path, metric: str, pattern: str, random_kernel: str | None = None):
    allocators = ordered(df["allocator"].unique(), ALLOCATOR_ORDER)
    tables = {}
    valid_tables = []

    for allocator in allocators:
        for touch, policy, label in WRITE_CONDITIONS:
            if metric == "bandwidth":
                table = pivot_bandwidth(df, pattern, allocator, touch, policy, random_kernel)
            else:
                table = pivot_speedup(df, pattern, allocator, touch, policy, random_kernel)
            tables[(allocator, label)] = table
            if table is not None:
                valid_tables.append(table)

    if not valid_tables:
        return

    vmin, vmax = table_range(valid_tables)
    if metric == "speedup":
        vmin = min(vmin, 1.0)

    fig, axes = plt.subplots(
        len(allocators),
        len(WRITE_CONDITIONS),
        figsize=(13, 2.2 * len(allocators)),
        constrained_layout=True,
        squeeze=False,
    )
    image = None

    for row, allocator in enumerate(allocators):
        for col, (_, _, label) in enumerate(WRITE_CONDITIONS):
            ax = axes[row, col]
            table = tables[(allocator, label)]
            if row == 0:
                ax.set_title(label, fontsize=10)
            if table is None:
                ax.axis("off")
                continue

            image = draw_heatmap(
                ax,
                table,
                cmap="viridis",
                vmin=vmin,
                vmax=vmax,
                annotate=True,
                fmt=".1f" if metric == "speedup" else ".2f",
            )

            if col == 0:
                ax.set_ylabel(f"{ALLOCATOR_LABELS.get(allocator, allocator)}\nthreads", fontsize=9)
            else:
                ax.set_ylabel("threads", fontsize=9)

    kernel_suffix = "" if random_kernel is None else f" | random={random_kernel}"
    fig.suptitle(f"{PATTERN_LABELS[pattern]}{kernel_suffix} - {'bandwidth' if metric == 'bandwidth' else 'speedup vs 1 thread'}", fontsize=12)
    color_label = "Bandwidth [GB/s]" if metric == "bandwidth" else "Speedup [x]"
    fig.colorbar(image, ax=axes.ravel().tolist(), shrink=0.88, label=color_label)

    output_suffix = "" if random_kernel is None else f"_{sanitize_filename(random_kernel)}"
    output = output_dir / f"cpu_threads_{metric}_{pattern}{output_suffix}.png"
    fig.savefig(output, dpi=220)
    plt.close(fig)
    print(f"Saved: {output}")


def main():
    parser = argparse.ArgumentParser(description="Plot CPU multithreading bandwidth and speedup heatmaps.")
    parser.add_argument("--input", required=True, help="Input summary_memory_bench.csv")
    parser.add_argument("--output-dir", required=True, help="Output directory for multithreading plots")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    df = prepare_df(Path(args.input))

    random_kernels = sorted(
        str(kernel)
        for kernel in df["random_kernel"].dropna().unique()
        if str(kernel) != "not_applicable"
    )

    for metric in ["bandwidth", "speedup"]:
        save_read_figure(df, output_dir, metric, "sequential_read")
        for random_kernel in random_kernels:
            save_read_figure(df, output_dir, metric, "random_read", random_kernel)
        save_write_figure(df, output_dir, metric, "sequential_write")
        for random_kernel in random_kernels:
            save_write_figure(df, output_dir, metric, "random_write", random_kernel)


if __name__ == "__main__":
    main()
