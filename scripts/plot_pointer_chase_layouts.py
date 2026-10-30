#!/usr/bin/env python3
"""Compare unprofiled pointer-chase layouts using raw CSVs and their sidecars."""

import argparse
import csv
import json
from pathlib import Path
import statistics

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ALLOCATORS = ["malloc", "mallocPlusCudaHostRegistered", "cudaHostAlloc",
              "cudaMalloc", "cudaMallocManaged"]


def size_label(size):
    unit = 2**30 if size >= 2**30 else 2**20
    return f"{size / unit:g} {'GiB' if unit == 2**30 else 'MiB'}"


def load_campaign(directory):
    if list(directory.glob("*.ncu-rep")):
        raise ValueError(f"Use unprofiled campaigns: {directory}")
    raw = directory / "spark_cuda_memory_bench.csv"
    with raw.open() as stream:
        rows = list(csv.DictReader(stream))
    details = [json.loads(line) for line in Path(str(raw) + ".pointer_chase.jsonl").read_text().splitlines()
               if line.strip()]
    if len({d["execution_id"] for d in details}) != 1 or len(details) != len(rows):
        raise ValueError(f"Expected one execution with a sidecar record per CSV row: {directory}")
    groups = {}
    settings = set()
    for ordinal, (row, detail) in enumerate(zip(rows, details), 1):
        if detail["csv_row"] != ordinal:
            raise ValueError(f"Sidecar row mismatch: {directory}:{ordinal}")
        for key in ("allocator", "access_pattern", "touch_mode", "managed_policy", "status"):
            if row[key] != detail[key]:
                raise ValueError(f"CSV/sidecar {key} mismatch: {directory}:{ordinal}")
        for key in ("size_bytes", "random_seed", "access_repeats", "repetition"):
            if int(row[key]) != detail[key]:
                raise ValueError(f"CSV/sidecar {key} mismatch: {directory}:{ordinal}")
        warmup = row["warmup"].lower() in ("true", "1")
        if warmup != detail["warmup"]:
            raise ValueError(f"Warmup mismatch: {directory}:{ordinal}")
        if warmup:
            continue
        if row["status"] != "ok":
            raise ValueError(f"Failed measured row: {directory}:{ordinal}: {row['status']}")
        if (row["experiment_mode"] != "single_device" or row["access_device"] != "GPU" or
                row["random_kernel"] != "pointer_chase" or "host_mapping" in detail):
            raise ValueError(f"Expected GPU pointer chase without page-mapping treatments: {directory}")
        size = int(row["size_bytes"])
        elapsed = float(row["access_time_us"])
        bandwidth = float(row["bandwidth_gb_s"])
        if elapsed <= 0 or abs(elapsed - detail["access_time_us"]) > 1e-5:
            raise ValueError(f"Invalid access timing: {directory}:{ordinal}")
        if abs(bandwidth - size * int(row["access_repeats"]) / elapsed / 1000) > 1e-5:
            raise ValueError(f"Invalid effective bandwidth: {directory}:{ordinal}")
        settings.add((row["touch_mode"], row["managed_policy"], int(row["random_seed"]),
                      int(row["access_repeats"]), detail["worker_chains_per_launch"]))
        chunk = 0 if detail["layout"] == "global" else detail["chunk_size_bytes"]
        key = (row["allocator"], row["access_pattern"], size, detail["layout"], chunk)
        groups.setdefault(key, []).append(bandwidth)
    if not groups:
        raise ValueError(f"No measured rows: {directory}")
    return groups, settings


def treatment_label(treatment):
    layout, chunk = treatment
    if layout == "global":
        return "Global"
    return f"{'Serial' if layout == 'chunked_serial' else 'Concurrent'} {size_label(chunk)} chunks"


def plot(records, output, settings):
    sizes = sorted({r["size_bytes"] for r in records})
    treatments = sorted({(r["layout"], r["chunk_size_bytes"]) for r in records},
                        key=lambda t: (t[0] != "global", t[0], t[1]))
    allocators = [a for a in ALLOCATORS if any(r["allocator"] == a for r in records)]
    allocators += sorted({r["allocator"] for r in records} - set(allocators))
    touch, policy, seed, repeats, workers = next(iter(settings))
    for operation in ("random_read", "random_write"):
        data = [r for r in records if r["operation"] == operation]
        if not data:
            continue
        for scale in ("linear", "log"):
            # Reserve a final panel for the shared legend and coverage notes.
            nrows = (len(allocators) + 3) // 3
            fig, axes = plt.subplots(nrows, 3, figsize=(15, 4 * nrows),
                                     sharex=True, sharey=True, squeeze=False)
            handles = {}
            for ax, allocator in zip(axes.flat, allocators):
                for index, treatment in enumerate(treatments):
                    samples = sorted((r for r in data if r["allocator"] == allocator and
                                      (r["layout"], r["chunk_size_bytes"]) == treatment),
                                     key=lambda r: r["size_bytes"])
                    if not samples:
                        continue
                    medians = [r["median_gb_s"] for r in samples]
                    label = treatment_label(treatment)
                    artist = ax.errorbar(
                        [r["size_bytes"] for r in samples], medians,
                        yerr=[[r["median_gb_s"] - r["min_gb_s"] for r in samples],
                              [r["max_gb_s"] - r["median_gb_s"] for r in samples]],
                        label=label, color=f"C{index % 10}",
                        marker=["X", "s", "D", "o", "^"][index % 5],
                        linestyle="--" if treatment[0] == "global" else "-",
                        markersize=6, capsize=3, linewidth=1.5)
                    handles[label] = artist
                ax.set_title("malloc + cudaHostRegister" if allocator == "mallocPlusCudaHostRegistered" else allocator)
                ax.set_xscale("log", base=2)
                ax.set_yscale(scale)
                ax.set_xticks(sizes, [size_label(s) for s in sizes])
                ax.set_xlim(min(sizes) / 1.15, max(sizes) * 1.15)
                ax.tick_params(labelbottom=True)
                ax.grid(True, axis="both", which="major", alpha=0.25)
            # Set shared limits after every panel has contributed its points.
            ymax = max(r["max_gb_s"] for r in data) * 1.12
            ymin = 0 if scale == "linear" else min(r["min_gb_s"] for r in data) / 1.3
            axes[0, 0].set_ylim(ymin, ymax)
            extra = list(axes.flat)[len(allocators):]
            for ax in extra:
                ax.axis("off")
            extra[0].legend(list(handles.values()), list(handles), loc="upper left", frameon=False)
            extra[0].text(0.03, 0.12,
                          "Markers: measured sizes only\nBars: min–max; points: median\n"
                          "Single-size treatments are isolated points.\n"
                          "Bandwidth counts payload bytes only.",
                          transform=extra[0].transAxes, fontsize=10, va="bottom")
            fig.suptitle(f"GPU pointer-chase {operation.removeprefix('random_')}s: global vs chunked access\n"
                         f"{workers:,} workers/launch; {touch}; {policy}; seed {seed}; read passes {repeats}",
                         fontsize=14)
            fig.supxlabel("Initial total buffer size")
            fig.supylabel("Effective bandwidth (GB/s)")
            fig.tight_layout(rect=(0.025, 0.035, 1, 0.92))
            name = f"{operation}_{scale}"
            for extension in ("png", "pdf"):
                fig.savefig(output / f"{name}.{extension}", dpi=200)
            plt.close(fig)
            print(f"Saved: {output / (name + '.png')}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", nargs="+", required=True, type=Path,
                        help="Campaign directories, oldest first; later inputs replace duplicate cases.")
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    selected = {}
    settings = set()
    replaced = 0
    for directory in args.inputs:
        groups, configuration = load_campaign(directory)
        settings.update(configuration)
        for key, samples in groups.items():
            replaced += key in selected
            selected[key] = (samples, str(directory.resolve()))
    if len(settings) != 1:
        raise ValueError("Keep touch, policy, seed, read passes, and workers/launch identical across inputs")
    records = []
    for (allocator, operation, size, layout, chunk), (samples, source) in sorted(selected.items()):
        records.append(dict(allocator=allocator, operation=operation, size_bytes=size,
                            layout=layout, chunk_size_bytes=chunk, repetitions=len(samples),
                            median_gb_s=statistics.median(samples), min_gb_s=min(samples),
                            max_gb_s=max(samples), source_campaign=source))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "comparison.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    plot(records, args.output_dir, settings)
    (args.output_dir / "README.md").write_text(
        "# Pointer-chase layout comparison\n\n"
        "X: initial total payload buffer size; Y: effective payload bandwidth in decimal GB/s.\n"
        "Read and write figures have one panel per allocator and shared axes.\n"
        "Both linear and logarithmic Y versions are provided as PNG and PDF.\n"
        "Warmups are excluded. Markers are medians; error bars span measured min–max.\n"
        "Missing measurements are not synthesized. Single-size treatments appear as points.\n\n"
        f"Later inputs replaced {replaced} repeated allocator/operation/size/layout cases; "
        "samples from repeated campaigns are not pooled. Source paths and sample counts are in comparison.csv.\n\n"
        "Global and chunked graphs differ in chain partitioning and launch count.\n"
        "These figures compare traversal strategies and do not establish page-size causality.\n\n"
        "Inputs, in precedence order:\n\n" + "".join(f"- {p.resolve()}\n" for p in args.inputs))
    print(f"Replaced duplicate cases: {replaced}; data: {args.output_dir / 'comparison.csv'}")


if __name__ == "__main__":
    main()
