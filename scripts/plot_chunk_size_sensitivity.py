#!/usr/bin/env python3
"""Plot serial pointer-chase chunk sensitivity from validated comparison data."""

import argparse
import csv
from pathlib import Path
import statistics

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ALLOCATORS = [
    ("malloc", "malloc", "#4c78a8", "o"),
    ("cudaMalloc", "cudaMalloc", "#f58518", "s"),
    ("cudaHostAlloc", "cudaHostAlloc (default)", "#54a24b", "^"),
    ("cudaMallocManaged", "cudaMallocManaged", "#e45756", "D"),
    ("mallocPlusCudaHostRegistered", "malloc+cudaHostRegister", "#b279a2", "v"),
]
CHUNKS = [64, 128, 256, 512]
OPERATIONS = ["random_read", "random_write"]


def plot_paper(rows, sizes, args):
    """A compact two-column-width figure: operations in rows, layouts in columns."""
    treatments = [(chunk, f"{chunk} MiB") for chunk in CHUNKS]
    medians = {(int(r["chunk_size_bytes"]) // 2**20, r["operation"],
                r["allocator"], int(r["size_bytes"])): float(r["median_gb_s"]) for r in rows}
    if args.global_input:
        groups = {}
        with args.global_input.open() as stream:
            for row in csv.DictReader(stream):
                if (row["random_kernel"] != "pointer_chase" or row["touch_mode"] != "warm" or
                        row["managed_policy"] != "no_prefetch" or
                        row["warmup"].lower() in ("true", "1")):
                    continue
                size = int(row["size_bytes"])
                if size not in sizes or row["access_pattern"] not in OPERATIONS:
                    continue
                if (row["status"] != "ok" or int(row["pointer_chase_chains"]) != 98304 or
                        int(row["access_repeats"]) != 1 or int(row["random_seed"]) != 12345):
                    raise ValueError("Global baseline settings do not match the chunk campaign")
                groups.setdefault((0, row["access_pattern"], row["allocator"], size), []).append(
                    float(row["bandwidth_gb_s"]))
        medians.update({key: statistics.median(values) for key, values in groups.items()})
        treatments.insert(0, (0, "Global*"))
    plt.rcParams.update({"font.family": "STIXGeneral", "font.size": 8.5,
                         "pdf.fonttype": 42, "ps.fonttype": 42,
                         "axes.linewidth": 0.6, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5})
    fig, axes = plt.subplots(2, len(treatments), figsize=(7, 2.9),
                             sharex=True, sharey=True, squeeze=False)
    handles = []
    for ci, (chunk, title) in enumerate(treatments):
        for ri, op in enumerate(OPERATIONS):
            ax = axes[ri, ci]
            for allocator, label, color, marker in ALLOCATORS:
                values = [medians[chunk, op, allocator, size] for size in sizes]
                line, = ax.plot([size / 2**30 for size in sizes], values,
                                color=color, marker=marker, markersize=3,
                                linewidth=1.05, markeredgewidth=0.4, label=label)
                if ri == ci == 0:
                    handles.append(line)
            if ri == 0:
                ax.set_title(title, fontsize=9, pad=4)
            ax.set_xscale("log", base=2)
            ax.set_xticks([size / 2**30 for size in sizes], [f"{size / 2**30:g}" for size in sizes])
            ax.set_xlim(min(sizes) / 2**30 / 1.12, max(sizes) / 2**30 * 1.12)
            ax.set_ylim(0, 18)
            ax.set_yticks([0, 5, 10, 15])
            ax.tick_params(length=2.5, width=0.6, pad=2)
            ax.grid(True, which="major", color="0.87", linewidth=0.45)
    axes[0, 0].set_ylabel("Read", fontsize=9, labelpad=4)
    axes[1, 0].set_ylabel("Write", fontsize=9, labelpad=4)
    fig.supylabel("Effective bandwidth (GB/s)", x=0.007, y=0.58, fontsize=9)
    fig.supxlabel("Buffer size (GiB)", y=0.12, fontsize=9)
    fig.legend(handles=handles, labels=[a[1] for a in ALLOCATORS], ncol=5,
               loc="lower center", bbox_to_anchor=(0.51, 0.005), frameon=False,
               fontsize=7.7, handlelength=1.4, handletextpad=0.35, columnspacing=0.9)
    fig.subplots_adjust(left=0.085, right=0.995, top=0.90, bottom=0.255,
                        hspace=0.14, wspace=0.12)
    args.output_prefix.parent.mkdir(parents=True, exist_ok=True)
    for extension in ("pdf", "png"):
        path = Path(f"{args.output_prefix}.{extension}")
        fig.savefig(path, dpi=240)
        print(f"Saved: {path}")
    plt.close(fig)
    caption = ("Median effective GPU payload bandwidth for pointer-chase reads (top) and "
               "writes (bottom), across five allocators and 1–32 GiB buffers. "
               "Columns identify traversal layouts and serial chunk sizes. "
               "All runs use warm GPU initialization, no prefetch, and 98,304 workers per launch. "
               "Chunked medians use three measured repetitions from the matching-configuration "
               "1–4 and 8–32 GiB campaigns. ")
    if args.global_input:
        caption += "*Global uses five measured repetitions from a separate September campaign."
    Path(f"{args.output_prefix}.caption.txt").write_text(caption + "\n")
    Path(f"{args.output_prefix}.tex").write_text(
        "\\begin{figure*}[t]\n"
        "  \\centering\n"
        f"  \\includegraphics[width=\\textwidth]{{{args.output_prefix}.pdf}}\n"
        f"  \\caption{{{caption.replace('–', '--')}}}\n"
        f"  \\label{{fig:{args.output_prefix.name.replace('_', '-')}}}\n"
        "  \\Description{Median read and write bandwidth for five GPU memory allocation "
        "methods, grouped by pointer-chase layout and total buffer size.}\n"
        "\\end{figure*}\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path,
                        help="comparison.csv generated by plot_pointer_chase_layouts.py")
    parser.add_argument("--output-prefix", required=True, type=Path)
    parser.add_argument("--chunk-size", type=int, choices=CHUNKS,
                        help="Render one chunk size (MiB) as a two-panel linear figure")
    parser.add_argument("--paper", action="store_true",
                        help="Compact 7-inch-wide median-only figure with all chunk sizes")
    parser.add_argument("--global-input", type=Path,
                        help="Optional historical global raw CSV, only for --paper")
    args = parser.parse_args()
    with args.input.open() as stream:
        rows = [r for r in csv.DictReader(stream) if r["layout"] == "chunked_serial"
                and int(r["chunk_size_bytes"]) // 2**20 in CHUNKS]
    sizes = sorted({int(r["size_bytes"]) for r in rows})
    if not sizes:
        raise ValueError("No serial chunk measurements found")
    points = {}
    for r in rows:
        key = (int(r["chunk_size_bytes"]), r["operation"], r["allocator"], int(r["size_bytes"]))
        if key in points:
            raise ValueError(f"Duplicate measurement: {key}")
        points[key] = r
    for chunk in CHUNKS:
        for op in OPERATIONS:
            for allocator, _, _, _ in ALLOCATORS:
                for size in sizes:
                    if (chunk * 2**20, op, allocator, size) not in points:
                        raise ValueError(f"Missing measurement: {chunk}, {op}, {allocator}, {size}")
    if args.paper:
        if args.chunk_size:
            parser.error("--paper includes all chunk sizes; omit --chunk-size")
        plot_paper(rows, sizes, args)
        return
    if args.global_input:
        parser.error("--global-input requires --paper")
    plt.rcParams.update({"font.family": "STIXGeneral", "font.size": 11,
                         "pdf.fonttype": 42, "axes.titlesize": 13,
                         "axes.labelsize": 12})
    args.output_prefix.parent.mkdir(parents=True, exist_ok=True)
    chunks = [args.chunk_size] if args.chunk_size else CHUNKS
    single = args.chunk_size is not None
    for scale in (("linear",) if single else ("linear", "log")):
        fig, axes = plt.subplots(len(chunks), 2, figsize=(8.5, 4.8) if single else (8.5, 11.5),
                                 sharex=True, sharey="col", squeeze=False)
        legend = []
        for ri, chunk in enumerate(chunks):
            for ci, op in enumerate(OPERATIONS):
                ax = axes[ri, ci]
                for allocator, label, color, marker in ALLOCATORS:
                    samples = [points[chunk * 2**20, op, allocator, size] for size in sizes]
                    medians = [float(r["median_gb_s"]) for r in samples]
                    artist = ax.errorbar(
                        [size / 2**30 for size in sizes], medians,
                        yerr=[[float(r["median_gb_s"]) - float(r["min_gb_s"]) for r in samples],
                              [float(r["max_gb_s"]) - float(r["median_gb_s"]) for r in samples]],
                        label=label, color=color, marker=marker, markersize=5,
                        linewidth=1.6, capsize=2, elinewidth=0.8)
                    if ri == ci == 0:
                        legend.append(artist)
                panel = chr(ord("a") + ri * 2 + ci)
                ax.set_title(f"({panel}) {'Read' if ci == 0 else 'Write'}, {chunk} MiB chunks")
                ax.set_xscale("log", base=2)
                ax.set_yscale(scale)
                ax.set_xticks([size / 2**30 for size in sizes], [f"{size / 2**30:g}" for size in sizes])
                ax.set_xlim(min(sizes) / 2**30 / 1.12, max(sizes) / 2**30 * 1.12)
                ax.tick_params(labelbottom=True)
                ax.grid(True, which="major", alpha=0.25)
        for ci, op in enumerate(OPERATIONS):
            samples = [r for r in rows if r["operation"] == op]
            low = 0 if scale == "linear" else min(float(r["min_gb_s"]) for r in samples) / 1.4
            high = max(float(r["max_gb_s"]) for r in samples) * 1.12
            axes[0, ci].set_ylim(low, high)
        fig.supxlabel("Buffer size (GiB)", y=0.23 if single else 0.109, fontsize=13)
        fig.supylabel("Effective bandwidth (GB/s)", x=0.025,
                      y=0.64 if single else 0.5, fontsize=13)
        fig.legend(handles=legend, labels=[a[1] for a in ALLOCATORS],
                   loc="lower center", bbox_to_anchor=(0.53, 0.025),
                   ncol=2, frameon=True, fontsize=10.5)
        fig.text(0.53, 0.011, "Serial traversal; 98,304 workers/launch; warm; medians and min–max of 3 runs",
                 ha="center", fontsize=9)
        fig.subplots_adjust(left=0.115, right=0.985, top=0.90 if single else 0.965,
                            bottom=0.36 if single else 0.16,
                            hspace=0.43, wspace=0.22)
        suffix = "" if scale == "linear" else "_log"
        for extension in ("pdf", "png"):
            path = Path(f"{args.output_prefix}{suffix}.{extension}")
            fig.savefig(path, dpi=220)
            print(f"Saved: {path}")
        plt.close(fig)


if __name__ == "__main__":
    main()
