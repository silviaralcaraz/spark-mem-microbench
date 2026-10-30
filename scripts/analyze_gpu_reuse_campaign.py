#!/usr/bin/env python3
"""Summarize a warm GPU read/write campaign; never modify source CSVs.

Generate per-kernel throughput tables, sample statistics, read/write plots,
and interpretation notes. Independent samples and inner read passes remain
distinct; all reported bandwidth counts payload bytes only.
"""

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import pandas as pd


ALLOCATORS = ["cudaMalloc", "cudaMallocManaged", "malloc", "cudaHostAlloc",
              "mallocPlusCudaHostRegistered"]
LABELS = {"mallocPlusCudaHostRegistered": "malloc + register"}
COLORS = ["#2563EB", "#008575", "#BA6413", "#8755B4", "#C74456"]
KEYS = ["allocator", "access_pattern", "random_kernel", "size_bytes", "size_label",
        "access_repeats", "pointer_chase_chains"]
KERNELS = [("sequential", "not_applicable", "Sequential"),
           ("random", "shuffle", "Shuffle"),
           ("random", "pointer_chase", "Pointer-chase")]


def select(source):
    raw = pd.read_csv(source)
    for field, expected in [("experiment_mode", "single_device"), ("access_device", "GPU"),
                            ("touch_mode", "warm"), ("managed_policy", "no_prefetch")]:
        if not raw[field].eq(expected).all():
            raise ValueError(f"This analyzer requires {field}={expected}")
    if raw.random_seed.nunique() != 1:
        raise ValueError("Analyze different seeds separately")
    checked = 0
    with source.open(newline="") as stream:
        for row in csv.DictReader(stream):
            if row["status"] != "ok":
                continue
            n = int(row["size_bytes"]) // 8
            repeats = int(row["access_repeats"])
            if row["access_pattern"].endswith("_write") and repeats != 1:
                raise ValueError("Expected writes to make one pass")
            expected = n * (n + 1) // 2 * repeats % (1 << 64)
            if int(row["checksum"]) != expected:
                raise ValueError("Checksum does not match initialized payload / traversal count")
            checked += 1
    measured = raw[raw.status.eq("ok")
                   & raw.warmup.astype(str).str.lower().eq("false")].copy()
    if measured.empty or (measured.access_time_us <= 0).any():
        raise ValueError("No valid positive-duration measurements")
    calculated = measured.size_bytes * measured.access_repeats / measured.access_time_us / 1000
    if not np.allclose(calculated, measured.bandwidth_gb_s, rtol=1e-5, atol=1e-6):
        raise ValueError("Payload bandwidth disagrees with size × repeats / duration")
    return raw, measured, checked


def summarize(data):
    return data.groupby(KEYS).agg(
        samples=("access_time_us", "size"),
        payload_median_gb_s=("bandwidth_gb_s", "median"),
        payload_min_gb_s=("bandwidth_gb_s", "min"),
        payload_max_gb_s=("bandwidth_gb_s", "max"),
        median_kernel_us=("access_time_us", "median"),
        timing_cv_percent=("access_time_us", lambda s: 100 * s.std() / s.mean()),
    ).reset_index()


def kernel_table(summary, pattern, kernel, op):
    data = summary[(summary.access_pattern == f"{pattern}_{op}")
                   & (summary.random_kernel == kernel)]
    if data.duplicated(["allocator", "size_bytes"]).any():
        raise ValueError("Multiple repeat/chain settings; do not merge different workloads")
    return data.pivot(index=["size_bytes", "size_label"], columns="allocator",
                      values="payload_median_gb_s").reindex(columns=ALLOCATORS).sort_index()


def plots(summary, output):
    with PdfPages(output / "campaign_throughput.pdf") as pdf:
        for op in ("read", "write"):
            fig, axes = plt.subplots(1, 3, figsize=(16, 5), layout="constrained")
            for ax, (pattern, kernel, title) in zip(axes, KERNELS):
                data = summary[(summary.access_pattern == f"{pattern}_{op}")
                               & summary.random_kernel.eq(kernel)]
                for allocator, color in zip(ALLOCATORS, COLORS):
                    part = data[data.allocator.eq(allocator)].sort_values("size_bytes")
                    x = list(range(len(part)))
                    ax.plot(x, part.payload_median_gb_s, "o-", color=color,
                            label=LABELS.get(allocator, allocator), markersize=4)
                    ax.fill_between(x, part.payload_min_gb_s.to_numpy(),
                                    part.payload_max_gb_s.to_numpy(), color=color, alpha=.12)
                sizes = data[["size_bytes", "size_label"]].drop_duplicates().sort_values("size_bytes")
                ax.set_xticks(range(len(sizes)), sizes.size_label)
                ax.set_title(title, weight="bold")
                ax.set_yscale("log")
                ax.set_ylabel("Payload throughput (GB/s), log scale")
                ax.set_xlabel("Payload size (discrete sizes)")
                ax.grid(alpha=.2)
            repeats = sorted(summary[summary.access_pattern.str.endswith(f"_{op}")].access_repeats.unique())
            fig.suptitle(f"Warm GPU {op}s · passes per kernel: {', '.join(f'{int(r):,}' for r in repeats)}\n"
                         "Medians of independent samples; shading: observed ranges; panels use separate y scales")
            axes[-1].legend(fontsize=8, loc="best")
            fig.savefig(output / f"{op}_throughput.png", dpi=160)
            fig.savefig(output / f"{op}_throughput.pdf")
            pdf.savefig(fig)
            plt.close(fig)


def value(summary, allocator, pattern, kernel, size):
    group = summary[summary.allocator.eq(allocator) & summary.access_pattern.eq(pattern)
                    & summary.random_kernel.eq(kernel) & summary.size_bytes.eq(size)]
    return group.payload_median_gb_s.iloc[0] if len(group) == 1 else np.nan


def report(summary, raw, measured, checked, source, output):
    counts = sorted(int(v) for v in summary.samples.unique())
    failed = int((raw.status != "ok").sum())
    lines = ["# Warm GPU small-buffer campaign", "", f"Source: `{source.resolve()}`", "",
             f"Raw rows: {len(raw)}; successful measured rows: {len(measured)}; "
             f"configuration groups: {len(summary)}; samples per group: {counts}; "
             f"non-ok rows: {failed}; verified successful checksums: {checked}.", "",
             "## Measurement scope", "",
             "Read throughput averages repeated passes in a single kernel; writes make one pass. "
             "Do not interpret read/write ratios as an intrinsic load/store performance comparison. "
             "Payload GB/s excludes index metadata and checksum traffic. Setup is outside the access "
             "timer. Cache reuse can produce payload rates above physical DRAM bandwidth. "
             "Each independent sample requests a new payload allocation; GPU index metadata is also "
             "allocated for each access invocation. All groups are warm, GPU, no-prefetch, with one seed.", ""]
    for op in ("read", "write"):
        lines += [f"## {op.title()} throughput", "", f"![{op}](./{op}_throughput.png)", ""]
        for pattern, kernel, title in KERNELS:
            table = kernel_table(summary, pattern, kernel, op)
            table.to_csv(output / f"{op}_{title.lower().replace('-', '_')}_gb_s.csv")
            lines += [f"### {title}", "", "Median payload GB/s:", "",
                      "| Payload | " + " | ".join(ALLOCATORS) + " |",
                      "|---|" + "---:|" * len(ALLOCATORS)]
            for (_, size_label), row in table.iterrows():
                cells = [f"{row[a]:.2f}" if pd.notna(row[a]) else "—" for a in ALLOCATORS]
                lines.append("| " + size_label + " | " + " | ".join(cells) + " |")
            lines.append("")
    chains = summary[summary.random_kernel.eq("pointer_chase")][
        ["size_bytes", "size_label", "pointer_chase_chains"]].drop_duplicates().sort_values("size_bytes")
    lines += ["## Pointer-chase concurrency", "",
              "The automatic chain count changes with size. In the current implementation each GPU "
              "thread handles one chain, and threads with no chain return. With 256-thread blocks:", "",
              "| Payload | Chains | Blocks with useful chains | Upper bound on SMs with useful chains |",
              "|---|---:|---:|---:|"]
    for row in chains.itertuples():
        blocks = (int(row.pointer_chase_chains) + 255) // 256
        lines.append(f"| {row.size_label} | {row.pointer_chase_chains} | {blocks} | {blocks} |")
    lines += ["", "These block counts are upper bounds on useful-work coverage, not measured occupancy. "
              "They are not the total launched grid size. At 4 KiB/64 KiB/1 MiB, pointer-chase can "
              "put useful chain work on at most one SM. Its curve therefore combines dependencies, "
              "memory behavior, and increasing parallelism. The 10000-pass choice was calibrated for "
              "sequential/shuffle at selected sizes, not pointer-chase.", "", "## Findings", ""]
    mib = 1024**2
    seq1 = value(summary, "cudaMalloc", "sequential_read", "not_applicable", mib)
    shuffle1 = value(summary, "cudaMalloc", "random_read", "shuffle", mib)
    if pd.notna(seq1) and pd.notna(shuffle1):
        lines.append(f"- At 1 MiB, cudaMalloc sequential reads reach {seq1:.2f} GB/s versus "
                     f"{shuffle1:.2f} GB/s for shuffle ({seq1/shuffle1:.2f}×). "
                     "Sequential rates are nearly allocator-independent at this size, whereas "
                     "shuffle exposes large allocation-path differences.")
    for size in (16*mib, 24*mib):
        managed = value(summary, "cudaMallocManaged", "random_read", "pointer_chase", size)
        device = value(summary, "cudaMalloc", "random_read", "pointer_chase", size)
        managed_w = value(summary, "cudaMallocManaged", "random_write", "pointer_chase", size)
        device_w = value(summary, "cudaMalloc", "random_write", "pointer_chase", size)
        if all(pd.notna(x) for x in (managed, device, managed_w, device_w)):
            lines.append(f"- At {size//mib} MiB, managed memory beats cudaMalloc for pointer-chase: "
                         f"reads {managed:.2f} versus {device:.2f} GB/s ({managed/device:.2f}×), "
                         f"writes {managed_w:.2f} versus {device_w:.2f} GB/s "
                         f"({managed_w/device_w:.2f}×). This is observed in both operations in "
                         "this campaign, not a universal allocator ranking. Mapping, cache, and "
                         "translation differences are hypotheses; timings do not establish the cause.")
    lines += ["- At 4–64 KiB, sequential and shuffle read rates are almost allocator-independent. "
              "At 1 MiB and above, random accesses expose much larger differences. Small allocations "
              "do not eliminate allocation-path effects.",
              "- At 16–24 MiB, even sequential reads separate by allocator. Sequential versus random "
              "also have different working-set footprints: payload only versus payload plus a "
              "32-bit index per 64-bit payload element. Cache capacity/layout effects are plausible "
              "but need counters and controlled page-mapping experiments to verify.",
              "- Single-pass tiny-buffer writes include substantial fixed kernel work, and the "
              "pointer-chase and grid-stride kernels have different checksum participation. These "
              "numbers characterize kernel-level behavior, not a hardware peak store bandwidth.", "",
              "## Variability", "",
              "Timing coefficient of variation above 5% (sample standard deviation / mean):", "",
              "| Allocator | Access | Random kernel | Payload | Timing CV | Median GB/s |",
              "|---|---|---|---|---:|---:|"]
    for row in summary[summary.timing_cv_percent > 5].sort_values("timing_cv_percent", ascending=False).itertuples():
        lines.append(f"| {row.allocator} | {row.access_pattern} | {row.random_kernel} | "
                     f"{row.size_label} | {row.timing_cv_percent:.2f}% | {row.payload_median_gb_s:.2f} |")
    lines += ["", "Five independent samples do not establish statistical significance or isolate "
              "allocation effects from runtime state. Preserve the sample ranges and do not report "
              "tiny percentage allocator differences as strong conclusions.", "",
              "## Suggested next steps", "",
              "1. Preserve these as repeated-read and single-pass-write results, with separate figures.",
              "2. Treat auto pointer-chase as its own dependency/concurrency experiment. If comparing "
              "sustained GPU throughput, perform a separate chain-count sweep; do not attribute "
              "the entire gap from shuffle to random layout alone.",
              "3. Target the managed/device pointer-chase difference at 16 MiB for profiling and "
              "repeatability confirmation, keeping size, chain count, kernel, and pass count identical.",
              "4. Continue the planned controlled page-size investigation; this timing campaign "
              "alone does not prove a page-size or TLB explanation.", "",
              "Regenerate from the project root:", "", "```bash",
              f".venv/bin/python scripts/analyze_gpu_reuse_campaign.py --input {source.parent}",
              "```", ""]
    (output / "README.md").write_text("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    source = args.input / "spark_cuda_memory_bench.csv" if args.input.is_dir() else args.input
    output = args.output_dir or source.parent / "campaign_analysis"
    output.mkdir(parents=True, exist_ok=True)
    raw, measured, checked = select(source)
    summary = summarize(measured)
    summary.to_csv(output / "sample_statistics.csv", index=False)
    summary.sort_values("timing_cv_percent", ascending=False).to_csv(output / "variability.csv", index=False)
    report(summary, raw, measured, checked, source, output)
    plots(summary, output)
    print(f"Verified {checked} checksums; {len(measured)} measured rows in {len(summary)} configurations.")
    print(output.resolve())


if __name__ == "__main__":
    main()
