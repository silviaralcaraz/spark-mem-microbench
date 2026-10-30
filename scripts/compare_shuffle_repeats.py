#!/usr/bin/env python3
"""Compare matched warm GPU shuffle reads with 1 versus 50 access repeats.

Raw CSVs are read only. Output contains study-specific derived CSVs, a report,
and vector PDF / PNG plots. Shading denotes observed min/max, not confidence
intervals. Default inputs are the September 17 and September 25 campaigns.
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
KEYS = ["experiment_mode", "allocator", "access_device", "access_pattern",
        "random_kernel", "touch_mode", "managed_policy", "cpu_threads",
        "cpu_read_kernel", "random_seed", "pointer_chase_chains", "size_bytes"]


def load(path, repeats):
    data = pd.read_csv(path)
    mask = ((data["experiment_mode"] == "single_device")
            & (data["access_device"].str.lower() == "gpu")
            & (data["access_pattern"] == "random_read")
            & (data["random_kernel"] == "shuffle")
            & (data["touch_mode"] == "warm")
            & (data["managed_policy"] == "no_prefetch")
            & (data["access_repeats"] == repeats)
            & (data["warmup"].astype(str).str.lower() == "false")
            & (data["status"] == "ok"))
    data = data.loc[mask].copy()
    if data.empty:
        raise ValueError(f"No valid matching rows with {repeats} repeats: {path}")
    if (data["access_time_us"] <= 0).any():
        raise ValueError(f"Nonpositive access time in {path}")
    data["source_csv"] = str(path.resolve())
    data["time_per_pass_us"] = data["access_time_us"] / repeats
    data["payload_gb_s"] = data["size_bytes"] * repeats / data["access_time_us"] / 1000
    # CSV throughput is rounded; independently verify the repeat normalization.
    if ((data.payload_gb_s - data.bandwidth_gb_s).abs()
            > 1e-5 * data.payload_gb_s.abs() + 1e-6).any():
        raise ValueError(f"Recorded bandwidth disagrees with bytes/time in {path}")
    return data


def summarize(data):
    return data.groupby(KEYS, dropna=False).agg(
        size_label=("size_label", "first"),
        samples=("access_time_us", "size"),
        time_median_us=("access_time_us", "median"),
        time_min_us=("access_time_us", "min"),
        time_max_us=("access_time_us", "max"),
        time_cv_percent=("access_time_us", lambda s: 100 * s.std() / s.mean()),
        per_pass_median_us=("time_per_pass_us", "median"),
        per_pass_min_us=("time_per_pass_us", "min"),
        per_pass_max_us=("time_per_pass_us", "max"),
        bandwidth_median_gb_s=("payload_gb_s", "median"),
        bandwidth_min_gb_s=("payload_gb_s", "min"),
        bandwidth_max_gb_s=("payload_gb_s", "max"),
    ).reset_index()


def plot(comparison, output):
    allocators = sorted(comparison.allocator.unique())
    fig, axes = plt.subplots(3, len(allocators), figsize=(7 * len(allocators), 12),
                             squeeze=False, sharex="col", layout="constrained")
    for col, allocator in enumerate(allocators):
        data = comparison[comparison.allocator == allocator].sort_values("size_bytes")
        x = data.size_bytes.to_numpy()
        for repeat, color, marker in [(1, "#2563EB", "o"), (50, "#008575", "s")]:
            for row, metric, unit in [(0, "bandwidth", "Payload throughput (GB/s)"),
                                       (1, "per_pass", "Average time per pass (µs)")]:
                suffix = "gb_s" if metric == "bandwidth" else "us"
                ax = axes[row, col]
                ax.plot(x, data[f"{metric}_median_{suffix}_{repeat}"], marker=marker,
                        color=color, label=f"{repeat} repeat" + ("s" if repeat > 1 else ""))
                ax.fill_between(x, data[f"{metric}_min_{suffix}_{repeat}"].to_numpy(),
                                data[f"{metric}_max_{suffix}_{repeat}"].to_numpy(),
                                color=color, alpha=.13)
                ax.set_ylabel(unit)
                ax.set_yscale("log")
        ax = axes[2, col]
        ax.plot(x, data.speedup, "o-", color="#8755B4")
        ax.fill_between(x, data.speedup_observed_low.to_numpy(),
                        data.speedup_observed_high.to_numpy(), color="#8755B4", alpha=.13)
        ax.axhline(1, color="#64748B", linestyle="--", linewidth=1)
        ax.set_yscale("log", base=2)
        ax.set_ylabel("Throughput ratio: 50 repeats / 1 repeat")
        ax.set_xlabel("Payload allocation size (index storage adds 50%)")
        axes[0, col].set_title(allocator, fontsize=15, weight="bold")
        axes[0, col].legend()
        for row in range(3):
            axes[row, col].set_xscale("log", base=2)
            axes[row, col].set_xticks(x, data.size_label, rotation=35)
            axes[row, col].grid(alpha=.2, which="major")
    fig.suptitle("GPU shuffle reads: 1 vs 50 repeats\n"
                 "Warm, no prefetch · medians of five measurements · shading: observed ranges\n"
                 "Separate campaigns: 1 repeat on Sep 25; 50 repeats on Sep 17, 2026", fontsize=14)
    fig.savefig(output / "shuffle_reads_1_vs_50.pdf")
    fig.savefig(output / "shuffle_reads_1_vs_50.png", dpi=160)
    plt.close(fig)
    fig, overview = plt.subplots(1, len(allocators), figsize=(7 * len(allocators), 4.5),
                                 squeeze=False, sharey=True, layout="constrained")
    for col, allocator in enumerate(allocators):
        data = comparison[comparison.allocator == allocator].sort_values("size_bytes")
        ax = overview[0, col]
        x = list(range(len(data)))
        for repeat, color, marker in [(1, "#2563EB", "o"), (50, "#008575", "s")]:
            ax.plot(x, data[f"bandwidth_median_gb_s_{repeat}"], color=color, marker=marker,
                    label=f"{repeat} repeat" + ("s" if repeat > 1 else ""))
            ax.fill_between(x, data[f"bandwidth_min_gb_s_{repeat}"].to_numpy(),
                            data[f"bandwidth_max_gb_s_{repeat}"].to_numpy(), color=color, alpha=.13)
        ax.set_yscale("log")
        ax.set_xticks(x, data.size_label)
        ax.set_title(allocator, weight="bold")
        ax.set_xlabel("Payload allocation (discrete sizes)")
        ax.grid(alpha=.2)
        ax.legend()
    overview[0, 0].set_ylabel("Median payload throughput (GB/s)")
    fig.suptitle("GPU shuffle reads: warm, no prefetch · 5 samples per case\n"
                 "1 repeat: Sep 25; 50 repeats: Sep 17, 2026", fontsize=12)
    fig.savefig(output / "throughput_overview.png", dpi=160)
    fig.savefig(output / "throughput_overview.pdf")
    plt.close(fig)


def report(data, args, output):
    lines = ["# Shuffle random reads: 1 versus 50 repeats", "",
             "Matched warm GPU single-device reads, no prefetch, seed 12345. "
             "Warmups and unsuccessful rows are excluded. Each displayed case has five measurements. "
             "Every configuration field except access_repeats is matched; unmatched sizes/allocators are excluded.", "",
             f"- 1-repeat input: `{args.one.relative_to(ROOT) if args.one.is_relative_to(ROOT) else args.one}`",
             f"- 50-repeat input: `{args.fifty.relative_to(ROOT) if args.fifty.is_relative_to(ROOT) else args.fifty}`", "",
             "Both metadata files identify dgx-spark-03, NVIDIA GB10, driver 580.95.05, CUDA 13.0, "
             "and Git HEAD a68c440b413575e89926bafcb08d48b29c6c4928. Both record modified source files, "
             "so identical binaries cannot be established from the metadata. The runs were eight days apart; "
             "these observations are not a controlled same-session experiment.", "",
             "![Comparison](shuffle_reads_1_vs_50.png)", "",
             "All GB/s values count payload bytes only. Average time per pass is total measured kernel "
             "time divided by access_repeats; it is not an individually timed steady-state pass. "
             "Plot shading is the observed sample range, not a confidence interval. Ratio shading uses "
             "minimum 50-repeat bandwidth / maximum 1-repeat bandwidth and the reverse extremes.", ""]
    for allocator, part in data.groupby("allocator"):
        lines.extend([f"## {allocator}", "",
                      "| Payload | 1 repeat GB/s | 50 repeats GB/s | Ratio | 1 repeat µs | 50 repeats total µs | 50 repeats µs/pass | CV%, 1 / 50 |",
                      "|---|---:|---:|---:|---:|---:|---:|---:|"])
        for _, r in part.sort_values("size_bytes").iterrows():
            lines.append(f"| {r.size_label_1} | {r.bandwidth_median_gb_s_1:.2f} | "
                         f"{r.bandwidth_median_gb_s_50:.2f} | {r.speedup:.2f}× | "
                         f"{r.time_median_us_1:.2f} | {r.time_median_us_50:.2f} | "
                         f"{r.per_pass_median_us_50:.2f} | {r.time_cv_percent_1:.2f} / {r.time_cv_percent_50:.2f} |")
        lines.append("")
    lines.extend(["## Interpretation", "",
        "- At 4–64 KiB, total kernel duration remains about 53–57 µs for either repeat count, "
        "despite 50 times the payload accesses. Fixed kernel work, including the per-thread atomic "
        "checksum, dominates; cache reuse can also help. The roughly 50× throughput ratio does not "
        "indicate 50× higher DRAM bandwidth. Exact attribution requires profiling.",
        "- At 1 MiB, throughput increases roughly 14–15×. Repetition amortizes fixed work and can "
        "reuse the payload and indices. The combined logical working set is 1.5 MiB. "
        "Cache residency is a plausible explanation, not verified by these timings.",
        "- At 16 MiB, gains are 23% for cudaMalloc and 15% for managed memory; at 24 MiB, "
        "16% and 4%. Payload plus indices occupies 24 and 36 MiB respectively. The diminishing "
        "benefit is consistent with reduced cache reuse, but these data alone do not identify a cache boundary.",
        "- At 256 MiB and 1 GiB, throughput changes by about −0.8% to +2.1%; total duration scales "
        "approximately with the repeat count. There is no substantial throughput benefit from repetition "
        "in these large-buffer measurements. Counters are needed to establish the limiting resource.",
        "- cudaMalloc outperforms managed memory at intermediate sizes: at 16 MiB the ratio is "
        "1.94× for one repeat and 2.07× for 50; at 24 MiB it is 2.83× and 3.15×. The gap persists "
        "with repetition. These warm no-prefetch cases do not establish page migration as its cause.",
        "- Repeat count does not create new random layouts. Each pass uses the same deterministic permutation. "
        "The first pass and subsequent passes cannot be separated from aggregate timing.", "",
        "## Suggested confirmation", "",
        "Run access_repeats=1,2,5,10,50 together using the same binary, seed, warm/no-prefetch configuration "
        "and allocator. Repeat the sweep in a different order to assess clock/temperature drift. "
        "Profile representative 64 KiB, 1 MiB, 16–24 MiB, and 256 MiB cases separately to measure "
        "cache traffic, DRAM bytes, and checksum-atomic cost. Keep raw CSVs unchanged.", "",
        "Regenerate this study from the repository root:", "",
        "```bash", ".venv/bin/python scripts/compare_shuffle_repeats.py", "```", ""])
    (output / "README.md").write_text("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--one", type=Path, default=ROOT / "results/20260925-155219-cudaMalloc-managed-touch-prefetch-comparison/single_device/spark_cuda_memory_bench.csv")
    parser.add_argument("--fifty", type=Path, default=ROOT / "results/20260917-192331-single-device-gpu_until1GiB_access50/single_device/spark_cuda_memory_bench.csv")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "doc/shuffle_repeat_comparison")
    args = parser.parse_args()
    args.one, args.fifty = args.one.resolve(), args.fifty.resolve()
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    one, fifty = load(args.one, 1), load(args.fifty, 50)
    left, right = summarize(one), summarize(fifty)
    comparison = left.merge(right, on=KEYS, suffixes=("_1", "_50"), validate="one_to_one")
    if comparison.empty:
        raise ValueError("No matched configurations")
    comparison["size_label"] = comparison["size_label_1"]
    comparison["speedup"] = comparison.bandwidth_median_gb_s_50 / comparison.bandwidth_median_gb_s_1
    comparison["total_time_ratio"] = comparison.time_median_us_50 / comparison.time_median_us_1
    comparison["speedup_observed_low"] = comparison.bandwidth_min_gb_s_50 / comparison.bandwidth_max_gb_s_1
    comparison["speedup_observed_high"] = comparison.bandwidth_max_gb_s_50 / comparison.bandwidth_min_gb_s_1
    comparison["working_set_bytes"] = comparison.size_bytes * 3 // 2
    comparison["source_csv_1"] = str(args.one)
    comparison["source_csv_50"] = str(args.fifty)
    comparison.to_csv(output / "matched_comparison.csv", index=False)
    matched_keys = comparison[KEYS]
    samples = pd.concat([one.merge(matched_keys, on=KEYS, validate="many_to_one"),
                         fifty.merge(matched_keys, on=KEYS, validate="many_to_one")])
    samples.to_csv(output / "matched_samples.csv", index=False)
    plot(comparison, output)
    report(comparison, args, output)
    print(f"Matched {len(comparison)} configurations; {len(samples)} measured rows. Output: {output}")


if __name__ == "__main__":
    main()
