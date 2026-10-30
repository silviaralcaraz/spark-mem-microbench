#!/usr/bin/env python3
"""Analyze focused single-device read-repeat campaigns without changing raw CSVs.

Outputs grouped sample statistics, observed repeat-count gains, diagnostic
linear time models, a report, and PDF/PNG plots. Models are descriptive fits,
not measurements of asymptotic bandwidth or a guarantee of future convergence.
"""

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


FIXED = ["experiment_mode", "allocator", "access_device", "touch_mode",
         "managed_policy", "cpu_threads", "cpu_read_kernel", "random_seed",
         "pointer_chase_chains"]
CASE = ["access_pattern", "random_kernel", "size_bytes", "size_label"]


def load(path, allocator=None):
    data = pd.read_csv(path)
    for field in FIXED + CASE + ["access_repeats", "access_time_us", "bandwidth_gb_s", "warmup", "status"]:
        if field not in data:
            raise ValueError(f"Missing column: {field}")
    if allocator is not None:
        data = data[data.allocator.eq(allocator)].copy()
    if not data.status.eq("ok").all():
        print("Excluding non-ok rows:", data.status.value_counts().to_dict())
    selected = data[(data.status == "ok")
                    & data.warmup.astype(str).str.lower().eq("false")
                    & data.access_pattern.isin(["sequential_read", "random_read"])
                    & data.experiment_mode.eq("single_device")].copy()
    if selected.empty:
        raise ValueError("No successful measured single-device read rows")
    for field in FIXED:
        if selected[field].nunique(dropna=False) != 1:
            raise ValueError(f"Analyze a focused campaign with a single {field}")
    if (selected.access_time_us <= 0).any() or (selected.access_repeats <= 0).any():
        raise ValueError("Times and repeats must be positive")
    selected["per_pass_us"] = selected.access_time_us / selected.access_repeats
    calculated = selected.size_bytes * selected.access_repeats / selected.access_time_us / 1000
    if not np.allclose(calculated, selected.bandwidth_gb_s, rtol=1e-5, atol=1e-6):
        raise ValueError("Recorded throughput disagrees with payload bytes / duration")
    # Parse integer checksums directly to avoid loss of precision through float64.
    checked = 0
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            if allocator is not None and row["allocator"] != allocator:
                continue
            if row["status"] != "ok" or row["access_pattern"] not in ("sequential_read", "random_read"):
                continue
            n = int(row["size_bytes"]) // 8
            expected = n * (n + 1) // 2 * int(row["access_repeats"]) % (1 << 64)
            if int(row["checksum"]) != expected:
                raise ValueError("Read checksum disagrees with initialized data and repeat count")
            checked += 1
    print(f"Verified {checked} read checksums, including warmups.")
    selected["source_csv"] = str(path.resolve())
    return data, selected, checked


def summarize(data):
    return data.groupby(CASE + ["access_repeats"], dropna=False).agg(
        samples=("access_time_us", "size"),
        total_median_us=("access_time_us", "median"),
        total_min_us=("access_time_us", "min"),
        total_max_us=("access_time_us", "max"),
        per_pass_median_us=("per_pass_us", "median"),
        payload_median_gb_s=("bandwidth_gb_s", "median"),
        payload_min_gb_s=("bandwidth_gb_s", "min"),
        payload_max_gb_s=("bandwidth_gb_s", "max"),
        timing_cv_percent=("access_time_us", lambda s: 100 * s.std() / s.mean()),
    ).reset_index()


def comparisons(summary):
    records, models = [], []
    for key, data in summary.groupby(CASE, dropna=False):
        data = data.sort_values("access_repeats")
        record = dict(zip(CASE, key))
        rates = dict(zip(data.access_repeats, data.payload_median_gb_s))
        for repeat, rate in rates.items():
            record[f"gb_s_{repeat}"] = rate
        pairs = list(zip(sorted(rates), sorted(rates)[1:]))
        if 50 in rates and 200 in rates and (50, 200) not in pairs:
            pairs.append((50, 200))
        for low, high in pairs:
            if low in rates and high in rates:
                record[f"gain_{high}_vs_{low}_percent"] = 100 * (rates[high] / rates[low] - 1)
        records.append(record)
        r = data.access_repeats.to_numpy(dtype=float)
        t = data.total_median_us.to_numpy(dtype=float)
        if len(r) >= 3:
            slope, intercept = np.polyfit(r, t, 1)
            prediction = intercept + slope * r
            variance = ((t - t.mean()) ** 2).sum()
            model = dict(zip(CASE, key))
            model.update(intercept_us=intercept, slope_us_per_pass=slope,
                         r_squared=1 - ((t - prediction) ** 2).sum() / variance if variance else np.nan,
                         estimated_passes_for_5pct_fixed_fraction=
                         19 * intercept / slope if intercept > 0 and slope > 0 else np.nan)
            models.append(model)
    return pd.DataFrame(records), pd.DataFrame(models)


def plot(summary, output, allocator):
    patterns = list(summary.access_pattern.unique())
    fig, axes = plt.subplots(1, len(patterns), figsize=(7 * len(patterns), 5),
                             squeeze=False, layout="constrained")
    for ax, pattern in zip(axes[0], patterns):
        subset = summary[summary.access_pattern == pattern]
        for (size, label), data in subset.groupby(["size_bytes", "size_label"], sort=True):
            data = data.sort_values("access_repeats")
            x = data.access_repeats.to_numpy()
            line, = ax.plot(x, data.payload_median_gb_s, marker="o", label=label)
            ax.fill_between(x, data.payload_min_gb_s.to_numpy(), data.payload_max_gb_s.to_numpy(),
                            color=line.get_color(), alpha=.12)
        ax.set_xscale("log")
        ax.set_yscale("log")
        repeats = sorted(subset.access_repeats.unique())
        ax.set_xticks(repeats, [str(r) for r in repeats])
        ax.set_xlabel("Access passes per timed kernel")
        ax.set_ylabel("Median payload throughput (GB/s)")
        ax.set_title(pattern.replace("_", " ").title())
        ax.grid(alpha=.2, which="major")
        ax.legend(title="Payload size")
    fig.suptitle(f"Read-repeat convergence: {allocator}\nMedians; shading shows observed min/max, not confidence intervals")
    fig.savefig(output / "repeat_convergence.png", dpi=160)
    fig.savefig(output / "repeat_convergence.pdf")
    plt.close(fig)


def write_report(summary, comparison, sources, output, checked_rows):
    counts = sorted(summary.access_repeats.unique())
    pairs = [(low, high) for low, high in zip(counts, counts[1:]) if low != 1]
    if 50 in counts and 200 in counts and (50, 200) not in pairs:
        pairs.append((50, 200))
    sample_counts = sorted(int(value) for value in summary.samples.unique())
    lines = ["# Read-repeat convergence", "", "Sources:", ""]
    lines.extend(f"- `{source}`" for source in sources)
    lines.extend(["",
             f"Successful non-warmup single-device reads; payload GB/s. Samples per group: {sample_counts}. "
             f"All {checked_rows} successful read checksums, including warmups, agree with the "
             "initialized payload and requested repeat count.", "",
             "![Convergence](repeat_convergence.png)", "",
             "| Pattern | Payload | " + " | ".join(f"{r} passes GB/s" for r in counts)
             + " | " + " | ".join(f"Gain {low}→{high}" for low, high in pairs) + " |",
             "|---|---|" + "---:|" * (len(counts) + len(pairs))])
    for _, row in comparison.iterrows():
        cells = [row.access_pattern, row.size_label]
        values = [row.get(f"gb_s_{r}", np.nan) for r in counts]
        cells += [f"{value:.2f}" if pd.notna(value) else "—" for value in values]
        gains = [row.get(f"gain_{high}_vs_{low}_percent", np.nan) for low, high in pairs]
        cells += [f"{value:+.2f}%" if pd.notna(value) else "—" for value in gains]
        lines.append("| " + " | ".join(cells) + " |")
    lines.extend(["", "## Convergence relative to the tested counts", "",
                  "The following uses a practical 5% tolerance. Being close to the largest "
                  "observed count is not proof of an asymptotic plateau. A rising final step "
                  "means more passes are needed to assess convergence.", ""])
    for key, group in summary.groupby(CASE):
        group = group.sort_values("access_repeats")
        last = group.iloc[-1]
        text = f"- {key[0]}, {key[3]}: "
        if len(group) < 2:
            lines.append(text + "only one count; cannot assess convergence.")
            continue
        previous = group.iloc[-2]
        gain = 100 * (last.payload_median_gb_s / previous.payload_median_gb_s - 1)
        text += f"{int(previous.access_repeats)}→{int(last.access_repeats)} changes throughput by {gain:+.2f}%. "
        if gain > 5:
            text += "Not converged under the 5% rule."
        elif gain < -5:
            text += "Large regression; investigate variability/order effects."
        else:
            candidates = group[(100 * (group.payload_median_gb_s / last.payload_median_gb_s - 1)).abs() <= 5]
            text += (f"The smallest tested count within 5% of the final median is "
                     f"{int(candidates.access_repeats.min())}; confirm if a stable plateau is required.")
        lines.append(text)
    lines.extend(["", "## Variability", ""])
    noisy = summary[summary.timing_cv_percent > 5]
    if noisy.empty:
        lines.append("All timing coefficients of variation are at most 5%.")
    else:
        for _, row in noisy.iterrows():
            lines.append(f"- {row.access_pattern}, {row.size_label}, {row.access_repeats} passes: "
                         f"timing CV {row.timing_cv_percent:.2f}%.")
    lines.extend(["", "## Diagnostic model and interpretation", "",
        "diagnostic_time_models.csv fits median total time as intercept + slope × passes. "
        "A positive intercept is consistent with fixed work being amortized. The illustrative "
        "5% fixed-fraction threshold is 19 × intercept / slope. This is an extrapolation, "
        "not a measurement of asymptotic bandwidth. Clocks, cache state, and execution behavior "
        "can change at higher counts. Negative intercepts have no physical interpretation; "
        "do not subtract fitted overhead from official results.", "",
        "Sequential payload footprint is size_bytes; shuffle additionally allocates an index "
        "array with half that size. Repeated-access rates can reflect cache reuse and can "
        "exceed physical DRAM bandwidth. Counters are needed to attribute traffic to a cache "
        "level or DRAM. Average time per pass is total kernel time divided by passes, not "
        "an independently timed steady-state pass.", "",
        "Plot shading is the observed sample range, not confidence intervals. Fixed case "
        "order and a single campaign do not rule out clock/thermal/order effects. "
        "Use targeted confirmation in another order where needed. Preserve raw CSVs, "
        "and do not carry small-buffer high repeat counts into 32 GiB without a runtime estimate.", ""])
    (output / "README.md").write_text("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, nargs="+",
                        help="One or more raw CSVs or containing directories")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--allocator", help="Analyze one allocator from a multi-allocator campaign")
    args = parser.parse_args()
    sources = [p / "spark_cuda_memory_bench.csv" if p.is_dir() else p for p in args.input]
    default_output = sources[0].parent / "repeat_analysis"
    if args.allocator is not None:
        default_output = default_output / args.allocator
    output = args.output_dir or default_output
    output.mkdir(parents=True, exist_ok=True)
    loaded = [load(source, args.allocator) for source in sources]
    raw = pd.concat([entry[0] for entry in loaded], ignore_index=True)
    data = pd.concat([entry[1] for entry in loaded], ignore_index=True)
    checked = sum(entry[2] for entry in loaded)
    for field in FIXED:
        if data[field].nunique(dropna=False) != 1:
            raise ValueError(f"Cannot combine different {field} settings")
    duplicate_groups = data.groupby(CASE + ["access_repeats"]).source_csv.nunique()
    if (duplicate_groups > 1).any():
        raise ValueError("Overlapping repeat configurations across campaigns; analyze separately")
    summary = summarize(data)
    comparison, models = comparisons(summary)
    for frame, name in [(summary, "sample_statistics.csv"),
                        (comparison, "throughput_comparison.csv"), (models, "diagnostic_time_models.csv")]:
        frame.to_csv(output / name, index=False)
    data.to_csv(output / "selected_samples.csv", index=False)
    plot(summary, output, data.allocator.iloc[0])
    write_report(summary, comparison, sources, output, checked)
    print(f"Analyzed {len(data)} measured rows in {len(summary)} groups; {len(raw)} raw rows.")
    print(output.resolve())
    print(comparison.to_string(index=False))


if __name__ == "__main__":
    main()
