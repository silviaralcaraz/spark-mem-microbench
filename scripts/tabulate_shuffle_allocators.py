#!/usr/bin/env python3
"""Tabulate all-allocator GPU shuffle reads from the July 20 repeat sweep.

This legacy campaign predates random_kernel labels. Its recorded Git revision
665c91eea90c324b8d0302a1b0baee9b17f719e3 uses shuffled indices for random reads.
Metadata also records source modifications, so the revision is not a binary hash.
Raw files are never modified.
"""

import csv
from collections import defaultdict
from pathlib import Path
from statistics import median


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "results/07-2026/20260720-163752-cache_repeats_gpu/spark_cuda_memory_bench.csv"
OUTPUT = ROOT / "doc/shuffle_repeat_comparison"
ALLOCATORS = ["cudaMalloc", "cudaMallocManaged", "malloc", "cudaHostAlloc",
              "mallocPlusCudaHostRegistered"]


def main():
    groups = defaultdict(list)
    labels = {}
    with SOURCE.open(newline="") as stream:
        for row in csv.DictReader(stream):
            if not (row["experiment_mode"] == "single_device"
                    and row["access_device"].lower() == "gpu"
                    and row["access_pattern"] == "random_read"
                    and row.get("random_kernel", "shuffle") == "shuffle"
                    and row["touch_mode"] == "warm"
                    and row["managed_policy"] == "no_prefetch"
                    and row["warmup"].lower() == "false"
                    and row["status"] == "ok"
                    and row["random_seed"] == "12345"
                    and row["access_repeats"] in ("1", "50")):
                continue
            size, repeat = int(row["size_bytes"]), int(row["access_repeats"])
            groups[size, row["allocator"], repeat].append(float(row["bandwidth_gb_s"]))
            labels[size] = row["size_label"]
    if not groups:
        raise ValueError("No selected measurements")
    records = []
    for size in sorted(labels):
        record = {"size_bytes": size, "size_label": labels[size]}
        for allocator in ALLOCATORS:
            for repeat in (1, 50):
                samples = groups[size, allocator, repeat]
                if len(samples) != 5:
                    raise ValueError(f"Expected five samples: {size}, {allocator}, {repeat}")
                record[f"{allocator}_{repeat}_gb_s"] = median(samples)
        records.append(record)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with (OUTPUT / "all_allocators_july20.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    lines = ["# All allocators: GPU random shuffle reads", "",
             "July 20, 2026 campaign; both repeat counts measured in the same campaign. "
             "Warm, no prefetch, seed 12345; median of five measurements per cell. "
             "Each cell is **1 repeat / 50 repeats**, in payload GB/s.", "",
             "This legacy CSV predates the random_kernel column. Its recorded revision "
             "665c91eea90c324b8d0302a1b0baee9b17f719e3 uses a deterministic shuffled "
             "permutation for random reads. Source modifications are recorded in metadata. "
             "These numbers are from a different campaign than the September comparison.", "",
             "| Payload | " + " | ".join(ALLOCATORS) + " |",
             "|---|" + "---:|" * len(ALLOCATORS)]
    for record in records:
        cells = [f"{record[a + '_1_gb_s']:.2f} / {record[a + '_50_gb_s']:.2f}" for a in ALLOCATORS]
        lines.append("| " + record["size_label"] + " | " + " | ".join(cells) + " |")
    lines.extend(["", f"Source: `{SOURCE.relative_to(ROOT)}`", "",
                  "Regenerate: `python3 scripts/tabulate_shuffle_allocators.py`", ""])
    (OUTPUT / "all_allocators_july20.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
