"""Small GPU/CLI integration checks; no large campaign is launched."""

import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


BENCH = Path(sys.argv.pop(1)).resolve()
BASE = ["--mode", "single_device", "--device", "gpu", "--allocator", "all",
        "--access-pattern", "random", "--access-op", "read,write",
        "--random-kernel", "pointer_chase", "--pointer-chase-chains", "32",
        "--size", "16MiB", "--touch", "warm", "--managed-policy", "no_prefetch",
        "--warmup", "0", "--repetitions", "1"]


class PointerChaseCLI(unittest.TestCase):
    def run_bench(self, args):
        return subprocess.run([str(BENCH), *args], text=True, capture_output=True, timeout=90)

    def test_host_mappings(self):
        with tempfile.TemporaryDirectory(prefix="host-mapping-cli-") as root:
            for layout in ("global", "chunked_serial"):
                output = Path(root) / f"{layout}.csv"
                result = self.run_bench(BASE + ["--allocator", "mmap_small,mmap_thp,cudaMalloc",
                    "--pointer-chase-layout", layout, "--pointer-chase-chunk-size", "4MiB",
                    "--output", str(output)])
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                with output.open() as stream:
                    rows = list(csv.DictReader(stream))
                details = [json.loads(line) for line in Path(str(output) + ".pointer_chase.jsonl").read_text().splitlines()]
                self.assertEqual(len(rows), 6)
                self.assertEqual(len(details), len(rows))
                for index, (row, detail) in enumerate(zip(rows, details), 1):
                    self.assertEqual(row["status"], "ok", row)
                    self.assertEqual(detail["csv_row"], index)
                    n = int(row["size_bytes"]) // 8
                    self.assertEqual(int(row["checksum"]), n * (n + 1) // 2)
                    if row["allocator"] == "cudaMalloc":
                        self.assertNotIn("host_mapping", detail)
                        continue
                    mapping = detail["host_mapping"]
                    for snapshot in (mapping["before"], mapping["after"]):
                        self.assertIn(snapshot["classification"],
                                      ("verified_small", "verified_huge", "mixed", "unavailable"))
                        if snapshot["classification"] == "verified_huge":
                            self.assertEqual(snapshot["anon_huge_bytes"], int(row["size_bytes"]))
                        if snapshot["classification"] == "verified_small":
                            self.assertEqual(snapshot["anon_huge_bytes"], 0)
                            self.assertIn("nh", snapshot["vm_flags"].split())
                    if row["allocator"] == "mmap_small":
                        self.assertEqual(mapping["requested_policy"], "no_hugepage")
                    else:
                        self.assertEqual(mapping["requested_policy"], "hugepage")

    def test_invalid_host_mapping_options(self):
        invalid = [["--device", "cpu"], ["--mode", "producer_consumer"],
                   ["--random-kernel", "shuffle"], ["--access-pattern", "sequential"],
                   ["--touch", "cold"], ["--managed-policy", "prefetch_to_gpu"],
                   ["--size", "3MiB"]]
        with tempfile.TemporaryDirectory(prefix="host-mapping-invalid-") as root:
            output = Path(root) / "invalid.csv"
            for options in invalid:
                with self.subTest(options=options):
                    result = self.run_bench(BASE + ["--allocator", "mmap_small", *options,
                        "--dry-run", "--output", str(output)])
                    self.assertNotEqual(result.returncode, 0)
                    self.assertFalse(output.exists())

    def test_layouts_all_allocators(self):
        header = None
        with tempfile.TemporaryDirectory(prefix="pointer-chase-cli-") as root:
            for layout in ("global", "chunked_concurrent", "chunked_serial"):
                output = Path(root) / f"{layout}.csv"
                sidecar = Path(str(output) + ".pointer_chase.jsonl")
                options = ["--pointer-chase-layout", layout,
                           "--pointer-chase-chunk-size", "4MiB", "--output", str(output)]
                if layout == "global":
                    options += ["--pointer-chase-info-output", str(sidecar)]
                result = self.run_bench(BASE + options)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                with output.open() as stream:
                    reader = csv.DictReader(stream)
                    if header is None:
                        header = reader.fieldnames
                    self.assertEqual(reader.fieldnames, header)
                    self.assertNotIn("pointer_chase_layout", reader.fieldnames)
                    rows = list(reader)
                info = [json.loads(line) for line in sidecar.read_text().splitlines()]
                self.assertEqual(len(rows), 10)
                self.assertEqual(len(info), len(rows))
                for number, (row, detail) in enumerate(zip(rows, info), 1):
                    n = int(row["size_bytes"]) // 8
                    self.assertEqual(row["status"], "ok", row)
                    self.assertEqual(int(row["checksum"]), n * (n + 1) // 2)
                    self.assertGreater(float(row["bandwidth_gb_s"]), 0)
                    self.assertEqual(detail["csv_row"], number)
                    self.assertEqual(detail["allocator"], row["allocator"])
                    self.assertEqual(detail["access_pattern"], row["access_pattern"])
                    self.assertEqual(detail["layout"], layout)
                    self.assertEqual(detail["worker_chains_per_launch"], 32)
                    self.assertEqual(detail["total_graph_chains"], 128 if layout == "chunked_serial" else 32)
                    self.assertEqual(detail["launch_count"], 4 if layout == "chunked_serial" else 1)
                    self.assertGreater(detail["kernel_intervals_sum_us"], 0)
                    self.assertLessEqual(detail["kernel_intervals_sum_us"], float(row["access_time_us"]) + 1)

    def test_invalid_options(self):
        invalid = [
            ["--pointer-chase-layout", "unknown"],
            ["--pointer-chase-layout", "chunked_serial", "--pointer-chase-chains", "auto"],
            ["--pointer-chase-layout", "chunked_serial", "--device", "cpu"],
            ["--pointer-chase-layout", "chunked_serial", "--mode", "producer_consumer"],
            ["--pointer-chase-layout", "chunked_serial", "--random-kernel", "shuffle"],
            ["--pointer-chase-layout", "chunked_serial", "--pointer-chase-chunk-size", "3MiB"],
            ["--pointer-chase-layout", "chunked_concurrent", "--pointer-chase-chunk-size", "4MiB",
             "--pointer-chase-chains", "3"],
            ["--pointer-chase-chains", "1000000"],
            ["--pointer-chase-chains", "-1"],
        ]
        for options in invalid:
            with self.subTest(options=options):
                result = self.run_bench(BASE + options + ["--dry-run"])
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("Fatal error:", result.stderr)

    def test_large_dry_run(self):
        result = self.run_bench(BASE + ["--size", "32GiB", "--pointer-chase-layout", "chunked_serial",
            "--pointer-chase-chunk-size", "64MiB", "--pointer-chase-chains", "98304", "--dry-run"])
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("pointer_chase_layout=chunked_serial", result.stdout)

    def test_legacy_paths(self):
        cases = [
            ["--mode", "single_device", "--device", "cpu", "--allocator", "malloc",
             "--random-kernel", "pointer_chase", "--access-pattern", "random", "--access-op", "read,write"],
            ["--mode", "single_device", "--device", "gpu", "--allocator", "cudaMalloc",
             "--random-kernel", "shuffle", "--access-pattern", "sequential,random", "--access-op", "read,write"],
            ["--mode", "producer_consumer", "--allocator", "cudaMallocManaged",
             "--random-kernel", "pointer_chase", "--access-pattern", "random"],
            ["--mode", "explicit_copy", "--copy-direction", "h2d_gpu_read",
             "--random-kernel", "pointer_chase", "--access-pattern", "random"],
        ]
        with tempfile.TemporaryDirectory(prefix="pointer-chase-legacy-") as root:
            for i, case in enumerate(cases):
                output = Path(root) / f"{i}.csv"
                result = self.run_bench(case + ["--size", "64KiB", "--touch", "warm",
                    "--managed-policy", "no_prefetch", "--warmup", "0", "--repetitions", "1",
                    "--output", str(output)])
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                with output.open() as stream:
                    rows = list(csv.DictReader(stream))
                self.assertTrue(rows)
                for row in rows:
                    self.assertEqual(row["status"], "ok", row)
                    n = int(row["size_bytes"]) // 8
                    self.assertEqual(int(row["checksum"]), n * (n + 1) // 2)


if __name__ == "__main__":
    unittest.main()
