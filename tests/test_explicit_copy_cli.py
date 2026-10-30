"""Small GPU checks for copy preparation, data preservation, and reporting."""

import csv
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


BENCH = Path(sys.argv.pop(1)).resolve()
MODES = {"cold", "pretouched", "pinned"}
BASE = ["--mode", "explicit_copy", "--size", "4KiB,1MiB",
        "--access-pattern", "sequential", "--warmup", "1", "--repetitions", "2"]


class ExplicitCopyCLI(unittest.TestCase):
    def run_bench(self, args):
        return subprocess.run([str(BENCH), *args], text=True, capture_output=True, timeout=90)

    def test_all_directions_and_modes(self):
        with tempfile.TemporaryDirectory(prefix="explicit-copy-") as root:
            output = Path(root) / "copies.csv"
            result = self.run_bench(BASE + ["--copy-direction", "all", "--output", str(output)])
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            with output.open() as stream:
                rows = list(csv.DictReader(stream))
            # Four directions, three buffer modes, two sizes, three repetitions.
            self.assertEqual(len(rows), 72)
            self.assertEqual({row["copy_buffer_mode"] for row in rows}, MODES)
            for row in rows:
                with self.subTest(mode=row["copy_buffer_mode"], pattern=row["access_pattern"],
                                  size=row["size_label"], repetition=row["repetition"]):
                    self.assertEqual(row["status"], "ok", row)
                    self.assertEqual(int(row["cpu_threads"]), 1)
                    self.assertEqual(row["touch_mode"],
                                     "cold" if row["copy_buffer_mode"] == "cold" else "warm")
                    self.assertGreater(float(row["initialization_time_us"]), 0)
                    self.assertGreater(float(row["bandwidth_gb_s"]), 0)
                    h2d, d2h = float(row["h2d_time_us"]), float(row["d2h_time_us"])
                    pattern = row["access_pattern"]
                    self.assertEqual(h2d > 0, pattern != "copy_d2h")
                    self.assertEqual(d2h > 0, pattern in {"copy_d2h", "copy_roundtrip"})
                    if pattern != "copy_h2d":
                        n = int(row["size_bytes"]) // 8
                        self.assertEqual(int(row["checksum"]), n * (n + 1) // 2)
                    if pattern == "copy_h2d_gpu_read":
                        self.assertEqual(row["access_time_us"], row["consumer_time_us"])
                        self.assertGreater(float(row["producer_time_us"]), 0)
                        self.assertGreaterEqual(float(row["end_to_end_time_us"]),
                                                h2d + float(row["consumer_time_us"]))
                    else:
                        duration = float(row["access_time_us"])
                        self.assertAlmostEqual(duration, h2d + d2h, places=5)
                        expected_bw = int(row["size_bytes"]) * (2 if pattern == "copy_roundtrip" else 1)
                        expected_bw /= duration * 1000
                        self.assertAlmostEqual(float(row["bandwidth_gb_s"]), expected_bw, delta=0.001)

    def test_twenty_thread_initialization(self):
        with tempfile.TemporaryDirectory(prefix="explicit-copy-threads-") as root:
            output = Path(root) / "copies.csv"
            result = self.run_bench(BASE + ["--copy-direction", "all", "--cpu-threads", "20",
                "--size", "64KiB", "--warmup", "0", "--repetitions", "1",
                "--output", str(output)])
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            with output.open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 12)
            for row in rows:
                self.assertEqual(row["status"], "ok", row)
                self.assertEqual(int(row["cpu_threads"]), 20)
                if row["access_pattern"] != "copy_h2d":
                    n = int(row["size_bytes"]) // 8
                    self.assertEqual(int(row["checksum"]), n * (n + 1) // 2)

    def test_selection_and_invalid_mode(self):
        with tempfile.TemporaryDirectory(prefix="explicit-copy-cli-") as root:
            output = Path(root) / "selection.csv"
            result = self.run_bench(BASE + ["--copy-direction", "h2d,d2h",
                "--copy-buffer-mode", "cold,pinned,cold", "--cpu-threads", "1,20",
                "--dry-run", "--output", str(output)])
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertIn("Generated experiment cases:    16", result.stdout)
            self.assertIn("cpu_threads=1,", result.stdout)
            self.assertIn("cpu_threads=20,", result.stdout)
            self.assertIn("copy_buffer_mode=cold", result.stdout)
            self.assertIn("copy_buffer_mode=pinned", result.stdout)
            self.assertNotIn("copy_buffer_mode=pretouched", result.stdout)
            self.assertFalse(output.exists())
            for value in ("unknown", "", "cold,unknown"):
                result = self.run_bench(BASE + ["--copy-buffer-mode", value,
                    "--dry-run", "--output", str(output)])
                self.assertNotEqual(result.returncode, 0)
                self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()
