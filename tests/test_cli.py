"""CLI dry-runs. Hardware numbers are flags, not a local GPU."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import unittest
from pathlib import Path

from fitvram.cli import main

REPO = Path(__file__).resolve().parents[1]


class CliTests(unittest.TestCase):
    def test_synthetic_plan_json(self) -> None:
        completed = subprocess.run(
            [
                sys.executable,
                "-m",
                "fitvram",
                "plan",
                "--vram-mib",
                "8192",
                "--vram-reserve-mib",
                "1024",
                "--ram-mib",
                "32768",
                "--ram-reserve-mib",
                "8192",
                "--model-gib",
                "20",
                "--layers",
                "40",
                "--embd",
                "5120",
                "--heads",
                "40",
                "--kv-heads",
                "8",
                "--ctx",
                "4096",
                "--no-moe-cache",
                "--json",
            ],
            cwd=REPO,
            env={**os.environ, "PYTHONPATH": str(REPO / "src")},
            check=False,
            capture_output=True,
            text=True,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        payload = json.loads(completed.stdout)
        self.assertIn(payload["tier"], {"vram+ram", "vram+ram+ssd", "gpu"})
        self.assertEqual(payload["n_layers"], 40)
        self.assertIn("--fit", payload["llama_args"])
        self.assertEqual(payload["llama_args"][payload["llama_args"].index("--fit") + 1], "off")
        self.assertIn("--load-mode", payload["llama_args"])
        self.assertGreater(payload["vram_weight_bytes"], 0)
        self.assertLess(payload["n_gpu_layers"], 40 + 1)

    def test_missing_model_file(self) -> None:
        code = main(["plan", "--model", "Z:\\no-such-model.gguf", "--vram-mib", "8192", "--ram-mib", "16384"])
        self.assertEqual(code, 1)

    def test_run_rejects_synthetic_size(self) -> None:
        code = main(
            [
                "run",
                "--dry-run",
                "--vram-mib",
                "8192",
                "--ram-mib",
                "16384",
                "--model-gib",
                "1",
                "--layers",
                "4",
                "--embd",
                "256",
                "--heads",
                "4",
            ]
        )
        self.assertEqual(code, 1)

    def test_help(self) -> None:
        completed = subprocess.run(
            [sys.executable, "-m", "fitvram", "--help"],
            cwd=REPO,
            env={**os.environ, "PYTHONPATH": str(REPO / "src")},
            check=False,
            capture_output=True,
            text=True,
        )
        self.assertEqual(completed.returncode, 0)
        self.assertIn("detect", completed.stdout)
        self.assertIn("plan", completed.stdout)
        self.assertIn("run", completed.stdout)


if __name__ == "__main__":
    unittest.main()
