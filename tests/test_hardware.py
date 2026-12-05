"""Parsers for nvidia-smi and /proc/meminfo. Nothing here opens a GPU."""

from __future__ import annotations

import unittest

from fitvram.errors import FitVramError
from fitvram.hardware import (
    detect_ram,
    parse_cuda_version,
    parse_meminfo,
    parse_nvidia_smi_csv,
)
from fitvram.sizes import MIB


class HardwareParserTests(unittest.TestCase):
    def test_csv_picks_numbers_and_quoted_commas(self) -> None:
        text = (
            "NVIDIA GeForce RTX 4060 Laptop GPU, 8188, 7012, 566.14\n"
            '"NVIDIA, odd name", 12288, 11000, 560.00\n'
        )
        gpus = parse_nvidia_smi_csv(text)
        self.assertEqual(len(gpus), 2)
        self.assertEqual(gpus[0].vram_total_bytes, 8188 * MIB)
        self.assertEqual(gpus[0].vram_free_bytes, 7012 * MIB)
        self.assertEqual(gpus[0].driver_version, "566.14")
        self.assertEqual(gpus[1].name, "NVIDIA, odd name")
        self.assertEqual(gpus[1].vram_free_bytes, 11000 * MIB)

    def test_free_memory_is_clamped_to_total(self) -> None:
        gpus = parse_nvidia_smi_csv("GPU, 1024, 4096, 1\n")
        self.assertEqual(gpus[0].vram_free_bytes, 1024 * MIB)

    def test_empty_and_broken_rows(self) -> None:
        self.assertEqual(parse_nvidia_smi_csv("\n"), [])
        with self.assertRaises(FitVramError):
            parse_nvidia_smi_csv("only-a-name\n")

    def test_cuda_version_from_the_banner(self) -> None:
        banner = (
            "| NVIDIA-SMI 566.03    Driver Version: 566.03    CUDA Version: 12.7     |\n"
        )
        self.assertEqual(parse_cuda_version(banner), "12.7")
        self.assertIsNone(parse_cuda_version("no banner"))

    def test_meminfo_uses_kibibytes(self) -> None:
        text = "MemTotal:       32768000 kB\nMemFree:     1000 kB\nMemAvailable:   16000000 kB\n"
        total, available = parse_meminfo(text)
        self.assertEqual(total, 32768000 * 1024)
        self.assertEqual(available, 16000000 * 1024)

    def test_this_environment_can_read_ram_without_a_gpu(self) -> None:
        total, available = detect_ram()
        self.assertGreater(total, 0)
        self.assertGreater(available, 0)
        self.assertLessEqual(available, total)


if __name__ == "__main__":
    unittest.main()
