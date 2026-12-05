"""llama.cpp argv built from a plan."""

from __future__ import annotations

import unittest

from fitvram.command import build_args, format_command, quote_powershell
from fitvram.hardware import Machine
from fitvram.planner import PlanOptions, plan
from fitvram.profile import LayerWeights, ModelProfile
from fitvram.sizes import MIB


def _plan(**option_kwargs):
    model = ModelProfile(
        name="m",
        architecture="llama",
        n_layers=2,
        n_embd=64,
        n_heads=4,
        n_kv_heads=2,
        head_dim=16,
        layers=[LayerWeights(100 * MIB), LayerWeights(100 * MIB)],
        input_dense_bytes=10 * MIB,
        output_dense_bytes=10 * MIB,
    )
    box = Machine(
        vram_total_bytes=20000 * MIB,
        vram_free_bytes=None,
        ram_total_bytes=20000 * MIB,
        ram_available_bytes=None,
        gpu_count=1,
    )
    options = PlanOptions(context=1024, vram_reserve_mib=1024, ram_reserve_mib=1024, **option_kwargs)
    return plan(model, box, options)


class CommandTests(unittest.TestCase):
    def test_explicit_plan_disables_upstream_fit(self) -> None:
        result = _plan()
        args = build_args(result, r"D:\models\demo.gguf")
        self.assertEqual(args[args.index("-ngl") + 1], "all")
        self.assertEqual(args[args.index("--load-mode") + 1], "mmap")
        self.assertEqual(args[args.index("--fit") + 1], "off")
        self.assertEqual(args[args.index("-m") + 1], r"D:\models\demo.gguf")
        self.assertNotIn("--cpu-moe", args)

    def test_upstream_fit_and_server_flags(self) -> None:
        result = _plan(upstream_fit=True)
        args = build_args(result, "model.gguf", server=True, port=9000)
        self.assertEqual(args[args.index("-ngl") + 1], "auto")
        self.assertEqual(args[args.index("--fit") + 1], "on")
        self.assertIn("--fit-target", args)
        self.assertEqual(args[args.index("--host") + 1], "127.0.0.1")
        self.assertEqual(args[args.index("--port") + 1], "9000")

    def test_quantized_kv_and_parallel(self) -> None:
        result = _plan(cache_type_k="q4_0", cache_type_v="q4_0", parallel=2)
        args = build_args(result, "model.gguf")
        self.assertEqual(args[args.index("-fa") + 1], "on")
        self.assertEqual(args[args.index("-np") + 1], "2")
        self.assertEqual(args[args.index("-ctk") + 1], "q4_0")

    def test_powershell_quoting(self) -> None:
        self.assertEqual(quote_powershell(r"D:\models\ok.gguf"), r"D:\models\ok.gguf")
        self.assertEqual(quote_powershell(r"D:\models\my model.gguf"), r"'D:\models\my model.gguf'")
        line = format_command("llama-cli.exe", ["-m", r"D:\models\my model.gguf", "-ngl", "all"])
        self.assertIn("'D:\\models\\my model.gguf'", line)
        self.assertTrue(line.startswith("llama-cli.exe "))


if __name__ == "__main__":
    unittest.main()
