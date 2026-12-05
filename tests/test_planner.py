"""Offload plans from mocked VRAM, RAM, and model sizes. No GPU required."""

from __future__ import annotations

import unittest

from fitvram.hardware import Machine
from fitvram.planner import (
    PlanOptions,
    context_ladder,
    default_vram_reserve_bytes,
    gpu_assignment,
    plan,
    ram_budget_bytes,
)
from fitvram.profile import LayerWeights, ModelProfile
from fitvram.sizes import GIB, MIB


def machine(
    vram_mib: int,
    ram_mib: int,
    *,
    gpus: int = 1,
    name: str | None = "Test GPU",
) -> Machine:
    return Machine(
        vram_total_bytes=vram_mib * MIB,
        vram_free_bytes=None,
        ram_total_bytes=ram_mib * MIB,
        ram_available_bytes=None,
        gpu_name=name,
        gpu_count=gpus,
    )


def profile(
    *,
    layers: list[tuple[int, int]],
    output: int = 0,
    input_bytes: int = 0,
    n_kv_heads: int = 2,
    head_dim: int = 64,
    n_heads: int = 8,
    ctx: int | None = None,
    experts: int = 0,
    experts_used: int = 0,
    sliding: int | None = None,
) -> ModelProfile:
    rows = [LayerWeights(dense_bytes=dense, expert_bytes=expert) for dense, expert in layers]
    return ModelProfile(
        name="fixture",
        architecture="llama",
        n_layers=len(rows),
        n_embd=n_heads * head_dim,
        n_heads=n_heads,
        n_kv_heads=n_kv_heads,
        head_dim=head_dim,
        layers=rows,
        context_length=ctx,
        sliding_window=sliding,
        expert_count=experts,
        expert_used_count=experts_used,
        input_dense_bytes=input_bytes,
        output_dense_bytes=output,
        source="test",
    )


def codes(result) -> set[str]:
    return {notice.code for notice in result.notices}


class AssignmentTests(unittest.TestCase):
    def test_matches_llama_cpp_slot_rules(self) -> None:
        # i_gpu_start = max(n_layer + 1 - n_gpu_layers, 0); one slot is the output.
        empty = gpu_assignment(32, 0)
        self.assertEqual(empty.n_repeating, 0)
        self.assertFalse(empty.output_on_gpu)

        output_only = gpu_assignment(32, 1)
        self.assertEqual(output_only.n_repeating, 0)
        self.assertTrue(output_only.output_on_gpu)

        ten = gpu_assignment(32, 10)
        self.assertEqual(ten.repeating, frozenset(range(23, 32)))
        self.assertTrue(ten.output_on_gpu)

        almost = gpu_assignment(32, 32)
        self.assertEqual(almost.repeating, frozenset(range(1, 32)))
        self.assertTrue(almost.output_on_gpu)

        full = gpu_assignment(32, 33)
        self.assertEqual(full.repeating, frozenset(range(32)))
        self.assertTrue(full.output_on_gpu)


class BudgetTests(unittest.TestCase):
    def test_vram_reserve_is_ten_percent_inside_the_clamp(self) -> None:
        pool = 8192 * MIB
        self.assertEqual(default_vram_reserve_bytes(pool), pool // 10)

    def test_vram_reserve_clamps_small_and_large_pools(self) -> None:
        self.assertEqual(default_vram_reserve_bytes(64 * GIB), 1536 * MIB)
        self.assertEqual(default_vram_reserve_bytes(2 * GIB), 512 * MIB)
        self.assertEqual(default_vram_reserve_bytes(600 * MIB), 300 * MIB)

    def test_ram_budget_keeps_at_least_one_gib_when_available_is_known(self) -> None:
        box = Machine(
            vram_total_bytes=GIB,
            vram_free_bytes=None,
            ram_total_bytes=32 * GIB,
            ram_available_bytes=10000 * MIB,
        )
        self.assertEqual(ram_budget_bytes(box, None), (10000 - 1024) * MIB)


class PlanTests(unittest.TestCase):
    def test_full_offload_keeps_embeddings_in_ram(self) -> None:
        model = profile(
            layers=[(1000 * MIB, 0), (1000 * MIB, 0)],
            output=100 * MIB,
            input_bytes=200 * MIB,
        )
        result = plan(
            model,
            machine(20000, 16000),
            PlanOptions(context=2048, vram_reserve_mib=0, ram_reserve_mib=0),
        )
        self.assertEqual(result.tier, "gpu")
        self.assertTrue(result.within_budget)
        self.assertEqual(result.n_gpu_layers_arg, "all")
        self.assertEqual(result.repeating_layers_on_gpu, 2)
        self.assertTrue(result.output_on_gpu)
        self.assertEqual(result.ram_weight_bytes, 200 * MIB)
        self.assertEqual(result.vram_weight_bytes, 2100 * MIB)
        self.assertEqual(result.weight_spill_bytes, 0)
        self.assertEqual(result.load_mode, "mmap")
        self.assertIn("input-on-cpu", codes(result))

    def test_partial_offload_when_the_rest_fits_in_ram(self) -> None:
        model = profile(layers=[(2000 * MIB, 0)] * 4, output=100 * MIB, input_bytes=100 * MIB)
        result = plan(
            model,
            machine(5000, 8000),
            PlanOptions(context=2048, vram_reserve_mib=0, ram_reserve_mib=0, batch_size=2048, ubatch_size=512),
        )
        self.assertEqual(result.tier, "vram+ram")
        self.assertEqual(result.n_gpu_layers, 3)
        self.assertEqual(result.n_gpu_layers_arg, "3")
        self.assertEqual(result.repeating_layers_on_gpu, 2)
        self.assertTrue(result.output_on_gpu)
        self.assertEqual(result.vram_weight_bytes, 4100 * MIB)
        self.assertEqual(result.ram_weight_bytes, 4100 * MIB)
        self.assertEqual(result.weight_spill_bytes, 0)
        self.assertNotIn("ssd-spill", codes(result))

    def test_dense_model_spills_the_remainder_to_ssd(self) -> None:
        model = profile(layers=[(3000 * MIB, 0)] * 4)
        result = plan(
            model,
            machine(4000, 4000),
            PlanOptions(context=2048, vram_reserve_mib=0, ram_reserve_mib=0),
        )
        self.assertEqual(result.tier, "vram+ram+ssd")
        self.assertEqual(result.n_gpu_layers, 2)
        self.assertEqual(result.repeating_layers_on_gpu, 1)
        self.assertEqual(result.ram_kv_bytes, 3 * MIB)
        self.assertEqual(
            result.weight_spill_bytes,
            9000 * MIB - (4000 * MIB - result.ram_kv_bytes),
        )
        self.assertEqual(result.load_mode, "mmap")
        self.assertFalse(result.cpu_moe)
        self.assertIn("ssd-spill", codes(result))

    def test_moe_prefers_cpu_experts_when_they_do_not_fit(self) -> None:
        model = profile(
            layers=[(100 * MIB, 800 * MIB)] * 32,
            output=200 * MIB,
            input_bytes=200 * MIB,
            experts=64,
            experts_used=8,
        )
        result = plan(
            model,
            machine(7 * 1024, 16 * 1024),
            PlanOptions(context=2048, vram_reserve_mib=0, ram_reserve_mib=0, moe_cache_mib=0),
        )
        self.assertTrue(result.cpu_moe)
        self.assertEqual(result.n_gpu_layers_arg, "all")
        self.assertEqual(result.tier, "vram+ram+ssd")
        self.assertEqual(result.vram_weight_bytes, 3400 * MIB)
        self.assertEqual(result.weight_spill_bytes, 9416 * MIB)
        self.assertEqual(result.active_weight_spill_bytes, 0)
        self.assertIn("cpu-moe", codes(result))

    def test_moe_stays_on_gpu_when_the_whole_model_fits(self) -> None:
        model = profile(
            layers=[(10 * MIB, 20 * MIB)] * 4,
            output=5 * MIB,
            input_bytes=5 * MIB,
            experts=8,
            experts_used=2,
        )
        result = plan(
            model,
            machine(20000, 20000),
            PlanOptions(context=512, vram_reserve_mib=0, ram_reserve_mib=0, moe_cache_mib=0),
        )
        self.assertFalse(result.cpu_moe)
        self.assertEqual(result.tier, "gpu")
        self.assertEqual(result.n_gpu_layers_arg, "all")
        self.assertGreater(result.vram_weight_bytes, result.ram_weight_bytes)

    def test_context_shrinks_until_kv_fits(self) -> None:
        model = profile(layers=[(1 * MIB, 0)] * 4, n_kv_heads=32, head_dim=128, n_heads=32)
        result = plan(
            model,
            machine(3 * 1024, 2 * 1024 + 16),
            PlanOptions(context=131072, vram_reserve_mib=0, ram_reserve_mib=0),
        )
        self.assertTrue(result.within_budget)
        self.assertEqual(result.context_length, 65536)
        self.assertEqual(result.repeating_layers_on_gpu, 2)
        self.assertEqual(result.weight_spill_bytes, 0)
        self.assertIn("context-shrunk", codes(result))
        self.assertEqual(result.tier, "vram+ram")

    def test_unfittable_when_kv_cannot_shrink_enough(self) -> None:
        model = profile(layers=[(1 * MIB, 0)] * 4, n_kv_heads=256, head_dim=128, n_heads=256)
        result = plan(
            model,
            machine(100, 100),
            PlanOptions(context=4096, vram_reserve_mib=0, ram_reserve_mib=0),
        )
        self.assertFalse(result.within_budget)
        self.assertEqual(result.tier, "unfittable")
        self.assertIn("unfittable", codes(result))

    def test_no_shrink_keeps_the_requested_context(self) -> None:
        model = profile(layers=[(1 * MIB, 0)] * 4, n_kv_heads=32, head_dim=128, n_heads=32)
        result = plan(
            model,
            machine(3 * 1024, 2 * 1024),
            PlanOptions(
                context=131072,
                vram_reserve_mib=0,
                ram_reserve_mib=0,
                allow_shrink_ctx=False,
            ),
        )
        self.assertFalse(result.within_budget)
        self.assertEqual(result.context_length, 131072)
        self.assertEqual(result.tier, "unfittable")

    def test_forced_ngl_over_budget_is_reported_and_not_launched(self) -> None:
        model = profile(layers=[(3000 * MIB, 0)] * 4)
        result = plan(
            model,
            machine(4000, 4000),
            PlanOptions(
                context=512,
                vram_reserve_mib=0,
                ram_reserve_mib=0,
                n_gpu_layers=99,
                allow_shrink_ctx=False,
            ),
        )
        self.assertEqual(result.tier, "over-budget")
        self.assertFalse(result.within_budget)
        self.assertEqual(result.n_gpu_layers_arg, "all")
        self.assertIn("vram-over-budget", codes(result))

    def test_mlock_when_cpu_weights_fit_and_skipped_when_they_do_not(self) -> None:
        fitting = profile(layers=[(2000 * MIB, 0)] * 4, output=100 * MIB, input_bytes=100 * MIB)
        locked = plan(
            fitting,
            machine(5000, 8000),
            PlanOptions(context=512, vram_reserve_mib=0, ram_reserve_mib=0, mlock=True),
        )
        self.assertEqual(locked.load_mode, "mmap+mlock")
        self.assertIn("windows-mlock", codes(locked))

        spilling = profile(layers=[(3000 * MIB, 0)] * 4)
        skipped = plan(
            spilling,
            machine(4000, 4000),
            PlanOptions(context=512, vram_reserve_mib=0, ram_reserve_mib=0, mlock=True),
        )
        self.assertEqual(skipped.load_mode, "mmap")
        self.assertIn("mlock-skipped", codes(skipped))

    def test_quantized_kv_marks_flash_attention(self) -> None:
        model = profile(layers=[(100 * MIB, 0)] * 2, input_bytes=10 * MIB)
        result = plan(
            model,
            machine(8000, 8000),
            PlanOptions(
                context=1024,
                vram_reserve_mib=0,
                ram_reserve_mib=0,
                cache_type_k="q8_0",
                cache_type_v="q8_0",
            ),
        )
        self.assertEqual(result.flash_attn, "on")
        self.assertLess(result.vram_kv_bytes, 2 * 1024 * (2 * 2 * 64 * 2))

    def test_model_context_cap(self) -> None:
        model = profile(layers=[(10 * MIB, 0)], input_bytes=1 * MIB, ctx=2048)
        result = plan(
            model,
            machine(8000, 8000),
            PlanOptions(context=8192, vram_reserve_mib=0, ram_reserve_mib=0),
        )
        self.assertEqual(result.context_length, 2048)
        self.assertIn("context-capped", codes(result))

    def test_sliding_window_is_noted_and_not_applied(self) -> None:
        model = profile(layers=[(10 * MIB, 0)], sliding=1024)
        result = plan(
            model,
            machine(8000, 8000),
            PlanOptions(context=4096, vram_reserve_mib=0, ram_reserve_mib=0),
        )
        self.assertEqual(result.context_length, 4096)
        self.assertIn("sliding-window", codes(result))

    def test_zero_vram_keeps_weights_in_ram(self) -> None:
        model = profile(layers=[(100 * MIB, 0)] * 2, input_bytes=10 * MIB)
        result = plan(
            model,
            machine(0, 8000, gpus=0, name=None),
            PlanOptions(context=512, vram_reserve_mib=0, ram_reserve_mib=0),
        )
        self.assertEqual(result.n_gpu_layers, 0)
        self.assertEqual(result.tier, "ram")
        self.assertEqual(result.vram_weight_bytes, 0)

    def test_context_ladder_preserves_order(self) -> None:
        self.assertEqual(context_ladder(3000, True), [3000, 2048, 1024, 512])
        self.assertEqual(context_ladder(3000, False), [3000])


if __name__ == "__main__":
    unittest.main()
