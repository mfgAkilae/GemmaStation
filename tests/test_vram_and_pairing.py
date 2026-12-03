"""Unit tests for the VRAM model, the drafter trade-off and QAT-aware drafter pairing."""

from __future__ import annotations

import tests.isolation  # noqa: F401  first of all: no test may reach the real agent configs
import hashlib
import json
import struct
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from gemma_station import config, gguf_meta, gpu, provision

GIB = 1024 ** 3
RTX_5090 = {"name": "NVIDIA GeForce RTX 5090", "vendor": "nvidia", "mem_total": 32607}
RTX_3080_TI = {"name": "NVIDIA GeForce RTX 3080 Ti", "vendor": "nvidia", "mem_total": 12288}


def _gguf_string(text: str) -> bytes:
    raw = text.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _write_gguf(path: Path, pairs: list[tuple[str, int, bytes]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    buf = bytearray(b"GGUF")
    buf += struct.pack("<IQQ", 3, 0, len(pairs))
    for key, vtype, payload in pairs:
        buf += _gguf_string(key) + struct.pack("<I", vtype) + payload
    path.write_bytes(bytes(buf))
    return path


def _write_mtp_head(path: Path, width: int = 5376) -> Path:
    return _write_gguf(path, [
        ("general.architecture", 8, _gguf_string("gemma4-assistant")),
        ("gemma4-assistant.embedding_length", 4, struct.pack("<I", width)),
        ("gemma4-assistant.embedding_length_out", 4, struct.pack("<I", width)),
        ("gemma4-assistant.nextn_predict_layers", 4, struct.pack("<I", 4)),
    ])


class TestVramModel(unittest.TestCase):
    def test_bytes_per_token_match_the_llama_server_allocations(self) -> None:
        g31 = gguf_meta.KNOWN_GEOMETRIES["31b"]
        # 10 global layers x 4 KV heads x 512 = 20,480 elements. NVFP4 stores 0.5625 bytes per element
        # for keys and values; llama.cpp adds 8,192 bytes of F16 scratch and a 1,024-byte mask per token.
        self.assertEqual(config.kv_bytes_per_token(g31, "nvfp4", "nvfp4"), 23040 + 8192 + 1024)
        # F16 needs no scratch.
        self.assertEqual(config.kv_bytes_per_token(g31, "f16", "f16"), 81920 + 1024)
        g26 = gguf_meta.KNOWN_GEOMETRIES["26b-a4b"]
        self.assertLess(config.kv_bytes_per_token(g26, "f8_e4m3", "f8_e4m3"), config.kv_bytes_per_token(g31, "nvfp4", "nvfp4") // 2)

    def test_drafter_cost_per_token(self) -> None:
        g31 = gguf_meta.KNOWN_GEOMETRIES["31b"]
        # An MTP head reads the target's KV cache: F16 scratch for one layer (4 x 512 x 2 bytes, K and V)
        # plus its own mask. Measured 9,285 bytes per token on the 31B and 3,072 on the 12B.
        self.assertEqual(config.drafter_bytes_per_token(g31, "nvfp4", "nvfp4", "draft-mtp"), 8192 + 1024)
        self.assertEqual(config.drafter_bytes_per_token(g31, "f16", "f16", "ngram-mod,draft-mtp"), 1024)
        g12 = gguf_meta.KNOWN_GEOMETRIES["12b"]
        self.assertEqual(config.drafter_bytes_per_token(g12, "q8_0", "q4_0", "draft-mtp"), 3072)
        self.assertEqual(config.drafter_bytes_per_token(g31, "nvfp4", "nvfp4", "draft-dflash"), config.DFLASH_BYTES_PER_TOKEN)
        self.assertEqual(config.drafter_bytes_per_token(g31, "nvfp4", "nvfp4", "ngram-mod"), 0)
        self.assertEqual(config.drafter_bytes_per_token(g31, "nvfp4", "nvfp4", ""), 0)

    def test_estimate_matches_measured_31b_runs(self) -> None:
        # Measured on an RTX 5090 with llama.cpp b12910 (docs/VRAM.md): Artemis 31B v1.2 Q5_K_S.
        weights = config.ARTIFACTS["target_artemis_v12_q5_k_s"]["bytes"]
        head = config.ARTIFACTS["mtp_artemis_v12_q8"]["bytes"]
        g31 = gguf_meta.KNOWN_GEOMETRIES["31b"]
        measured = [
            (8192, "nvfp4", "nvfp4", 0, 22196),
            (32768, "nvfp4", "nvfp4", 0, 22947),
            (131072, "nvfp4", "nvfp4", 0, 25982),
            (65536, "q8_0", "q4_0", 0, 24743),
            (32768, "f16", "f16", 0, 25446),
            (8192, "nvfp4", "nvfp4", head, 22830),
            (32768, "nvfp4", "nvfp4", head, 23794),
            (131072, "nvfp4", "nvfp4", head, 27698),
            (65536, "q8_0", "q4_0", head, 25907),
        ]
        for ctx, kv_k, kv_v, drafter, real_mib in measured:
            est = config.estimate_vram_gib(
                weights, g31, ctx, kv_k, kv_v, drafter_bytes=drafter, drafter_type="draft-mtp" if drafter else "",
                card_total_mib=RTX_5090["mem_total"],
            ) * 1024
            self.assertLess(abs(est - real_mib), 100, (ctx, kv_k, kv_v, drafter, round(est), real_mib))

    def test_estimate_matches_what_the_station_started(self) -> None:
        # Three starts through Gemma Station 0.2.0 with Auto context and Auto KV (docs/VRAM.md): the context
        # and KV pair the plan chose, and the VRAM llama-server then used.
        g31 = gguf_meta.KNOWN_GEOMETRIES["31b"]
        g12 = gguf_meta.KNOWN_GEOMETRIES["12b"]
        moe = gguf_meta.KNOWN_GEOMETRIES["26b-a4b"]
        head = config.ARTIFACTS["mtp_artemis_v12_q8"]["bytes"]
        self.assertEqual(config.default_batch_sizes(None, moe), (4096, 1024))
        self.assertEqual(config.default_batch_sizes(None, g12), (2048, 512))
        self.assertEqual(config.default_batch_sizes({"batch_size": 4096, "ubatch_size": 1024}, g31), (4096, 1024))
        started = [
            # 26B-A4B QAT Q4_0, local file, micro-batch 1,024, RTX 5090
            (moe, 14_439_363_264, 262144, "f16", "f16", 0, 1024, RTX_5090, 20582),
            # Artemis 31B v1.2 Q5_K_S with its MTP head, RTX 5090
            (g31, config.ARTIFACTS["target_artemis_v12_q5_k_s"]["bytes"], 139264, "nvfp4", "nvfp4", head, 512, RTX_5090, 27990),
            # Gemma 4 12B Q4_K_M, local file, RTX 3080 Ti
            (g12, 7_381_384_864, 131072, "f16", "f16", 0, 512, RTX_3080_TI, 10066),
        ]
        for geom, weights, ctx, kv_k, kv_v, drafter, ubatch, card, real_mib in started:
            est = config.estimate_vram_gib(
                weights, geom, ctx, kv_k, kv_v, drafter_bytes=drafter, drafter_type="draft-mtp" if drafter else "",
                ubatch_size=ubatch, card_total_mib=card["mem_total"],
            ) * 1024
            self.assertLess(abs(est - real_mib), 100, (geom.family, ctx, kv_k, round(est), real_mib))

    def test_runtime_grows_with_the_card(self) -> None:
        # Measured without a drafter: Gemma 4 12B Q4_K_M, 32K context, on both cards.
        g12 = gguf_meta.KNOWN_GEOMETRIES["12b"]
        weights = 7_380_000_000
        small = config.estimate_vram_gib(weights, g12, 32768, "q8_0", "q4_0", card_total_mib=RTX_3080_TI["mem_total"])
        large = config.estimate_vram_gib(weights, g12, 32768, "q8_0", "q4_0", card_total_mib=RTX_5090["mem_total"])
        self.assertAlmostEqual((large - small) * 1024, 280, delta=40)
        unknown = config.estimate_vram_gib(weights, g12, 32768, "q8_0", "q4_0")
        self.assertGreaterEqual(unknown, large - 0.02)

    def test_estimate_grows_with_context_slots_and_vision(self) -> None:
        g31 = gguf_meta.KNOWN_GEOMETRIES["31b"]
        base = config.estimate_vram_gib(18 * GIB, g31, 32768, "nvfp4", "nvfp4")
        self.assertGreater(config.estimate_vram_gib(18 * GIB, g31, 65536, "nvfp4", "nvfp4"), base)
        self.assertGreater(config.estimate_vram_gib(18 * GIB, g31, 32768, "nvfp4", "nvfp4", slots=2), base)
        self.assertGreater(
            config.estimate_vram_gib(18 * GIB, g31, 32768, "nvfp4", "nvfp4", mmproj_bytes=GIB, vision=True), base + 1.0
        )

    def test_e4b_embedding_table_stays_in_system_ram(self) -> None:
        e4b = gguf_meta.KNOWN_GEOMETRIES["e4b"]
        weights = config.ARTIFACTS["target_e4b_q8_0"]["bytes"]
        self.assertGreater(e4b.cpu_only_bytes, 2 * GIB)
        self.assertLess(config.fixed_vram_gib(weights, e4b), weights / GIB - 2.0)

    def test_fit_reserves_vram_for_the_drafter(self) -> None:
        free = 30500
        with_drafter = config.fit_context(free, "sprinkle-vanilla-q6k-32g", spec_enabled=True, card=RTX_5090)
        without = config.fit_context(free, "sprinkle-vanilla-q6k-32g", spec_enabled=False, card=RTX_5090)
        assert with_drafter is not None and without is not None
        self.assertLess(with_drafter["context"], without["context"])
        self.assertGreaterEqual(with_drafter["context"], 65536)
        # The plan must hold: the estimate for the fitted context stays inside the free VRAM.
        self.assertLessEqual(with_drafter["needed_gib"] * 1024, free + 1)

    def test_presets_fit_the_cards_they_are_sized_for(self) -> None:
        fit_art = config.fit_context(30500, "artemis-v1.2-q5ks-32g", spec_enabled=True, card=RTX_5090)
        assert fit_art is not None
        self.assertGreaterEqual(fit_art["context"], 131072)
        fit_12b = config.fit_context(11600, "gemma4-12b-q4xl-12g", spec_enabled=True, card=RTX_3080_TI)
        assert fit_12b is not None
        self.assertGreaterEqual(fit_12b["context"], 131072)
        self.assertNotIn("nvfp4", (fit_12b["kv_k"], fit_12b["kv_v"]))

    def test_nvfp4_is_swapped_for_q4_on_cards_without_fp4(self) -> None:
        self.assertEqual(config.kv_for_card("nvfp4", "nvfp4", RTX_5090), ("nvfp4", "nvfp4"))
        self.assertEqual(config.kv_for_card("nvfp4", "nvfp4", RTX_3080_TI), ("q4_0", "q4_0"))
        self.assertEqual(config.kv_for_card("q8_0", "nvfp4", RTX_3080_TI), ("q8_0", "q4_0"))
        self.assertEqual(config.kv_for_card("nvfp4", "nvfp4", None), ("nvfp4", "nvfp4"))


class TestAutoKv(unittest.TestCase):
    MOE = "gemma4-26b-a4b-q4xl-24g"     # 15.8 GiB of weights, small KV cache
    DENSE = "gemma4-31b-q4xl-32g"       # 17.5 GiB of weights

    def test_steps_run_from_the_most_precise_format_down(self) -> None:
        self.assertEqual(config.kv_steps("f16", "f16"), [("q8_0", "q8_0"), ("q8_0", "q4_0"), ("q4_0", "q4_0")])
        self.assertEqual(config.kv_steps("q8_0", "nvfp4"), [("nvfp4", "nvfp4")])
        self.assertEqual(config.kv_steps("q8_0", "q4_0"), [("q4_0", "q4_0")])
        self.assertEqual(config.kv_steps("nvfp4", "nvfp4"), [])
        self.assertEqual(config.kv_steps("q4_0", "q4_0"), [])

    def test_auto_never_picks_fp8(self) -> None:
        # FP8 KV breaks the MTP drafter on RTX 50 cards (docs/BENCHMARKS.md).
        for pid, preset in config.PRESETS.items():
            self.assertNotIn("f8_e4m3", (preset["kv_k"], preset["kv_v"]), pid)
            for card in (RTX_5090, RTX_3080_TI, None):
                for free in (8000, 11800, 15200, 23300, 31100):
                    fit = config.fit_context(free, pid, card=card)
                    if fit:
                        self.assertNotIn("f8_e4m3", (fit["kv_k"], fit["kv_v"]), (pid, free))
        for geom in gguf_meta.KNOWN_GEOMETRIES.values():
            for card in (RTX_5090, RTX_3080_TI, None):
                self.assertNotIn("f8_e4m3", config.recommend_kv_for_local(8 * GIB, geom, card=card))
        self.assertTrue(config.breaks_mtp_drafter("f8_e4m3", "nvfp4", RTX_5090))
        self.assertTrue(config.breaks_mtp_drafter("nvfp4", "f8_e4m3", RTX_5090))
        self.assertFalse(config.breaks_mtp_drafter("f8_e4m3", "f8_e4m3", RTX_3080_TI))
        self.assertFalse(config.breaks_mtp_drafter("q8_0", "nvfp4", RTX_5090))

    def test_auto_start_depends_on_the_size_of_the_kv_cache(self) -> None:
        # F16 is the fastest format on the small-KV models; on the dense 31B it reads prompts slower and
        # costs 5 GiB per 65K tokens (docs/BENCHMARKS.md).
        for key, geom in gguf_meta.KNOWN_GEOMETRIES.items():
            dense = key in ("31b", "37b")
            self.assertEqual(config.has_small_kv(geom), not dense, key)
            self.assertEqual(
                config.recommend_kv_for_local(8 * GIB, geom, card=RTX_5090),
                ("q8_0", "nvfp4") if dense else ("f16", "f16"), key,
            )
            for card in (RTX_3080_TI, None):
                self.assertEqual(
                    config.recommend_kv_for_local(8 * GIB, geom, card=card),
                    ("q8_0", "q4_0") if dense else ("f16", "f16"), key,
                )
        for pid, preset in config.PRESETS.items():
            dense = preset.get("geom", "31b") in ("31b", "37b")
            self.assertEqual((preset["kv_k"], preset["kv_v"]), ("q8_0", "nvfp4") if dense else ("f16", "f16"), pid)

    def test_an_engine_without_nvfp4_gets_q4_0(self) -> None:
        # Stock llama.cpp builds (Linux, Vulkan) have no NVFP4 KV cache; the card is then marked nvfp4=False.
        stock = dict(RTX_5090, nvfp4=False)
        self.assertTrue(config.has_fp4(RTX_5090))
        self.assertFalse(config.has_fp4(stock))
        self.assertFalse(config.has_fp4(RTX_3080_TI))
        self.assertFalse(config.has_fp4(None))
        self.assertEqual(config.kv_for_card("q8_0", "nvfp4", stock), ("q8_0", "q4_0"))
        dense = gguf_meta.KNOWN_GEOMETRIES["31b"]
        self.assertEqual(config.recommend_kv_for_local(8 * GIB, dense, card=stock), ("q8_0", "q4_0"))
        for pid in config.PRESETS:
            for free in (15200, 23300, 31100):
                fit = config.fit_context(free, pid, card=stock)
                if fit:
                    self.assertNotIn("nvfp4", (fit["kv_k"], fit["kv_v"]), (pid, free))
        # Same memory either way: the context that fits does not change.
        a = config.fit_context(31100, self.DENSE, card=RTX_5090)
        b = config.fit_context(31100, self.DENSE, card=stock)
        assert a is not None and b is not None
        self.assertEqual(a["context"], b["context"])
        self.assertEqual((b["kv_k"], b["kv_v"]), ("q4_0", "q4_0"))

    def test_the_most_precise_format_is_kept_while_the_context_fits(self) -> None:
        fit = config.fit_context(31100, self.MOE, card=RTX_5090)
        assert fit is not None
        self.assertEqual((fit["kv_k"], fit["kv_v"], fit["context"]), ("f16", "f16", 262144))
        self.assertFalse(fit["kv_downgraded"])

    def test_context_comes_before_kv_precision(self) -> None:
        # 22 GiB free: F16 would hold less than the full context, 8-bit keys hold all of it.
        fit = config.fit_context(22300, self.MOE, card=RTX_5090)
        assert fit is not None
        self.assertEqual(fit["context"], 262144)
        self.assertNotEqual((fit["kv_k"], fit["kv_v"]), ("f16", "f16"))
        self.assertTrue(fit["kv_downgraded"])
        f16 = config.fit_context(22300, self.MOE, card=RTX_5090, kv_override=("f16", "f16"))
        assert f16 is not None
        self.assertLess(f16["context"], 262144)

    def test_when_no_format_holds_the_context_the_smallest_one_gives_the_most(self) -> None:
        heavy = "gemma4-31b-q5xl-32g"   # 20.4 GiB of weights
        fit = config.fit_context(31100, heavy, card=RTX_5090)
        assert fit is not None
        self.assertEqual((fit["kv_k"], fit["kv_v"]), ("nvfp4", "nvfp4"))
        self.assertLess(fit["context"], 262144)
        wider = config.fit_context(31100, heavy, card=RTX_5090, kv_override=("q8_0", "nvfp4"))
        assert wider is not None
        self.assertLess(wider["context"], fit["context"])

    def test_less_free_vram_walks_down_the_steps_and_keeps_the_context(self) -> None:
        def walk(pid: str, context: int, card: dict, steps: tuple) -> list[tuple[str, str]]:
            seen: list[tuple[str, str]] = []
            for free in range(31100, 16000, -300):
                fit = config.fit_context(free, pid, max_context=context, card=card)
                if fit is None or fit["context"] < context:
                    break
                pair = (fit["kv_k"], fit["kv_v"])
                if not seen or seen[-1] != pair:
                    seen.append(pair)
            self.assertEqual(seen, [pair for pair in steps if pair in seen], seen)   # in step order, none twice
            return seen

        other = dict(RTX_5090, name="NVIDIA GeForce RTX 4090")
        # A small-KV model walks all four steps, a dense one starts at 8-bit keys.
        self.assertEqual(walk(self.MOE, 262144, RTX_5090, config.KV_STEPS_FP4), list(config.KV_STEPS_FP4))
        self.assertEqual(walk(self.MOE, 262144, other, config.KV_STEPS_STOCK), list(config.KV_STEPS_STOCK))
        self.assertEqual(walk(self.DENSE, 65536, RTX_5090, config.KV_STEPS_FP4), list(config.KV_STEPS_FP4[2:]))
        self.assertEqual(walk(self.DENSE, 65536, other, config.KV_STEPS_STOCK), list(config.KV_STEPS_STOCK[2:]))

    def test_a_format_the_user_chose_is_never_changed(self) -> None:
        fit = config.fit_context(22300, self.MOE, card=RTX_5090, kv_override=("f16", "f16"), kv_explicit=True)
        assert fit is not None
        self.assertEqual((fit["kv_k"], fit["kv_v"]), ("f16", "f16"))
        self.assertFalse(fit["kv_downgraded"])
        self.assertLess(fit["context"], 262144)


class TestSecondGpu(unittest.TestCase):
    def test_estimate_matches_measured_runs_on_two_cards(self) -> None:
        # Measured on an RTX 5090 plus an RTX 3080 Ti, layers placed by llama.cpp (docs/VRAM.md).
        g31 = gguf_meta.KNOWN_GEOMETRIES["31b"]
        g37 = gguf_meta.KNOWN_GEOMETRIES["37b"]
        mib = 1024 * 1024
        head = int(475.81 * mib)
        measured = [
            (g31, 24034 * mib, 65536, "nvfp4", "nvfp4", 0, 28505),      # Sprinkle Vanilla 31B Q6_K
            (g31, 24034 * mib, 65536, "q8_0", "q4_0", 0, 29308),
            (g31, 24034 * mib, 65536, "nvfp4", "nvfp4", head, 30641),   # with an MTP head
            (g37, 28617 * mib, 32768, "nvfp4", "nvfp4", 0, 31841),      # Spectre 37B Q6_K
            (g37, 28617 * mib, 32768, "q8_0", "q4_0", 0, 32400),
        ]
        for geom, weights, ctx, kv_k, kv_v, drafter, real_mib in measured:
            est = config.estimate_vram_gib(
                weights, geom, ctx, kv_k, kv_v, drafter_bytes=drafter, drafter_type="draft-mtp" if drafter else "",
                card_total_mib=RTX_5090["mem_total"], second_card_total_mib=RTX_3080_TI["mem_total"],
            ) * 1024
            self.assertLess(abs(est - real_mib), 120, (ctx, kv_k, kv_v, drafter, round(est), real_mib))

    def test_two_cards_cost_more_than_one_for_the_same_model(self) -> None:
        g31 = gguf_meta.KNOWN_GEOMETRIES["31b"]
        one = config.estimate_vram_gib(20 * GIB, g31, 65536, "nvfp4", "nvfp4", card_total_mib=32607)
        two = config.estimate_vram_gib(
            20 * GIB, g31, 65536, "nvfp4", "nvfp4", card_total_mib=32607, second_card_total_mib=12288,
        )
        self.assertGreater(two - one, 1.2)
        self.assertLess(two - one, 1.8)

    def test_second_card_holds_a_model_that_does_not_fit_the_first(self) -> None:
        # Sprinkle Vanilla Q6_K: 23.5 GiB of weights. One 24 GB card cannot hold it, two can.
        first = {"name": "NVIDIA GeForce RTX 4090", "vendor": "nvidia", "mem_total": 24564}
        self.assertIsNone(config.fit_context(23500, "sprinkle-vanilla-q6k-32g", spec_enabled=False, card=first))
        both = config.fit_context(
            23500 + 11800, "sprinkle-vanilla-q6k-32g", spec_enabled=False, card=first, second_card=RTX_3080_TI,
        )
        assert both is not None
        self.assertTrue(both["split"])
        self.assertGreaterEqual(both["context"], 65536)
        self.assertLessEqual(both["needed_gib"] * 1024, 23500 + 11800 + 1)

    def test_one_card_is_kept_when_it_is_enough(self) -> None:
        self.assertEqual(config.second_gpu_reason({"context": 131072}, {"context": 262144}, 262144, False), "")
        self.assertEqual(config.second_gpu_reason({"context": 131072}, None, 262144, False), "")
        self.assertEqual(config.second_gpu_reason(None, None, 262144, False), "")
        self.assertEqual(config.second_gpu_reason({"context": 65536}, {"context": 65536}, 131072, True), "")

    def test_second_card_is_used_when_the_first_is_too_small(self) -> None:
        self.assertIn("does not fit", config.second_gpu_reason(None, {"context": 65536}, 131072, False))
        self.assertIn("131,072", config.second_gpu_reason({"context": 65536}, {"context": 114688}, 131072, True))
        self.assertTrue(config.second_gpu_reason({"context": 16384}, {"context": 98304}, 262144, False))

    def test_second_card_is_the_other_nvidia_card_with_the_most_free_memory(self) -> None:
        first = {"index": 0, "vendor": "nvidia", "name": "NVIDIA GeForce RTX 5090", "mem_free": 30000}
        small = {"index": 1, "vendor": "nvidia", "name": "NVIDIA GeForce RTX 3060", "mem_free": 5000}
        large = {"index": 2, "vendor": "nvidia", "name": "NVIDIA GeForce RTX 3080 Ti", "mem_free": 11800}
        busy = {"index": 3, "vendor": "nvidia", "name": "NVIDIA GeForce RTX 3090", "mem_free": 2000}
        amd = {"index": 4, "vendor": "amd", "name": "AMD Radeon RX 7900 XTX", "mem_free": 24000}
        self.assertEqual(gpu.second_card([first, small, large, busy, amd], first)["index"], 2)
        self.assertIsNone(gpu.second_card([first, busy, amd], first))
        self.assertIsNone(gpu.second_card([first, large], None))
        self.assertIsNone(gpu.second_card([amd, large], amd))


class TestDrafterTradeoff(unittest.TestCase):
    def test_keeps_the_drafter_when_it_costs_no_context(self) -> None:
        fit = {"context": 131072}
        self.assertEqual(config.drafter_tradeoff(fit, dict(fit), 131072, False), "")

    def test_drops_the_drafter_when_the_model_only_fits_without_it(self) -> None:
        self.assertIn("Not enough", config.drafter_tradeoff(None, {"context": 16384}, 131072, False))
        self.assertEqual(config.drafter_tradeoff(None, None, 131072, False), "")

    def test_requested_context_wins_over_the_drafter(self) -> None:
        reason = config.drafter_tradeoff({"context": 98304}, {"context": 131072}, 131072, True)
        self.assertIn("131,072", reason)
        # Neither variant reaches the request: the drafter stays, the larger context would not help enough.
        self.assertEqual(config.drafter_tradeoff({"context": 98304}, {"context": 114688}, 131072, True), "")

    def test_default_context_gives_up_the_drafter_only_below_the_comfort_size(self) -> None:
        self.assertEqual(config.drafter_tradeoff({"context": 65536}, {"context": 98304}, 262144, False), "")
        self.assertTrue(config.drafter_tradeoff({"context": 16384}, {"context": 40960}, 262144, False))


class TestCatalogAndPairing(unittest.TestCase):
    def test_presets_reference_existing_artifacts_and_matching_drafters(self) -> None:
        for pid, preset in config.PRESETS.items():
            geom = config.geometry_for_preset(pid)
            for key in ("target", "mmproj"):
                self.assertIn(preset[key], config.ARTIFACTS, (pid, key))
            drafter = preset.get("drafter")
            if drafter:
                art = config.ARTIFACTS[drafter]
                self.assertEqual(art["width"], geom.embedding_length, pid)
                self.assertEqual(preset["spec_type"], config.AUTO_MTP_SPEC, pid)
            for dropped in ("quality_score", "speed_score", "badge", "note"):
                self.assertNotIn(dropped, preset, pid)

    def test_qat_preset_uses_the_qat_head(self) -> None:
        self.assertEqual(config.PRESETS["gemma4-31b-qat-24g"]["drafter"], "mtp_31b_qat_q8")
        self.assertTrue(config.ARTIFACTS["mtp_31b_qat_q8"]["qat"])

    def test_auto_mode_pairs_ngram_with_an_mtp_head(self) -> None:
        self.assertEqual(config.auto_spec_for("draft-mtp"), "ngram-mod,draft-mtp")
        self.assertEqual(config.auto_spec_for("draft-dflash"), "draft-dflash")
        self.assertEqual(config.auto_spec_for("ngram-mod"), "ngram-mod")

    def test_artifact_is_found_under_its_repository_name_too(self) -> None:
        art = config.ARTIFACTS["mtp_31b_qat_q8"]
        names = config.artifact_filenames(art)
        self.assertEqual(names[0], art["local"])
        self.assertIn(Path(art["remote"]).name, names)
        self.assertEqual(len(set(names)), len(names))

    def test_removed_preset_loads_its_replacement(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "gemma-station.json"
            path.write_text(json.dumps({"preset": "artemis-v1.2-q5ks-bf16mtp-32g"}), encoding="utf-8")
            cfg = config.load_config(str(path))
        self.assertEqual(cfg.preset, "artemis-v1.2-q5ks-32g")
        self.assertIn(cfg.preset, config.PRESETS)

    def test_suggested_head_follows_width_and_qat(self) -> None:
        self.assertEqual(provision.suggested_drafter_key(5376), "mtp_31b_q8")
        self.assertEqual(provision.suggested_drafter_key(5376, qat=True), "mtp_31b_qat_q8")
        self.assertEqual(provision.suggested_drafter_key(3840, qat=True), "mtp_12b_qat_q8")
        self.assertIsNone(provision.suggested_drafter_key(1536))
        self.assertIsNone(provision.suggested_drafter_key(0))

    def test_qat_head_is_recognized_by_folder_and_size(self) -> None:
        self.assertTrue(gguf_meta.looks_qat(Path("models/gemma-4-31B-it-qat-GGUF/MTP/mtp-gemma-4-31B-it-Q8_0.gguf"), {}, 1))
        self.assertTrue(gguf_meta.looks_qat(Path("models/mtp-gemma-4-31B-it-Q8_0.gguf"), {}, 514_705_920))
        self.assertTrue(gguf_meta.looks_qat(Path("models/x.gguf"), {"general.name": "Gemma 4 31B It QAT"}, 1))
        self.assertFalse(gguf_meta.looks_qat(Path("models/gemma-4-31B-it-GGUF/mtp-gemma-4-31B-it-Q8_0.gguf"), {}, 1))
        self.assertFalse(gguf_meta.looks_qat(Path("models/equation-solver-Q8_0.gguf"), {}, 1))

    def test_local_pairing_prefers_the_head_of_the_same_flavour(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            regular = _write_mtp_head(root / "gemma-4-31B-it-GGUF" / "mtp-gemma-4-31B-it-Q8_0.gguf")
            qat = _write_mtp_head(root / "gemma-4-31B-it-qat-GGUF" / "mtp-gemma-4-31B-it-Q8_0.gguf")
            lib = gguf_meta.scan_local_library([root])
            self.assertEqual(len(lib.drafters), 2)
            for_qat = lib.compatible_drafters(5376, "gemma-4-31B-it-QAT-Q4_0.gguf", qat=True)
            for_regular = lib.compatible_drafters(5376, "gemma-4-31B-it-UD-Q4_K_XL.gguf", qat=False)
            self.assertEqual(Path(for_qat[0]["path"]).resolve(), qat.resolve())
            self.assertEqual(Path(for_regular[0]["path"]).resolve(), regular.resolve())
            self.assertEqual(lib.compatible_drafters(2816, "gemma-4-26B-A4B-it", qat=False), [])

    def test_fine_tune_head_wins_over_the_official_head(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_mtp_head(root / "mtp-gemma-4-31B-it-Q8_0.gguf")
            own = _write_mtp_head(root / "mtp-Artemis-31B-v1.2-Q8_0.gguf")
            lib = gguf_meta.scan_local_library([root])
            best = lib.compatible_drafters(5376, "TheDrummer_Artemis-31B-v1.2-Q5_K_S.gguf", qat=False)[0]
            self.assertEqual(Path(best["path"]).resolve(), own.resolve())


def _write_target(path: Path, name: str = "Gemma 4 31B It") -> Path:
    swa = [True, True, True, True, True, False] * 10
    heads = [16 if is_swa else 4 for is_swa in swa]
    swa_bytes = struct.pack("<IQ", 7, len(swa)) + b"".join(struct.pack("<?", v) for v in swa)
    head_bytes = struct.pack("<IQ", 4, len(heads)) + b"".join(struct.pack("<I", v) for v in heads)
    return _write_gguf(path, [
        ("general.architecture", 8, _gguf_string("gemma4")),
        ("general.name", 8, _gguf_string(name)),
        ("gemma4.block_count", 4, struct.pack("<I", 60)),
        ("gemma4.context_length", 4, struct.pack("<I", 262144)),
        ("gemma4.embedding_length", 4, struct.pack("<I", 5376)),
        ("gemma4.attention.key_length", 4, struct.pack("<I", 512)),
        ("gemma4.attention.key_length_swa", 4, struct.pack("<I", 256)),
        ("gemma4.attention.sliding_window", 4, struct.pack("<I", 1024)),
        ("gemma4.attention.sliding_window_pattern", 9, swa_bytes),
        ("gemma4.attention.head_count_kv", 9, head_bytes),
    ])


class TestLocalModelDrafter(unittest.TestCase):
    def _station(self, root: Path, **kwargs) -> tuple[config.Config, str, gguf_meta.LocalLibrary]:
        cfg = config.Config(models_dir=str(root / "models"), scan_dirs=[str(root / "library")], **kwargs)
        lib = cfg.scan_library()
        return cfg, provision.local_model_id(lib.targets[0]["path"]), lib

    def test_local_model_without_a_head_gets_a_hint(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_target(root / "library" / "gemma-4-31B-it-QAT-Q4_0.gguf", "Gemma 4 31B It QAT")
            cfg, pid, lib = self._station(root)
            resolved = provision.resolve_model_paths(cfg, pid, library=lib)
            self.assertEqual(resolved["spec_type"], "ngram-mod")
            self.assertIsNone(resolved["drafter_path"])
            self.assertEqual(resolved["drafter_hint"], "mtp_31b_qat_q8")
            self.assertEqual(provision.required_artifacts(pid), [])
            self.assertTrue(provision.check_installation(cfg, pid, library=lib)["missing_models"] == [])

    def test_local_model_pairs_a_head_on_disk_and_needs_no_hint(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_target(root / "library" / "gemma-4-31B-it-Q4_K_M.gguf")
            head = _write_mtp_head(root / "library" / "mtp-gemma-4-31B-it-Q8_0.gguf")
            cfg, pid, lib = self._station(root)
            resolved = provision.resolve_model_paths(cfg, pid, library=lib)
            self.assertEqual(resolved["spec_type"], "ngram-mod,draft-mtp")
            self.assertEqual(Path(resolved["drafter_path"]).resolve(), head.resolve())
            self.assertIsNone(resolved["drafter_hint"])
            self.assertIsNone(resolved["drafter_warning"])

    def test_picked_catalog_head_is_downloaded_for_a_local_model(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_target(root / "library" / "gemma-4-31B-it-Q4_K_M.gguf")
            cfg, pid, lib = self._station(root, drafter_override="mtp_31b_q8")
            self.assertEqual(
                provision.required_artifacts(pid, spec_enabled=True, drafter_override="mtp_31b_q8"), ["mtp_31b_q8"]
            )
            self.assertEqual(provision.required_artifacts(pid, spec_enabled=False, drafter_override="mtp_31b_q8"), [])
            install = provision.check_installation(cfg, pid, library=lib)
            self.assertEqual(install["missing_models"], ["mtp_31b_q8"])
            self.assertFalse(install["ready"])
            resolved = provision.resolve_model_paths(cfg, pid, library=lib)
            self.assertEqual(resolved["drafter_key"], "mtp_31b_q8")
            self.assertEqual(resolved["spec_type"], "ngram-mod,draft-mtp")

    def test_head_of_another_model_size_is_refused(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_target(root / "library" / "gemma-4-31B-it-Q4_K_M.gguf")
            cfg, pid, lib = self._station(root, drafter_override="mtp_12b_q8")
            resolved = provision.resolve_model_paths(cfg, pid, library=lib)
            self.assertIsNone(resolved["drafter_key"])
            self.assertEqual(resolved["spec_type"], "ngram-mod")
            self.assertIn("3840", resolved["drafter_warning"])
            self.assertEqual(provision.check_installation(cfg, pid, library=lib)["missing_models"], [])


class TestVerifiedDownloads(unittest.TestCase):
    def test_every_download_has_a_pinned_checksum(self) -> None:
        for key, art in config.ARTIFACTS.items():
            self.assertRegex(art.get("sha256", ""), r"^[0-9a-f]{64}$", key)
        for backend in ("cuda", "vulkan"):
            for system in ("nt", "posix"):
                with mock.patch.object(provision.os, "name", system):
                    for nvfp4 in (True, False):
                        for _url, asset in provision.llama_release_assets(backend, prefer_nvfp4_kv=nvfp4):
                            self.assertRegex(config.ENGINE_SHA256.get(asset, ""), r"^[0-9a-f]{64}$", asset)

    def test_a_download_with_the_right_checksum_is_kept(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "source.bin"
            source.write_bytes(b"gemma" * 1000)
            dest = Path(tmp) / "out" / "file.gguf"
            good = hashlib.sha256(source.read_bytes()).hexdigest()
            provision.download_file(source.as_uri(), dest, expected_bytes=5000, expected_sha256=good)
            self.assertEqual(dest.read_bytes(), source.read_bytes())
            self.assertFalse(dest.with_name("file.gguf.part").exists())

    def test_a_download_with_the_wrong_checksum_is_removed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "source.bin"
            source.write_bytes(b"gemma" * 1000)
            dest = Path(tmp) / "out" / "file.gguf"
            with self.assertRaisesRegex(RuntimeError, "checksum mismatch"):
                provision.download_file(source.as_uri(), dest, expected_bytes=5000, expected_sha256="0" * 64)
            self.assertFalse(dest.exists())
            self.assertFalse(dest.with_name("file.gguf.part").exists())

    def test_an_engine_archive_that_does_not_match_is_never_unpacked(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "engine.zip"
            source.write_bytes(b"not the pinned archive")
            archive = Path(tmp) / "bin" / config.LLAMA_CPP_WIN_VULKAN_ASSET
            with self.assertRaisesRegex(RuntimeError, "checksum mismatch"):
                provision._fetch_engine_archive(
                    source.as_uri(), archive, config.LLAMA_CPP_WIN_VULKAN_ASSET, None, None, None,
                )
            self.assertFalse(archive.exists())
            # A leftover with the right name and the wrong content is replaced, not trusted.
            archive.write_bytes(b"leftover from an interrupted setup")
            with self.assertRaisesRegex(RuntimeError, "checksum mismatch"):
                provision._fetch_engine_archive(
                    source.as_uri(), archive, config.LLAMA_CPP_WIN_VULKAN_ASSET, None, None, None,
                )
            self.assertFalse(archive.exists())


class TestEnginePin(unittest.TestCase):
    def test_only_the_tested_windows_cuda_build_is_borrowed(self) -> None:
        server = Path("llama-server.exe")
        good = f"1.1.0-dev (build 1, commit {config.LLAMA_CPP_WIN_CUDA_NVFP4_COMMIT})"
        with mock.patch.object(provision.os, "name", "nt"):
            with mock.patch.object(provision, "llama_server_version", return_value=good):
                self.assertTrue(provision.is_pinned_engine(server, "cuda"))
            with mock.patch.object(provision, "llama_server_version", return_value="1.1.0-dev (build 1, commit abc1234)"):
                self.assertFalse(provision.is_pinned_engine(server, "cuda"))
                self.assertTrue(provision.is_pinned_engine(server, "vulkan"))
            with mock.patch.object(provision, "llama_server_version", return_value=""):
                self.assertFalse(provision.is_pinned_engine(server, "cuda"))


if __name__ == "__main__":
    unittest.main()
