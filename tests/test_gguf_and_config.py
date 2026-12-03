"""Unit tests for pure-Python GGUF v3 inspection, Gemma 4 KV/VRAM math, tuning profiles, and catalog."""

from __future__ import annotations

import tests.isolation  # noqa: F401  first of all: no test may reach the real agent configs
import struct
import tempfile
import unittest
from pathlib import Path

from gemma_station import config, gguf_meta


def _pack_gguf_string(s: str) -> bytes:
    raw = s.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _write_synthetic_gguf(path: Path, kv_pairs: list[tuple[str, int, bytes]]) -> Path:
    buf = bytearray(b"GGUF")
    buf += struct.pack("<IQQ", 3, 0, len(kv_pairs))
    for key, vtype, payload in kv_pairs:
        buf += _pack_gguf_string(key)
        buf += struct.pack("<I", vtype)
        buf += payload
    path.write_bytes(bytes(buf))
    return path


class TestGgufMetaAndConfig(unittest.TestCase):
    def test_inspect_synthetic_gemma4_and_mtp(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            swp = [True, True, True, True, True, False] * 10  # 60 layers: 50 SWA + 10 global
            kvh = [16 if is_swa else 4 for is_swa in swp]
            swp_bytes = struct.pack("<IQ", 7, len(swp)) + b"".join(struct.pack("<?", v) for v in swp)
            kvh_bytes = struct.pack("<IQ", 4, len(kvh)) + b"".join(struct.pack("<I", v) for v in kvh)

            target = _write_synthetic_gguf(
                root / "TheDrummer_Artemis-31B-v1.2-Q5_K_S.gguf",
                [
                    ("general.architecture", 8, _pack_gguf_string("gemma4")),
                    ("general.name", 8, _pack_gguf_string("Artemis 31B v1.2")),
                    ("gemma4.block_count", 4, struct.pack("<I", 60)),
                    ("gemma4.context_length", 4, struct.pack("<I", 262144)),
                    ("gemma4.embedding_length", 4, struct.pack("<I", 5376)),
                    ("gemma4.attention.key_length", 4, struct.pack("<I", 512)),
                    ("gemma4.attention.key_length_swa", 4, struct.pack("<I", 256)),
                    ("gemma4.attention.sliding_window", 4, struct.pack("<I", 1024)),
                    ("gemma4.attention.sliding_window_pattern", 9, swp_bytes),
                    ("gemma4.attention.head_count_kv", 9, kvh_bytes),
                    ("tokenizer.chat_template", 8, _pack_gguf_string("Published: 2026-07-09 enable_thinking developer")),
                ],
            )
            mtp = _write_synthetic_gguf(
                root / "mtp-Artemis-31B-v1.2-Q8_0.gguf",
                [
                    ("general.architecture", 8, _pack_gguf_string("gemma4-assistant")),
                    ("gemma4-assistant.embedding_length", 4, struct.pack("<I", 5376)),
                    ("gemma4-assistant.embedding_length_out", 4, struct.pack("<I", 5376)),
                    ("gemma4-assistant.nextn_predict_layers", 4, struct.pack("<I", 4)),
                ],
            )
            mmproj = _write_synthetic_gguf(
                root / "mmproj-TheDrummer_Artemis-31B-v1.2-f16.gguf",
                [
                    ("general.architecture", 8, _pack_gguf_string("clip")),
                    ("clip.projector_type", 8, _pack_gguf_string("gemma4")),
                    ("clip.has_vision_encoder", 7, struct.pack("<?", True)),
                ],
            )

            t_meta = gguf_meta.inspect_gguf(target)
            self.assertIsNotNone(t_meta)
            assert t_meta is not None
            self.assertEqual(t_meta["role"], "target")
            self.assertEqual(t_meta["family"], "31B Dense")
            self.assertEqual(t_meta["quant"], "Q5_K_S")
            self.assertTrue(t_meta["has_enable_thinking"])
            self.assertTrue(t_meta["has_developer_role"])
            self.assertTrue(t_meta["has_canonical_tool_fix"])
            self.assertEqual(t_meta["geometry"]["n_full_kv_layers"], 10)
            self.assertEqual(t_meta["geometry"]["n_swa_kv_layers"], 50)
            self.assertEqual(t_meta["geometry"]["full_kv_heads"], 4)

            lib = gguf_meta.scan_local_library([root])
            self.assertEqual(len(lib.targets), 1)
            self.assertEqual(len(lib.drafters), 1)
            self.assertEqual(len(lib.mmprojs), 1)
            self.assertEqual(Path(lib.find_mmproj_for(target)["path"]).resolve(), mmproj.resolve())
            compat = lib.compatible_drafters(5376, target.name)
            self.assertEqual(len(compat), 1)
            self.assertEqual(Path(compat[0]["path"]).resolve(), mtp.resolve())
            self.assertEqual(lib.compatible_drafters(2816, "26B"), [])

    def test_kv_bytes_and_fit_context_31b_vs_26b_moe(self) -> None:
        g31 = gguf_meta.KNOWN_GEOMETRIES["31b"]
        g26 = gguf_meta.KNOWN_GEOMETRIES["26b-a4b"]

        # 31B nvfp4/nvfp4: 10*4*512*(0.5625*2) = 23040 KV + 8192 F16 scratch + 1024 mask = 32256 B/tok
        bpt_31_nv4 = config.kv_bytes_per_token(g31, "nvfp4", "nvfp4")
        self.assertEqual(bpt_31_nv4, 23040 + 8192 + 1024)
        # 26B-A4B MoE has 5*2*512 global KV -> ~4x smaller KV footprint
        bpt_26_fp8 = config.kv_bytes_per_token(g26, "f8_e4m3", "f8_e4m3")
        self.assertLess(bpt_26_fp8, bpt_31_nv4 // 2)

        # Artemis v1.2 Q5_K_S + MTP Q8 fits comfortably on RTX 5090 (30,500 MiB free)
        fit_art = config.fit_context(30500, "artemis-v1.2-q5ks-32g", vision=False, spec_enabled=True)
        self.assertIsNotNone(fit_art)
        assert fit_art is not None
        self.assertGreaterEqual(fit_art["context"], 131072)

        # Sprinkle Vanilla Q6_K (23.5 GiB of weights) plus the official MTP head still fits an RTX 5090
        fit_spr = config.fit_context(30500, "sprinkle-vanilla-q6k-32g", vision=False, spec_enabled=True)
        self.assertIsNotNone(fit_spr)
        assert fit_spr is not None
        self.assertGreaterEqual(fit_spr["context"], 65536)

        # Sprinkle Vanilla IQ4_XS leaves room for a very long context on an RTX 5090 and fits a 24 GB card
        fit_spr_iq4 = config.fit_context(30500, "sprinkle-vanilla-iq4xs-24g", vision=False, spec_enabled=True)
        assert fit_spr_iq4 is not None
        self.assertGreaterEqual(fit_spr_iq4["context"], 196608)
        self.assertIsNotNone(config.fit_context(23000, "sprinkle-vanilla-iq4xs-24g", vision=False, spec_enabled=True))

        # Gemma 4 12B UD-Q4_K_XL fits RTX 3080 Ti (11,600 MiB free)
        fit_12b = config.fit_context(11600, "gemma4-12b-q4xl-12g", vision=False, spec_enabled=True)
        self.assertIsNotNone(fit_12b)
        assert fit_12b is not None
        self.assertGreaterEqual(fit_12b["context"], 131072)

    def test_tuning_profile_resolution(self) -> None:
        cfg = config.Config(preset="artemis-v1.2-q5ks-32g", tuning_profile="auto")
        t_art = cfg.resolve_tuning("artemis-v1.2-q5ks-32g")
        self.assertEqual(t_art["profile"], "gemma4-creative")
        self.assertEqual(t_art["min_p"], 0.05)
        self.assertEqual(t_art["reasoning"], "on")

        t_off = cfg.resolve_tuning("gemma4-31b-q4xl-32g")
        self.assertEqual(t_off["profile"], "gemma4-coding")
        self.assertEqual(t_off["chat_template_mode"], "canonical")

        cfg_fast = config.Config(preset="sprinkle-vanilla-q6k-32g", tuning_profile="gemma4-fast")
        t_fast = cfg_fast.resolve_tuning()
        self.assertEqual(t_fast["reasoning"], "off")
        self.assertEqual(t_fast["reasoning_budget"], 0)


if __name__ == "__main__":
    unittest.main()
