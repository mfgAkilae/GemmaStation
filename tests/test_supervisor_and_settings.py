"""Unit tests for Gemma 4 supervisor command construction, MTP/DFlash rules, and settings validation."""

from __future__ import annotations

import tests.isolation  # noqa: F401  first of all: no test may reach the real agent configs
import tempfile
import unittest
from pathlib import Path

from gemma_station import config, settings, supervisor


class TestSupervisorAndSettings(unittest.TestCase):
    def test_build_command_artemis_mtp_no_reasoning_effort_no_draft_kv_override(self) -> None:
        cfg = config.Config(
            preset="artemis-v1.2-q5ks-32g",
            tuning_profile="auto",
            scan_dirs=[],
        )
        cmd, env = supervisor.build_command(
            cfg,
            Path("llama-server.exe"),
            "artemis-v1.2-q5ks-32g",
            262144,
            "nvfp4",
            "nvfp4",
            backend="cuda",
            gpu_index=0,
        )
        joined = " ".join(cmd)
        self.assertNotIn("--reasoning-effort", cmd)
        self.assertIn("--jinja", cmd)
        self.assertIn("--reasoning", cmd)
        self.assertEqual(cmd[cmd.index("--reasoning") + 1], "on")
        self.assertIn("--backend-sampling", cmd)
        self.assertEqual(cmd[cmd.index("--samplers") + 1], "top_k;top_p;min_p;temperature")
        self.assertIn("--spec-type", cmd)
        # Auto pairs the MTP head with ngram-mod: same speed on new text, several times faster on repeats.
        self.assertEqual(cmd[cmd.index("--spec-type") + 1], "ngram-mod,draft-mtp")
        self.assertIn("--spec-draft-model", cmd)
        self.assertEqual(cmd[cmd.index("--spec-draft-n-max") + 1], "4")
        self.assertNotIn("--sleep-idle-seconds", cmd)
        # MTP shares target KV cache directly -> must NOT override --spec-draft-type-k/v
        self.assertNotIn("--spec-draft-type-k", cmd)
        self.assertNotIn("--spec-draft-type-v", cmd)
        self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "0")
        self.assertEqual(env["GGML_CUDA_PDL"], "1")
        self.assertIn("gemma-4", joined)

    def test_build_command_canonical_template_and_custom_penalties_disables_backend_sampling(self) -> None:
        cfg = config.Config(
            preset="sprinkle-vanilla-q6k-32g",
            tuning_profile="custom",
            reasoning_mode="on",
            reasoning_budget=2048,
            chat_template_mode="canonical",
            temp=1.1,
            top_p=0.92,
            top_k=50,
            min_p=0.06,
            repeat_penalty=1.08,
            presence_penalty=0.15,
            dry_multiplier=0.5,
            scan_dirs=[],
        )
        cmd, _ = supervisor.build_command(
            cfg,
            Path("llama-server.exe"),
            "sprinkle-vanilla-q6k-32g",
            163840,
            "nvfp4",
            "nvfp4",
            backend="cuda",
            gpu_index=0,
        )
        self.assertIn("--chat-template-file", cmd)
        self.assertTrue(cmd[cmd.index("--chat-template-file") + 1].endswith("gemma4-canonical-2026-07-09.jinja"))
        self.assertIn("--reasoning-budget", cmd)
        self.assertEqual(cmd[cmd.index("--reasoning-budget") + 1], "2048")
        # Penalties & DRY enabled -> must NOT use --backend-sampling
        self.assertNotIn("--backend-sampling", cmd)
        self.assertEqual(cmd[cmd.index("--samplers") + 1], "penalties;dry;top_k;top_p;min_p;temperature")
        self.assertIn("--presence-penalty", cmd)
        self.assertIn("--dry-multiplier", cmd)
        self.assertEqual(cmd[cmd.index("--spec-type") + 1], "ngram-mod,draft-mtp")

    def test_speculation_off_and_ngram_only(self) -> None:
        def spec_args(**kwargs) -> list[str]:
            cfg = config.Config(preset="artemis-v1.2-q5ks-32g", scan_dirs=[], **kwargs)
            cmd, _ = supervisor.build_command(
                cfg, Path("llama-server.exe"), "artemis-v1.2-q5ks-32g", 65536, "nvfp4", "nvfp4", backend="cuda",
            )
            return cmd

        off = spec_args(spec_enabled=False)
        self.assertNotIn("--spec-type", off)
        self.assertNotIn("--spec-draft-model", off)
        ngram = spec_args(spec_mode="ngram-mod")
        self.assertEqual(ngram[ngram.index("--spec-type") + 1], "ngram-mod")
        self.assertNotIn("--spec-draft-model", ngram)

    def test_draft_tokens_follow_profile_and_user_value(self) -> None:
        def draft_n(**kwargs) -> str:
            cfg = config.Config(preset="gemma4-31b-q4xl-32g", scan_dirs=[], **kwargs)
            cmd, _ = supervisor.build_command(
                cfg, Path("llama-server.exe"), "gemma4-31b-q4xl-32g", 65536, "nvfp4", "nvfp4", backend="cuda",
            )
            return cmd[cmd.index("--spec-draft-n-max") + 1]

        self.assertEqual(draft_n(tuning_profile="gemma4-coding"), "6")
        self.assertEqual(draft_n(tuning_profile="gemma4-balanced"), "4")
        self.assertEqual(draft_n(tuning_profile="gemma4-coding", draft_tokens=3), "3")

    def test_idle_unload_passes_the_sleep_timer(self) -> None:
        cfg = config.Config(preset="gemma4-12b-q4xl-12g", idle_unload_minutes=15, scan_dirs=[])
        cmd, _ = supervisor.build_command(
            cfg, Path("llama-server.exe"), "gemma4-12b-q4xl-12g", 32768, "q8_0", "q4_0", backend="cuda",
        )
        self.assertEqual(cmd[cmd.index("--sleep-idle-seconds") + 1], "900")

    def test_second_gpu_lets_llama_cpp_place_the_layers(self) -> None:
        cfg = config.Config(preset="sprinkle-vanilla-q6k-32g", second_gpu=True, scan_dirs=[])

        def command(second: int | None) -> tuple[list[str], dict[str, str]]:
            return supervisor.build_command(
                cfg, Path("llama-server.exe"), "sprinkle-vanilla-q6k-32g", 131072, "nvfp4", "nvfp4",
                backend="cuda", gpu_index=0, second_gpu_index=second,
            )

        cmd, env = command(1)
        self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "0,1")
        self.assertEqual(env["CUDA_DEVICE_ORDER"], "PCI_BUS_ID")
        self.assertEqual(cmd[cmd.index("--split-mode") + 1], "layer")
        self.assertEqual(cmd[cmd.index("--fit") + 1], "on")
        self.assertNotIn("--n-gpu-layers", cmd)
        # The drafter still goes to the GPU as a whole.
        self.assertEqual(cmd[cmd.index("--n-gpu-layers-draft") + 1], "99")

        single, single_env = command(None)
        self.assertEqual(single_env["CUDA_VISIBLE_DEVICES"], "0")
        self.assertEqual(single[single.index("--split-mode") + 1], "none")
        self.assertEqual(single[single.index("--n-gpu-layers") + 1], "99")
        self.assertNotIn("--fit", single)

    def test_sleep_state_follows_the_server_log(self) -> None:
        sup = supervisor.Supervisor(config.Config(mock=True, idle_unload_minutes=5, scan_dirs=[]))
        self.assertFalse(sup.sleeping)
        sup._parse_sleep_line("srv  update_slots: server is entering sleeping state")
        self.assertTrue(sup.sleeping)
        self.assertGreater(sup.sleep_since, 0)
        sup._parse_sleep_line("srv  update_slots: server is exiting sleeping state")
        self.assertFalse(sup.sleeping)

    def test_an_allocation_llama_cpp_recovers_from_is_no_warning(self) -> None:
        # Log of a real start on two cards: the parallel compute buffer does not fit, the server goes on without it.
        sup = supervisor.Supervisor(config.Config(mock=True, scan_dirs=[]))
        sup._note_hints("E ggml_backend_cuda_buffer_type_alloc_buffer: allocating 1638.00 MiB on device 1: cudaMalloc failed: out of memory")
        self.assertEqual(sup.warnings, [supervisor.OOM_HINT])
        sup._note_hints("E graph_reserve: failed to allocate compute buffers")
        sup._note_hints("W sched_reserve: compute buffer allocation failed, retrying without pipeline parallelism")
        self.assertEqual(sup.warnings, [])
        # A failure that ends the load keeps its warning.
        sup._note_hints("E llama_model_load: error loading model: unable to allocate CUDA0 buffer: out of memory")
        self.assertEqual(sup.warnings, [supervisor.OOM_HINT])

    def test_dflash_drafter_override_sets_f16_draft_kv(self) -> None:
        cfg = config.Config(
            preset="gemma4-31b-q4xl-32g",
            drafter_override="dflash_31b_q8",
            scan_dirs=[],
        )
        cmd, _ = supervisor.build_command(
            cfg,
            Path("llama-server.exe"),
            "gemma4-31b-q4xl-32g",
            131072,
            "f8_e4m3",
            "nvfp4",
            backend="cuda",
        )
        self.assertEqual(cmd[cmd.index("--spec-type") + 1], "draft-dflash")
        self.assertEqual(cmd[cmd.index("--spec-draft-type-k") + 1], "f16")
        self.assertEqual(cmd[cmd.index("--spec-draft-type-v") + 1], "f16")

    def test_settings_validate_accepts_gemma4_tuning_and_local_preset(self) -> None:
        cfg = config.Config(mock=True, scan_dirs=[])
        cur = settings.values(cfg)
        merged, err, field = settings.validate(
            cfg,
            cur,
            {
                "preset": "local:custom-gemma4-31b-abc123",
                "tuning_profile": "custom",
                "reasoning_mode": "off",
                "reasoning_budget": 0,
                "chat_template_mode": "canonical",
                "temp": 1,  # int should coerce cleanly to float 1.0
                "top_p": 0.95,
                "top_k": 64,
                "min_p": 0.05,
                "repeat_penalty": 1.0,
                "presence_penalty": 0.0,
                "dry_multiplier": 0.4,
                "spec_mode": "ngram-mod,draft-mtp",
                "drafter_override": "mtp_artemis_v12_q8",
            },
        )
        self.assertEqual(err, "")
        self.assertEqual(field, "")
        self.assertEqual(merged["temp"], 1.0)
        self.assertEqual(merged["preset"], "local:custom-gemma4-31b-abc123")

        _, bad_err, bad_field = settings.validate(cfg, cur, {"temp": 4.0})
        self.assertTrue(bool(bad_err))
        self.assertEqual(bad_field, "temp")

        _, bad_ctx_err, bad_ctx_field = settings.validate(cfg, cur, {"context_size": 500_000})
        self.assertTrue(bool(bad_ctx_err))
        self.assertEqual(bad_ctx_field, "context_size")

        _, idle_err, idle_field = settings.validate(cfg, cur, {"idle_unload_minutes": -1})
        self.assertTrue(bool(idle_err))
        self.assertEqual(idle_field, "idle_unload_minutes")
        ok, ok_err, _ = settings.validate(cfg, cur, {"idle_unload_minutes": 30, "draft_tokens": 6})
        self.assertEqual(ok_err, "")
        self.assertEqual((ok["idle_unload_minutes"], ok["draft_tokens"]), (30, 6))


if __name__ == "__main__":
    unittest.main()
