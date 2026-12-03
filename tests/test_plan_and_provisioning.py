"""Tests for the start plan on engines without NVFP4, the drafter a plan counts, downloads that are resumed,
catalog files that were already on disk, and the engine install."""

from __future__ import annotations

import tests.isolation  # noqa: F401  first of all: no test may reach the real agent configs
import contextlib
import dataclasses
import hashlib
import http.server
import io
import os
import struct
import tarfile
import tempfile
import threading
import time
import unittest
import zipfile
from pathlib import Path
from unittest import mock

from gemma_station import config, provision, settings, supervisor
from tests.test_vram_and_pairing import RTX_5090, _gguf_string, _write_gguf, _write_mtp_head, _write_target

CARD = dict(RTX_5090, mem_free=31100.0, index=0)
DENSE = "artemis-v1.2-q5ks-32g"
EXE = "llama-server.exe" if os.name == "nt" else "llama-server"


def custom_engine(_config, _backend, _kv_type="nvfp4", _server_bin=None) -> bool:
    return True


def stock_engine(_config, _backend, kv_type="nvfp4", _server_bin=None) -> bool:
    """An engine without NVFP4 and without FP8 (a llama-server set by hand; stock b12910 builds have FP8)."""
    return kv_type not in supervisor.STOCK_KV


def plan_for(cfg: config.Config, pid: str, engine, card: dict | None = CARD, backend: str = "cuda") -> dict:
    lib = cfg.scan_library()
    resolved = provision.resolve_model_paths(cfg, pid, library=lib)
    with mock.patch.object(supervisor, "engine_has_kv", side_effect=engine):
        return supervisor.plan_fit(cfg, pid, resolved, card, [card] if card else [], backend, preview=True)


class TestPlanFollowsTheEngine(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)

    def cfg(self, **kwargs) -> config.Config:
        return config.Config(models_dir=str(self.root / "models"), scan_dirs=[], **kwargs)

    def test_auto_takes_q4_0_where_the_engine_has_no_nvfp4(self) -> None:
        custom = plan_for(self.cfg(), DENSE, custom_engine)
        stock = plan_for(self.cfg(), DENSE, stock_engine)
        self.assertIn("nvfp4", (custom["fit"]["kv_k"], custom["fit"]["kv_v"]))
        self.assertNotIn("nvfp4", (stock["fit"]["kv_k"], stock["fit"]["kv_v"]))
        self.assertIn("q4_0", (stock["fit"]["kv_k"], stock["fit"]["kv_v"]))
        # Both formats take the same memory, so the context is the same; Auto needs no note for it.
        self.assertEqual(stock["fit"]["context"], custom["fit"]["context"])
        self.assertEqual(stock["kv_note"], "")

    def test_a_format_the_engine_lacks_is_swapped_before_the_fit(self) -> None:
        # FP8 takes 1.0 byte per element and Q8_0 1.0625: fitting FP8 and starting Q8_0 would overshoot.
        tight = dict(CARD, mem_free=26000.0)
        asked = plan_for(self.cfg(kv_cache="f8_e4m3/f8_e4m3"), DENSE, stock_engine, card=tight)
        as_q8 = plan_for(self.cfg(kv_cache="q8_0/q8_0"), DENSE, stock_engine, card=tight)
        kept = plan_for(self.cfg(kv_cache="f8_e4m3/f8_e4m3"), DENSE, custom_engine, card=tight)
        self.assertEqual((asked["kv_k"], asked["kv_v"]), ("q8_0", "q8_0"))
        self.assertEqual(asked["fit"], as_q8["fit"])
        self.assertIn("f8_e4m3", asked["kv_note"])
        self.assertIn("q8_0/q8_0", asked["kv_note"])
        self.assertEqual((kept["fit"]["kv_k"], kept["fit"]["kv_v"]), ("f8_e4m3", "f8_e4m3"))
        self.assertEqual(kept["kv_note"], "")
        self.assertGreaterEqual(kept["fit"]["context"], asked["fit"]["context"])

        nvfp4 = plan_for(self.cfg(kv_cache="q8_0/nvfp4"), DENSE, stock_engine)
        self.assertEqual((nvfp4["fit"]["kv_k"], nvfp4["fit"]["kv_v"]), ("q8_0", "q4_0"))
        self.assertIn("nvfp4", nvfp4["kv_note"])

    def test_without_a_fit_the_plan_still_names_a_format_the_engine_has(self) -> None:
        for kwargs, card in (({"fit_context": False}, CARD), ({}, None)):
            plan = plan_for(self.cfg(**kwargs), DENSE, stock_engine, card=card)
            self.assertFalse(plan["fitted"])
            self.assertNotIn("nvfp4", (plan["kv_k"], plan["kv_v"]), kwargs)

    def test_what_the_engine_stores_before_and_after_it_is_installed(self) -> None:
        cfg = self.cfg()
        supervisor._ENGINE_CACHE.clear()
        self.addCleanup(supervisor._ENGINE_CACHE.clear)
        server = self.root / EXE
        server.write_bytes(b"server")
        with mock.patch.object(provision, "find_llama_server", return_value=None) as looked, \
                mock.patch.object(supervisor, "server_supports_kv_type", return_value=False) as asked:
            # Nothing installed yet: the answer is what the setup installs. NVFP4 is in the Windows CUDA build
            # only; FP8 is in every b12910 build.
            self.assertEqual(supervisor.engine_has_kv(cfg, "cuda", "nvfp4"), os.name == "nt")
            self.assertFalse(supervisor.engine_has_kv(cfg, "vulkan", "nvfp4"))
            self.assertTrue(supervisor.engine_has_kv(cfg, "vulkan", "f8_e4m3"))
            self.assertTrue(supervisor.engine_has_kv(cfg, "vulkan", "q4_0"))
            asked.assert_not_called()
            # "Not installed" is never remembered: the setup may have fallen back to a stock build meanwhile.
            looked.return_value = server
            self.assertFalse(supervisor.engine_has_kv(cfg, "cuda", "nvfp4"))
            self.assertEqual(asked.call_args.args[0], server)
            # A server that was found is remembered for a while: the settings window asks often.
            calls = looked.call_count
            marked = supervisor.kv_card(cfg, CARD, "cuda")
            self.assertEqual(looked.call_count, calls)
            self.assertFalse(marked["nvfp4"])
            self.assertNotIn("nvfp4", CARD)
            # ... but only while its file is still there.
            server.unlink()
            looked.return_value = None
            self.assertEqual(supervisor.engine_has_kv(cfg, "cuda", "nvfp4"), os.name == "nt")

    def test_a_start_plans_with_the_engine_it_is_about_to_run(self) -> None:
        # The setup expected the NVFP4 build and installed a stock build instead. The start passes the server
        # it runs, so the plan never names a format that server lacks, whatever was assumed before.
        cfg = self.cfg(kv_cache="nvfp4/nvfp4")
        resolved = provision.resolve_model_paths(cfg, DENSE, library=cfg.scan_library())
        installed, about_to_run = self.root / "assumed" / EXE, self.root / "stock" / EXE

        def stores(server_bin, kv_type, backend="cuda") -> bool:
            return kv_type not in supervisor.STOCK_KV if server_bin == about_to_run else True

        with mock.patch.object(supervisor, "installed_server", return_value=installed), \
                mock.patch.object(supervisor, "server_supports_kv_type", side_effect=stores):
            assumed = supervisor.plan_fit(cfg, DENSE, resolved, CARD, [CARD], "cuda", preview=True)
            plan = supervisor.plan_fit(cfg, DENSE, resolved, CARD, [CARD], "cuda", preview=True, server_bin=about_to_run)
        self.assertEqual((assumed["fit"]["kv_k"], assumed["fit"]["kv_v"]), ("nvfp4", "nvfp4"))
        self.assertEqual((plan["kv_k"], plan["kv_v"]), ("q4_0", "q4_0"))
        self.assertEqual((plan["fit"]["kv_k"], plan["fit"]["kv_v"]), ("q4_0", "q4_0"))
        self.assertIn("nvfp4", plan["kv_note"])

    def test_a_catalog_head_counts_before_it_is_downloaded(self) -> None:
        _write_target(self.root / "library" / "gemma-4-31B-it-Q4_K_M.gguf")
        head = config.ARTIFACTS["mtp_31b_q8"]

        def station(**kwargs) -> tuple[config.Config, str]:
            cfg = config.Config(models_dir=str(self.root / "models"), scan_dirs=[str(self.root / "library")], **kwargs)
            return cfg, provision.local_model_id(cfg.scan_library().targets[0]["path"])

        cfg, pid = station(drafter_override="mtp_31b_q8")
        with_head = plan_for(cfg, pid, custom_engine)
        cfg, pid = station(spec_mode="ngram-mod")
        without = plan_for(cfg, pid, custom_engine)
        self.assertTrue(with_head["has_drafter"])
        self.assertEqual(with_head["drafter_meta"]["bytes"], head["bytes"])
        self.assertIsNone(without["drafter_meta"])
        extra = with_head["fit"]["fixed_gib"] - without["fit"]["fixed_gib"]
        self.assertGreater(extra, head["bytes"] / 1024 ** 3 * 0.95)

    def test_a_context_the_user_typed_is_kept_when_it_fits(self) -> None:
        plan = plan_for(self.cfg(context_size=100_000), DENSE, custom_engine)
        self.assertEqual(plan["fit"]["context"], 100_000)
        # A context that has to be fitted still lands on a step.
        tight = plan_for(self.cfg(context_size=250_000), DENSE, custom_engine, card=dict(CARD, mem_free=24000.0))
        self.assertLess(tight["fit"]["context"], 250_000)
        self.assertEqual(tight["fit"]["context"] % config.FIT_STEP, 0)


class TestNeededFiles(unittest.TestCase):
    def test_setup_and_plan_agree_on_the_files_a_start_needs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            for pid in config.PRESETS:
                for mode in config.SPEC_MODES:
                    for override in ("", "none", "mtp_31b_q8", "mtp_12b_q8", "mtp_26b_qat_q8"):
                        for spec_enabled in (True, False):
                            for vision in (False, True):
                                cfg = config.Config(
                                    models_dir=str(Path(tmp) / "models"), scan_dirs=[], spec_mode=mode,
                                    drafter_override=override, spec_enabled=spec_enabled, vision=vision,
                                )
                                lib = cfg.scan_library()
                                resolved = provision.resolve_model_paths(cfg, pid, library=lib)
                                self.assertEqual(
                                    provision.required_artifacts(pid, vision, spec_enabled, override, mode),
                                    provision.needed_artifacts(cfg, pid, resolved),
                                    (pid, mode, override, spec_enabled, vision),
                                )

    def test_ngram_mode_downloads_no_head(self) -> None:
        with_head = provision.required_artifacts(DENSE)
        self.assertEqual(len(with_head), 2)
        for mode in ("ngram-mod", "none"):
            self.assertEqual(provision.required_artifacts(DENSE, spec_mode=mode), with_head[:1], mode)
        self.assertLess(
            provision.preset_download_bytes(DENSE, spec_mode="ngram-mod"), provision.preset_download_bytes(DENSE),
        )
        # A head made for another model width is refused by the start, so it is not downloaded either.
        self.assertEqual(provision.required_artifacts(DENSE, drafter_override="mtp_12b_q8"), with_head[:1])

    def test_a_catalog_card_asks_for_the_files_its_start_loads(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = config.Config(models_dir=str(Path(tmp) / "models"), scan_dirs=[])
            target_key, head_key = provision.required_artifacts(DENSE)
            head = config.ARTIFACTS[head_key]
            # The target is on disk (a small file stands in for it), the head is not.
            path = _write_target(Path(cfg.models_dir) / config.ARTIFACTS[target_key]["local"])
            small = dict(config.ARTIFACTS[target_key], bytes=path.stat().st_size)
            lib = cfg.scan_library()

            def card(**kwargs) -> dict:
                with mock.patch.dict(config.ARTIFACTS, {target_key: small}):
                    rows = config.tailored_catalog(CARD, "cuda", models_dir=Path(cfg.models_dir), library=lib, **kwargs)
                return next(r for r in rows if r["id"] == DENSE)

            with_head = card()
            self.assertFalse(with_head["installed"])
            self.assertEqual(with_head["missing_bytes"], head["bytes"])
            self.assertIn("mtp", with_head["spec_type"])
            # ngram-mod loads no head, so the card neither waits for it nor offers to download it.
            for kwargs in ({"spec_mode": "ngram-mod"}, {"drafter_override": "none"}):
                without = card(**kwargs)
                self.assertTrue(without["installed"], kwargs)
                self.assertEqual(without["missing_bytes"], 0, kwargs)
                self.assertEqual(without["spec_type"], "ngram-mod", kwargs)


class _RangeHandler(http.server.BaseHTTPRequestHandler):
    payload = b""
    ranges: list = []

    def do_GET(self) -> None:  # noqa: N802
        data = type(self).payload
        asked = self.headers.get("Range")
        type(self).ranges.append(asked)
        if asked:
            start = int(asked.split("=")[1].split("-")[0])
            if start >= len(data):
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{len(data)}")
                self.end_headers()
                return
            body = data[start:]
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {start}-{len(data) - 1}/{len(data)}")
        else:
            body = data
            self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *_args) -> None:
        pass


class TestResumedDownloads(unittest.TestCase):
    PAYLOAD = bytes(range(256)) * 40
    GOOD = hashlib.sha256(PAYLOAD).hexdigest()

    @classmethod
    def setUpClass(cls) -> None:
        _RangeHandler.payload = cls.PAYLOAD
        cls.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _RangeHandler)
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()
        cls.url = f"http://127.0.0.1:{cls.server.server_address[1]}/file.gguf"

    @classmethod
    def tearDownClass(cls) -> None:
        cls.server.shutdown()
        cls.server.server_close()

    def setUp(self) -> None:
        _RangeHandler.ranges = []
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.dest = Path(self._tmp.name) / "file.gguf"
        self.part = self.dest.with_name("file.gguf.part")

    def fetch(self, known_size: bool = True) -> None:
        provision.download_file(
            self.url, self.dest, expected_bytes=len(self.PAYLOAD) if known_size else None, expected_sha256=self.GOOD,
        )
        self.assertEqual(self.dest.read_bytes(), self.PAYLOAD)
        self.assertFalse(self.part.exists())

    def test_a_part_file_is_continued(self) -> None:
        self.part.write_bytes(self.PAYLOAD[:3000])
        self.fetch()
        self.assertEqual(_RangeHandler.ranges, ["bytes=3000-"])

    def test_a_complete_part_file_is_verified_without_a_request(self) -> None:
        # Left by a setup that was cancelled while the checksum was computed.
        self.part.write_bytes(self.PAYLOAD)
        self.fetch()
        self.assertEqual(_RangeHandler.ranges, [])

    def test_a_complete_part_file_of_unknown_size_survives_the_416(self) -> None:
        # Engine archives have a pinned checksum and no pinned size: the server answers 416, the checksum decides.
        self.part.write_bytes(self.PAYLOAD)
        self.fetch(known_size=False)
        self.assertEqual(_RangeHandler.ranges, [f"bytes={len(self.PAYLOAD)}-"])

    def test_a_part_file_longer_than_the_file_is_downloaded_again(self) -> None:
        self.part.write_bytes(self.PAYLOAD + b"more")
        self.fetch(known_size=False)
        self.assertEqual(_RangeHandler.ranges, [f"bytes={len(self.PAYLOAD) + 4}-", None])

    def test_a_stale_part_file_is_downloaded_again(self) -> None:
        self.part.write_bytes(b"x" * 3000)
        self.fetch()
        self.assertEqual(_RangeHandler.ranges, ["bytes=3000-", None])

    def test_a_fresh_download_with_the_wrong_checksum_is_not_repeated(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "checksum mismatch"):
            provision.download_file(self.url, self.dest, expected_bytes=len(self.PAYLOAD), expected_sha256="0" * 64)
        self.assertEqual(_RangeHandler.ranges, [None])
        self.assertFalse(self.dest.exists())
        self.assertFalse(self.part.exists())


class TestFilesAlreadyOnDisk(unittest.TestCase):
    CONTENT = b"gemma" * 1000
    ART = {
        "local": "test-file-Q4.gguf", "remote": "test-file-Q4.gguf", "repo": "someone/some-repo", "rev": "main",
        "bytes": len(CONTENT), "sha256": hashlib.sha256(CONTENT).hexdigest(), "role": "target",
    }

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.cfg = config.Config(models_dir=str(Path(self._tmp.name) / "models"), scan_dirs=[])
        self.path = Path(self.cfg.models_dir) / self.ART["local"]
        self.path.parent.mkdir(parents=True)
        patcher = mock.patch.dict(config.ARTIFACTS, {"test_art": self.ART})
        patcher.start()
        self.addCleanup(patcher.stop)

    def verify(self) -> list[str]:
        return provision.verify_artifacts(self.cfg, ["test_art"])

    def test_a_file_with_the_right_name_and_size_is_not_trusted_unchecked(self) -> None:
        wrong = b"gemmb" * 1000
        self.path.write_bytes(wrong)
        self.assertEqual(provision.locate_artifact_path(self.cfg, "test_art"), self.path)  # found by name and size
        problems = self.verify()
        self.assertEqual(len(problems), 1)
        self.assertIn("SHA-256", problems[0])
        self.assertIn(str(self.path), problems[0])
        # It is the user's file: reported, not loaded, not deleted.
        self.assertEqual(self.path.read_bytes(), wrong)
        self.assertFalse(provision.is_verified(self.path, self.ART["sha256"]))
        preset = dict(config.PRESETS[DENSE], target="test_art", drafter=None, mmproj=None)
        with self.assertRaisesRegex(RuntimeError, "SHA-256"):
            with mock.patch.object(provision, "install_llama_cpp"), \
                    mock.patch.dict(config.PRESETS, {"test_preset": preset}):
                provision.provision_preset(self.cfg, "test_preset", library=self.cfg.scan_library())

    def test_a_matching_file_is_hashed_once(self) -> None:
        self.path.write_bytes(self.CONTENT)
        self.assertEqual(self.verify(), [])
        self.assertTrue(provision.is_verified(self.path, self.ART["sha256"]))
        self.assertTrue(str(provision._verified_store()).startswith(tests.isolation.HOME))
        with mock.patch.object(provision, "file_sha256", side_effect=AssertionError("hashed twice")):
            self.assertEqual(self.verify(), [])

        # The result belongs to this very file: new content with the same size is checked again.
        self.path.write_bytes(b"gemmb" * 1000)
        later = self.path.stat().st_mtime + 10
        os.utime(self.path, (later, later))
        self.assertFalse(provision.is_verified(self.path, self.ART["sha256"]))
        self.assertEqual(len(self.verify()), 1)

    def test_a_download_is_not_hashed_a_second_time(self) -> None:
        source = Path(self._tmp.name) / "source.bin"
        source.write_bytes(self.CONTENT)
        with mock.patch.object(provision, "hf_resolve_url", return_value=source.as_uri()):
            got = provision.download_artifact(self.cfg, "test_art")
        self.assertEqual(got, self.path)
        with mock.patch.object(provision, "file_sha256", side_effect=AssertionError("hashed twice")):
            self.assertEqual(self.verify(), [])

    def test_a_file_with_the_catalog_name_and_another_size_is_not_replaced(self) -> None:
        mine = b"my own fine-tune under the same name"
        self.path.write_bytes(mine)
        self.assertIsNone(provision.locate_artifact_path(self.cfg, "test_art"))
        with mock.patch.object(provision, "hf_resolve_url", return_value="http://127.0.0.1:9/never"), \
                mock.patch.object(provision, "download_file", side_effect=AssertionError("must not download")):
            with self.assertRaisesRegex(RuntimeError, "is in the way") as raised:
                provision.download_artifact(self.cfg, "test_art")
        self.assertIn(str(self.path), str(raised.exception))
        self.assertEqual(self.path.read_bytes(), mine)

    def test_a_file_that_appears_during_the_download_is_not_replaced(self) -> None:
        source = Path(self._tmp.name) / "source.bin"
        source.write_bytes(self.CONTENT)
        part = self.path.with_name(self.path.name + ".part")
        stream_to_part = provision._stream_to_part
        for appeared, same in ((b"gemmb" * 1000, False), (self.CONTENT, True)):
            with self.subTest(same=same), mock.patch.dict(provision._CHECKED, clear=True):
                self.path.unlink(missing_ok=True)
                part.unlink(missing_ok=True)

                def stream(url, part_file, *args, **kwargs):
                    stream_to_part(url, part_file, *args, **kwargs)
                    self.path.write_bytes(appeared)  # copied in by hand while the download ran
                    # Two files written within one clock tick would look like one file to the result store.
                    later = time.time() + (20 if same else 10)
                    os.utime(self.path, (later, later))

                with mock.patch.object(provision, "hf_resolve_url", return_value=source.as_uri()), \
                        mock.patch.object(provision, "_stream_to_part", side_effect=stream), \
                        mock.patch.object(provision, "file_sha256", wraps=provision.file_sha256) as hashed:
                    if same:
                        self.assertEqual(provision.download_artifact(self.cfg, "test_art"), self.path)
                    else:
                        with self.assertRaisesRegex(RuntimeError, "is in the way.*SHA-256"):
                            provision.download_artifact(self.cfg, "test_art")
                # The file that appeared is hashed itself; name and size prove nothing.
                self.assertEqual(hashed.call_count, 2)
                self.assertEqual(self.path.read_bytes(), appeared)
                self.assertEqual(provision.is_verified(self.path, self.ART["sha256"]), same)
                self.assertEqual(provision.known_bad(self.path), not same)
                # The finished download is kept while another file is in its place.
                self.assertEqual(part.exists(), not same)

    def test_a_finished_download_never_replaces_a_file(self) -> None:
        part = self.path.with_name(self.path.name + ".part")
        part.write_bytes(self.CONTENT)
        self.path.write_bytes(b"mine")
        with self.assertRaises(provision.TargetExists):
            provision._publish(part, self.path)
        self.assertEqual(self.path.read_bytes(), b"mine")
        self.assertEqual(part.read_bytes(), self.CONTENT)
        self.path.unlink()
        provision._publish(part, self.path)
        self.assertEqual(self.path.read_bytes(), self.CONTENT)
        self.assertFalse(part.exists())

    def test_a_result_is_remembered_when_the_store_cannot_be_written(self) -> None:
        self.path.write_bytes(b"gemmb" * 1000)
        blocker = Path(self._tmp.name) / "a-file-not-a-folder"
        blocker.write_text("x", encoding="utf-8")
        with mock.patch.object(provision, "_verified_store", return_value=blocker / "verified-files.json"), \
                mock.patch.dict(provision._CHECKED, clear=True):
            self.assertEqual(len(self.verify()), 1)
            self.assertTrue(provision.known_bad(self.path))
            with mock.patch.object(provision, "file_sha256", side_effect=AssertionError("hashed twice")):
                self.assertEqual(len(self.verify()), 1)

    def start(self, sup: supervisor.Supervisor, **patches) -> None:
        ready = {"llama_server_ok": True, "llama_server": str(self.path), "missing_models": [], "ready": True}
        defaults = {
            "check_installation": mock.patch.object(provision, "check_installation", return_value=ready),
            "query_once": mock.patch.object(supervisor.gpu, "query_once", return_value=[]),
            "port": mock.patch.object(supervisor, "_port_open", return_value=False),
            "popen": mock.patch.object(supervisor.subprocess, "Popen", side_effect=AssertionError("must not start")),
            "key": mock.patch.object(supervisor.clients, "write_key_file"),
            "version": mock.patch.object(provision, "llama_server_version", return_value="b12910"),
            "kv": mock.patch.object(supervisor, "server_supports_kv_type", return_value=True),
            "device": mock.patch.object(supervisor, "resolve_ggml_device", return_value=None),
        }
        defaults.update(patches)
        with contextlib.ExitStack() as stack:
            for patcher in defaults.values():
                stack.enter_context(patcher)
            sup._run_start()

    def test_the_start_is_blocked_when_a_file_fails_its_checksum(self) -> None:
        self.path.write_bytes(b"gemmb" * 1000)
        preset = dict(config.PRESETS[DENSE], target="test_art", drafter=None, mmproj=None)
        with mock.patch.dict(config.PRESETS, {"test_preset": preset}):
            sup = supervisor.Supervisor(dataclasses.replace(self.cfg, preset="test_preset"), library_provider=self.cfg.scan_library)
            self.start(sup)
        self.assertEqual(sup.state, "blocked")
        self.assertIn("checksum", sup.error["title"])
        self.assertIn(str(self.path), sup.error["detail"])
        self.assertFalse(sup.error["forceable"])
        self.assertEqual(sup.message, "")

    def local_model(self, head_content_ok: bool) -> tuple[config.Config, str, Path]:
        """A local 31B model with an MTP head next to it that has the name and size of a catalog head."""
        library = Path(self._tmp.name) / "library"
        _write_target(library / "gemma-4-31B-it-Q4_K_M.gguf")
        head = _write_mtp_head(library / "mtp-test-head-Q8_0.gguf")
        content = head.read_bytes()
        pinned = hashlib.sha256(content if head_content_ok else content + b"other").hexdigest()
        art = {
            "local": head.name, "remote": head.name, "repo": "someone/some-repo", "rev": "main",
            "bytes": len(content), "sha256": pinned, "role": "drafter", "width": 5376, "spec_type": "draft-mtp",
        }
        patcher = mock.patch.dict(config.ARTIFACTS, {"test_head": art})
        patcher.start()
        self.addCleanup(patcher.stop)
        cfg = config.Config(models_dir=self.cfg.models_dir, scan_dirs=[str(library)])
        pid = provision.local_model_id(cfg.scan_library().targets[0]["path"])
        return dataclasses.replace(cfg, preset=pid), pid, head

    def test_a_head_that_claims_to_be_a_catalog_file_is_checked_before_it_is_paired(self) -> None:
        for matches in (True, False):
            with self.subTest(matches=matches), mock.patch.dict(provision._CHECKED, clear=True):
                cfg, pid, head = self.local_model(head_content_ok=matches)
                self.assertEqual(provision.claimed_artifact(head), "test_head")
                before = provision.resolve_model_paths(cfg, pid, library=cfg.scan_library())
                self.assertEqual(before["drafter_path"], head)  # paired by Gemma Station, not picked by the user
                self.assertTrue(before["drafter_opportunistic"])
                commands: list[dict] = []

                def build(*_args, resolved, **_kwargs):
                    commands.append(resolved)
                    raise OSError("stop here: the command is all this test looks at")

                sup = supervisor.Supervisor(cfg, library_provider=cfg.scan_library)
                self.start(sup, build=mock.patch.object(supervisor, "build_command", side_effect=build))
                self.assertEqual(len(commands), 1)
                if matches:
                    self.assertEqual(commands[0]["drafter_path"], head)
                    self.assertEqual(sup.warnings, [])
                else:
                    self.assertIsNone(commands[0]["drafter_path"])
                    self.assertEqual(commands[0]["spec_type"], "ngram-mod")
                    self.assertEqual(len([w for w in sup.warnings if head.name in w and "not paired" in w]), 1)
                    # From now on it is skipped without hashing it again: in the plan and on the model cards.
                    lib = cfg.scan_library()
                    with mock.patch.object(provision, "file_sha256", side_effect=AssertionError("hashed twice")):
                        after = provision.resolve_model_paths(cfg, pid, library=lib)
                    self.assertIsNone(after["drafter_path"])
                    self.assertEqual(len(after["rejected"]), 1)
                    self.assertEqual(lib.compatible_drafters(5376, "gemma-4-31B-it-Q4_K_M.gguf"), [])
                    self.assertEqual(len(lib.compatible_drafters(5376, "gemma-4-31B-it-Q4_K_M.gguf", include_rejected=True)), 1)
                    self.assertEqual(head.read_bytes()[:4], b"GGUF")  # the user's file is left alone

    def test_every_paired_head_that_fails_its_check_is_left_out(self) -> None:
        # Many more files than any fixed number of rounds: each one is checked, left out, and the next one paired.
        with mock.patch.dict(provision._CHECKED, clear=True):
            cfg, _pid, head = self.local_model(head_content_ok=False)
            heads = [head]
            arts = {}
            for number in range(11):
                extra = _write_mtp_head(head.with_name(f"mtp-test-head-{number:02d}-Q8_0.gguf"))
                heads.append(extra)
                arts[f"test_head_{number:02d}"] = dict(
                    config.ARTIFACTS["test_head"], local=extra.name, remote=extra.name, bytes=extra.stat().st_size,
                    sha256="0" * 64,
                )
            commands: list[dict] = []

            def build(*_args, resolved, **_kwargs):
                commands.append(resolved)
                raise OSError("stop here: the command is all this test looks at")

            with mock.patch.dict(config.ARTIFACTS, arts):
                sup = supervisor.Supervisor(cfg, library_provider=cfg.scan_library)
                self.start(sup, build=mock.patch.object(supervisor, "build_command", side_effect=build))
            self.assertEqual(len(commands), 1)  # not blocked: the start went on to the engine command
            self.assertIsNone(commands[0]["drafter_path"])
            self.assertEqual(commands[0]["spec_type"], "ngram-mod")
            for file in heads:
                self.assertEqual(len([w for w in sup.warnings if file.name in w and "not paired" in w]), 1, file.name)

    def test_a_stop_during_the_checksum_never_reaches_the_engine(self) -> None:
        cfg, _pid, _head = self.local_model(head_content_ok=True)
        sup = supervisor.Supervisor(cfg, library_provider=cfg.scan_library)
        hashing, release = threading.Event(), threading.Event()

        def slow_hash(_path, cancel_event=None) -> str:
            hashing.set()
            release.wait(10)
            if cancel_event is not None and cancel_event.is_set():
                raise provision.DownloadCancelled()
            return "0" * 64

        popen = mock.patch.object(supervisor.subprocess, "Popen", side_effect=AssertionError("must not start"))
        with mock.patch.object(provision, "file_sha256", side_effect=slow_hash), popen as spawned, \
                mock.patch.dict(provision._CHECKED, clear=True):
            self.assertTrue(sup.start())
            self.assertTrue(hashing.wait(10))
            self.assertEqual(sup.state, "preflight")
            self.assertIn("Verifying", sup.message)
            sup.stop()
            self.assertEqual(sup.state, "stopped")
            release.set()
            for thread in threading.enumerate():
                if thread.name == "server-start":
                    thread.join(10)
            spawned.assert_not_called()
        self.assertEqual(sup.state, "stopped")
        self.assertIsNone(sup.error)
        self.assertEqual(sup.message, "Stopped")

    def test_a_projector_that_failed_its_checksum_is_left_out_of_plan_and_start(self) -> None:
        cfg, pid, _head = self.local_model(head_content_ok=True)
        cfg = dataclasses.replace(cfg, vision=True)
        projector = _write_gguf(Path(cfg.scan_dirs[0]) / "mmproj-test-F16.gguf", [
            ("general.architecture", 8, _gguf_string("clip")),
            ("clip.projector_type", 8, _gguf_string("gemma4")),
            ("clip.has_vision_encoder", 7, struct.pack("<?", True)),
        ])
        art = {
            "local": projector.name, "remote": projector.name, "repo": "someone/some-repo", "rev": "main",
            "bytes": projector.stat().st_size, "sha256": "0" * 64, "role": "mmproj",
        }
        commands: list[dict] = []

        def build(*_args, resolved, **_kwargs):
            commands.append(resolved)
            raise OSError("stop here: the command is all this test looks at")

        with mock.patch.dict(config.ARTIFACTS, {"test_projector": art}), mock.patch.dict(provision._CHECKED, clear=True):
            before = provision.resolve_model_paths(cfg, pid, library=cfg.scan_library())
            self.assertEqual(before["mmproj_path"], projector)  # paired because it lies next to the model
            self.assertTrue(before["mmproj_auto"])
            self.assertEqual(before["rejected"], [])
            # Until the first start has checked them, the preview says which files its plan still depends on.
            from gemma_station.app import describe_plan
            self.assertEqual(sorted(before["unchecked"]), sorted([_head.name, projector.name]))
            with mock.patch.object(supervisor, "engine_has_kv", return_value=True):
                early = supervisor.plan_fit(cfg, pid, before, CARD, [CARD], "cuda", preview=True)
            pending = [n["text"] for n in describe_plan(early, cfg, pid, before, CARD)["notes"] if "Not checked yet" in n["text"]]
            self.assertEqual(len(pending), 1)
            self.assertIn(projector.name, pending[0])
            for outcome in ("blocks the start", "is left out", "loaded with a warning"):
                self.assertIn(outcome, pending[0])  # what a mismatch does depends on whose file it is
            text_only = dataclasses.replace(cfg, vision=False)  # a projector that is not loaded is not checked
            self.assertEqual(
                provision.resolve_model_paths(text_only, pid, library=cfg.scan_library())["unchecked"], [_head.name],
            )
            sup = supervisor.Supervisor(cfg, library_provider=cfg.scan_library)
            self.start(sup, build=mock.patch.object(supervisor, "build_command", side_effect=build))
            self.assertIsNone(commands[0]["mmproj_path"])
            self.assertEqual(len([w for w in sup.warnings if projector.name in w and "not loaded" in w]), 1)
            # The settings preview resolves the same way from now on, so it plans without the projector too.
            lib = cfg.scan_library()
            with mock.patch.object(provision, "file_sha256", side_effect=AssertionError("hashed twice")):
                after = provision.resolve_model_paths(cfg, pid, library=lib)
            self.assertIsNone(after["mmproj_path"])
            self.assertEqual(after["rejected"], commands[0]["rejected"])
            self.assertIsNone(lib.find_mmproj_for(after["target_path"]))
            self.assertEqual(lib.find_mmproj_for(after["target_path"], include_rejected=True)["path"], str(projector))
            self.assertEqual(after["unchecked"], [])  # every result is remembered
            with mock.patch.object(supervisor, "engine_has_kv", return_value=True):
                plan = supervisor.plan_fit(cfg, pid, after, CARD, [CARD], "cuda", preview=True)
            notes = [n["text"] for n in describe_plan(plan, cfg, pid, after, CARD)["notes"]]
            self.assertEqual(len([n for n in notes if projector.name in n and "not loaded" in n]), 1)
            self.assertEqual([n for n in notes if "Not checked yet" in n], [])
            self.assertEqual(projector.read_bytes()[:4], b"GGUF")  # the user's file is left alone

            # With Fit context off the preview computes the numbers itself. It counts vision as the start does.
            unfitted = dataclasses.replace(cfg, fit_context=False)
            seen: list[dict] = []

            def fit(*_args, **kwargs):
                seen.append(kwargs)
                return None

            from gemma_station import app as station_app
            with mock.patch.object(supervisor, "engine_has_kv", return_value=True), \
                    mock.patch.object(station_app, "fit_context", side_effect=fit):
                for files in (before, after):
                    plan = supervisor.plan_fit(unfitted, pid, files, CARD, [CARD], "cuda", preview=True)
                    self.assertFalse(plan["fitted"])
                    describe_plan(plan, unfitted, pid, files, CARD)
            self.assertEqual([call["vision"] for call in seen], [True, False])
            self.assertIsNotNone(seen[0]["mmproj_meta"])
            self.assertIsNone(seen[1]["mmproj_meta"])

    def test_a_stop_before_the_spawn_starts_no_engine(self) -> None:
        cfg, _pid, _head = self.local_model(head_content_ok=True)
        sup = supervisor.Supervisor(cfg, library_provider=cfg.scan_library)
        spawned = mock.Mock()

        def build(*_args, **_kwargs):
            sup.stop()  # every check has passed; the spawn is next
            return ["llama-server"], {}

        with mock.patch.dict(provision._CHECKED, clear=True):
            self.start(
                sup,
                popen=mock.patch.object(supervisor.subprocess, "Popen", new=spawned),
                build=mock.patch.object(supervisor, "build_command", side_effect=build),
            )
        spawned.assert_not_called()
        self.assertEqual((sup.state, sup.message, sup.error), ("stopped", "Stopped", None))
        self.assertIsNone(sup._process)

    def test_a_stop_during_the_spawn_ends_that_engine(self) -> None:
        cfg, _pid, _head = self.local_model(head_content_ok=True)
        sup = supervisor.Supervisor(cfg, library_provider=cfg.scan_library)
        ended = threading.Event()
        seen: dict = {}

        class Engine:
            terminated = False
            stdout = iter(lambda: "" if ended.wait(10) else "", "")  # no output; ends when the process ends

            def poll(self):
                return 1 if ended.is_set() else None

            def terminate(self):
                self.terminated = True
                ended.set()

            kill = terminate

            def wait(self, timeout=None):
                ended.wait(10)
                return 1

        engine = Engine()

        def spawn(*_args, **_kwargs):
            seen["stopper"] = threading.Thread(target=sup.stop)
            seen["stopper"].start()
            time.sleep(0.3)  # stop() now waits for the lock that is held while the engine is spawned
            seen["state_during_spawn"] = sup.state
            return engine

        with mock.patch.dict(provision._CHECKED, clear=True):
            self.start(
                sup,
                popen=mock.patch.object(supervisor.subprocess, "Popen", side_effect=spawn),
                build=mock.patch.object(supervisor, "build_command", return_value=(["llama-server"], {})),
            )
        seen["stopper"].join(10)
        self.assertEqual(seen["state_during_spawn"], "starting")  # the stop could not get in between
        self.assertTrue(engine.terminated)  # ... and then found the engine and ended it
        self.assertEqual((sup.state, sup.error), ("stopped", None))
        self.assertIsNone(sup._process)

    def test_a_stop_that_outlives_its_start_leaves_the_next_start_alone(self) -> None:
        sup = supervisor.Supervisor(self.cfg, library_provider=self.cfg.scan_library)
        waiting, release = threading.Event(), threading.Event()

        class Engine:
            exited = False

            def poll(self):
                return 0 if self.exited else None

            def terminate(self):
                self.exited = True  # the process ends at once ...

            kill = terminate

            def wait(self, timeout=None):
                waiting.set()
                release.wait(10)  # ... but the stop that waits for it is slow to hear of it
                return 0

        sup._process = Engine()
        sup.state = "ready"
        first = threading.Thread(target=sup.stop)
        first.start()
        self.assertTrue(waiting.wait(10))
        self.assertEqual(sup.state, "stopping")
        sup.stop()  # a second stop finds the process gone
        self.assertEqual(sup.state, "stopped")
        with mock.patch.object(supervisor.Supervisor, "_run_start"):  # the worker of the new start is not the point
            self.assertTrue(sup.start())
        self.assertEqual(sup.state, "preflight")
        release.set()
        first.join(10)
        self.assertFalse(first.is_alive())
        self.assertEqual((sup.state, sup.message), ("preflight", ""))

    def test_a_worker_whose_engine_ends_after_a_newer_start_leaves_that_start_alone(self) -> None:
        cfg, _pid, _head = self.local_model(head_content_ok=True)
        sup = supervisor.Supervisor(cfg, library_provider=cfg.scan_library)
        ended, in_final_wait, release = threading.Event(), threading.Event(), threading.Event()

        class Engine:
            stdout = iter(lambda: "" if ended.wait(10) else "", "")  # no output; ends when the process ends

            def poll(self):
                return 1 if ended.is_set() else None

            def terminate(self):
                ended.set()

            kill = terminate

            def wait(self, timeout=None):
                ended.wait(10)
                if timeout is None:  # the worker reads the exit code; stop() waits with a timeout
                    in_final_wait.set()
                    release.wait(10)
                return 1

        real_run = supervisor.Supervisor._run_start
        spawned = threading.Event()

        def spawn(*_args, **_kwargs):
            spawned.set()
            return Engine()

        def user() -> None:
            self.assertTrue(spawned.wait(10))
            sup.stop()
            self.assertTrue(in_final_wait.wait(10))  # the old worker has not finished yet
            with mock.patch.object(supervisor.Supervisor, "_run_start"):
                seen["accepted"] = sup.start()
            seen["state"] = sup.state
            release.set()

        seen: dict = {}
        clicks = threading.Thread(target=user)
        clicks.start()
        with mock.patch.dict(provision._CHECKED, clear=True):
            ready = {"llama_server_ok": True, "llama_server": str(self.path), "missing_models": [], "ready": True}
            with contextlib.ExitStack() as stack:
                for patcher in (
                    mock.patch.object(provision, "check_installation", return_value=ready),
                    mock.patch.object(supervisor.gpu, "query_once", return_value=[]),
                    mock.patch.object(supervisor, "_port_open", return_value=False),
                    mock.patch.object(supervisor.subprocess, "Popen", side_effect=spawn),
                    mock.patch.object(supervisor.clients, "write_key_file"),
                    mock.patch.object(provision, "llama_server_version", return_value="b12910"),
                    mock.patch.object(supervisor, "server_supports_kv_type", return_value=True),
                    mock.patch.object(supervisor, "resolve_ggml_device", return_value=None),
                    mock.patch.object(supervisor, "build_command", return_value=(["llama-server"], {})),
                ):
                    stack.enter_context(patcher)
                real_run(sup)  # the worker of the first start, in this thread
        clicks.join(10)
        self.assertFalse(clicks.is_alive())
        self.assertEqual((seen["accepted"], seen["state"]), (True, "preflight"))
        self.assertEqual((sup.state, sup.message, sup.error), ("preflight", "", None))
        self.assertIsNone(sup._process)  # the ended engine is forgotten; the new start has none yet

    def test_a_worker_that_was_stopped_or_replaced_changes_nothing(self) -> None:
        sup = supervisor.Supervisor(self.cfg, library_provider=self.cfg.scan_library)
        mine = sup._start_cancel
        sup._worker.cancel = mine  # this thread plays the worker of the current start
        self.addCleanup(setattr, sup._worker, "cancel", None)
        sup._warn("a warning of this start")
        self.assertEqual(sup.warnings, ["a warning of this start"])

        def late_calls() -> None:
            sup._warn("late")
            sup._block("late", [{"label": "x", "ok": False, "detail": "late"}])
            sup._fail("late", "late")
            sup._enter_phase(3)
            sup.mark_ready()
            with mock.patch.object(supervisor, "http_get", return_value=(200, b"")):
                self.assertFalse(sup.check_external())

        for how in ("stopped", "replaced"):
            with self.subTest(how=how):
                if how == "stopped":
                    sup.state = "preflight"
                    sup.stop()
                    expected = "stopped"
                else:
                    sup.state = "stopped"
                    with mock.patch.object(supervisor.threading, "Thread"):  # the newer start never runs here
                        self.assertTrue(sup.start())
                    self.assertIsNot(sup._start_cancel, mine)
                    expected = "preflight"
                phase = sup._phase_index
                late_calls()
                self.assertEqual((sup.state, sup.error, sup.external), (expected, None, False))
                self.assertNotIn("late", sup.warnings)
                self.assertEqual(sup._phase_index, phase)

    @property
    def engine_dir(self) -> Path:
        """Where this test's station keeps the engine it installs."""
        return Path(self._tmp.name) / "bin" / "b12910-test"

    def crash(self, cfg: config.Config, server: Path, lines: tuple[str, ...] = (), code: int = 0xC0000135 - (1 << 32)):
        """A start whose engine ends at once: with this exit code, after printing these lines."""
        sup = supervisor.Supervisor(cfg, library_provider=cfg.scan_library)
        engine = mock.Mock()
        engine.stdout = iter(lines)
        engine.wait.return_value = engine.poll.return_value = code
        ready = {"llama_server_ok": True, "llama_server": str(server), "missing_models": [], "ready": True}
        with mock.patch.dict(provision._CHECKED, clear=True):
            sup.state = "preflight"
            self.start(
                sup,
                check_installation=mock.patch.object(provision, "check_installation", return_value=ready),
                own=mock.patch.object(provision, "backend_bin_dir", return_value=self.engine_dir),
                popen=mock.patch.object(supervisor.subprocess, "Popen", return_value=engine),
                build=mock.patch.object(supervisor, "build_command", return_value=(["llama-server"], {})),
                kv=mock.patch.object(supervisor, "server_supports_kv_type", return_value=False),
            )
        return sup

    def test_a_crash_is_explained_by_its_exit_code_not_by_a_plan_warning(self) -> None:
        cfg, _pid, _head = self.local_model(head_content_ok=True)
        cfg = dataclasses.replace(cfg, kv_cache="nvfp4/nvfp4")
        own = self.engine_dir
        sup = self.crash(cfg, own / "llama-server.exe")  # a missing DLL ends the process before it prints anything
        self.assertTrue([w for w in sup.warnings if "nvfp4" in w])  # the plan had something to say
        self.assertEqual(sup.state, "failed")
        self.assertIn("DLL", sup.error["detail"])
        self.assertIn(f"Rename {own} and restart", sup.error["detail"])
        self.assertIn("offers to download one in the setup plan", sup.error["detail"])
        self.assertNotIn("delete", sup.error["detail"].lower())  # the folder may hold a build placed by hand

    def test_the_way_out_of_a_broken_engine_depends_on_whose_engine_it_is(self) -> None:
        cfg, _pid, _head = self.local_model(head_content_ok=True)
        own = self.engine_dir
        elsewhere = Path(self._tmp.name) / "my-llama" / "llama-server.exe"

        mine = self.crash(dataclasses.replace(cfg, llama_server_bin=str(elsewhere)), elsewhere).error["detail"]
        self.assertIn(str(elsewhere), mine)
        self.assertIn("--llama-bin", mine)  # the way back to the engines Gemma Station finds itself
        self.assertNotIn("delete", mine.lower())  # nothing of the user's is named for deletion
        self.assertIn("on PATH", mine)  # ... which need not be the one it installs
        self.assertIn("when it finds none, offers to download one in the setup plan", mine)

        # A ROCm build is placed by hand. Gemma Station never downloads one, so it promises no download.
        rocm_dir = provision.backend_bin_dir(cfg, "rocm")
        for text in (
            supervisor.engine_recovery(cfg, "rocm", rocm_dir / "llama-server"),
            supervisor.engine_recovery(dataclasses.replace(cfg, llama_server_bin=str(elsewhere)), "rocm", elsewhere),
        ):
            self.assertIn("ROCm", text)
            self.assertNotIn("delete", text.lower())
            self.assertNotIn("setup plan", text)
            self.assertNotIn("download one", text)

        found = self.crash(cfg, elsewhere).error["detail"]  # from PATH or a sibling station
        self.assertIn(str(elsewhere), found)
        self.assertNotIn("delete", found.lower())
        self.assertNotIn("setup plan", found)

        # Linux reports a missing library in a line of output and exits with a plain code.
        line = "llama-server: error while loading shared libraries: libcudart.so.13: cannot open shared object file"
        linux = self.crash(cfg, own / "llama-server", lines=(line,), code=127).error["detail"]
        self.assertIn("could not load a library", linux)
        self.assertIn(str(own), linux)
        self.assertIn("offers to download one in the setup plan", linux)
        self.assertNotIn("delete", linux.lower())
        other = self.crash(cfg, elsewhere, lines=(line,), code=127).error["detail"]
        self.assertIn("could not load a library", other)
        self.assertNotIn("delete", other.lower())

    def test_a_file_that_cannot_be_read_fails_the_start(self) -> None:
        cfg, _pid, head = self.local_model(head_content_ok=True)
        sup = supervisor.Supervisor(cfg, library_provider=cfg.scan_library)
        denied = PermissionError(13, "Permission denied", str(head))
        with mock.patch.object(provision, "file_sha256", side_effect=denied), \
                mock.patch.dict(provision._CHECKED, clear=True):
            sup.state = "preflight"  # what start() sets before the worker runs
            self.start(sup)
        self.assertEqual(sup.state, "failed")
        self.assertIn("could not access a file", sup.error["title"])
        self.assertIn(head.name, sup.error["detail"])
        self.assertEqual(sup.message, "")

    def test_an_error_after_the_engine_started_does_not_leave_it_running(self) -> None:
        cfg, _pid, _head = self.local_model(head_content_ok=True)
        sup = supervisor.Supervisor(cfg, library_provider=cfg.scan_library)
        proc = mock.Mock()
        proc.stdout = iter(["a line\n"])
        proc.poll.return_value = None
        with mock.patch.object(sup, "_parse_slot_line", side_effect=RuntimeError("boom")), \
                mock.patch.dict(provision._CHECKED, clear=True):
            self.start(
                sup,
                popen=mock.patch.object(supervisor.subprocess, "Popen", return_value=proc),
                build=mock.patch.object(supervisor, "build_command", return_value=(["llama-server"], {})),
            )
        proc.kill.assert_called_once()
        self.assertEqual(sup.state, "failed")
        self.assertIn("boom", sup.error["detail"])
        self.assertIsNone(sup._process)


class TestEngineInstall(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self.cfg = config.Config(models_dir=str(self.root / "models"), scan_dirs=[])
        self.bin = self.root / "bin"
        self.bin.mkdir()
        for patcher in (
            mock.patch.object(config.Config, "resolved_bin_dir", lambda _self: self.bin),
            mock.patch.object(provision.shutil, "which", return_value=None),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)
        self.target = provision.backend_bin_dir(self.cfg, "vulkan")

    def asset(self, name: str, files: dict[str, bytes] | None) -> tuple[str, str]:
        source = self.root / "served" / name
        source.parent.mkdir(exist_ok=True)
        if files is None:
            source.write_bytes(b"this is not an archive")
        else:
            with zipfile.ZipFile(source, "w") as zf:
                for inner, data in files.items():
                    zf.writestr(inner, data)
        return source.as_uri(), name

    def install(self, assets: list[tuple[str, str]]) -> Path:
        pins = {name: hashlib.sha256(Path(self.root / "served" / name).read_bytes()).hexdigest() for _u, name in assets}
        with mock.patch.object(provision, "llama_release_assets", return_value=assets), \
                mock.patch.dict(provision.ENGINE_SHA256, pins):
            return provision.install_llama_cpp(self.cfg, backend="vulkan")

    def test_an_install_that_fails_halfway_leaves_no_engine(self) -> None:
        good = self.asset("engine.zip", {f"build/bin/{EXE}": b"server", "build/bin/lib.dll": b"lib"})
        broken = self.asset("runtime.zip", None)
        with self.assertRaises(zipfile.BadZipFile):
            self.install([good, broken])
        # The first archive was unpacked, yet nothing of it is where a start looks for the engine.
        self.assertFalse(self.target.exists())
        self.assertFalse(self.target.with_name(self.target.name + ".partial").exists())
        self.assertIsNone(provision.find_llama_server(self.cfg, backend="vulkan"))

    def test_a_complete_install_keeps_what_a_leftover_folder_held(self) -> None:
        self.target.mkdir(parents=True)
        (self.target / "leftover.txt").write_text("from an interrupted setup", encoding="utf-8")
        said: list[str] = []
        assets = [self.asset("engine.zip", {f"build/bin/{EXE}": b"server"})]
        pins = {name: hashlib.sha256((self.root / "served" / name).read_bytes()).hexdigest() for _u, name in assets}
        with mock.patch.object(provision, "llama_release_assets", return_value=assets), \
                mock.patch.dict(provision.ENGINE_SHA256, pins):
            server = provision.install_llama_cpp(self.cfg, backend="vulkan", progress=said.append)
        self.assertEqual(server, self.target / "build" / "bin" / EXE)
        self.assertEqual(server.read_bytes(), b"server")
        # The new engine is complete and on its own; what was there before is kept under another name.
        kept = self.target.with_name(self.target.name + ".old")
        self.assertFalse((self.target / "leftover.txt").exists())
        self.assertEqual((kept / "leftover.txt").read_text(encoding="utf-8"), "from an interrupted setup")
        self.assertTrue([line for line in said if kept.name in line])
        self.assertFalse(self.target.with_name(self.target.name + ".partial").exists())
        self.assertEqual(sorted(p.name for p in self.bin.iterdir()), [self.target.name, kept.name])  # archives are removed
        self.assertEqual(provision.find_llama_server(self.cfg, backend="vulkan"), server)

    def test_setting_a_folder_aside_deletes_nothing(self) -> None:
        folder = self.bin / "engine"
        self.assertIsNone(provision._set_aside(folder))  # nothing there
        folder.mkdir()
        self.assertIsNone(provision._set_aside(folder))  # an empty folder holds nothing to keep
        self.assertFalse(folder.exists())
        for number, name in ((1, "engine.old"), (2, "engine.old-2")):
            folder.mkdir()
            (folder / "file.txt").write_text(str(number), encoding="utf-8")
            self.assertEqual(provision._set_aside(folder), self.bin / name)
            self.assertFalse(folder.exists())
        self.assertEqual((self.bin / "engine.old" / "file.txt").read_text(encoding="utf-8"), "1")
        self.assertEqual((self.bin / "engine.old-2" / "file.txt").read_text(encoding="utf-8"), "2")


def _tar(path: Path, members: list[tuple[tarfile.TarInfo, bytes]]) -> Path:
    with tarfile.open(path, "w:gz") as tf:
        for info, data in members:
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data) if data else None)
    return path


class TestTarExtraction(unittest.TestCase):
    """Python 3.10.11 has no `filter="data"`; the engine archives for Linux are tar files."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)

    def test_an_archive_unpacks_with_and_without_the_data_filter(self) -> None:
        folder = tarfile.TarInfo("build/bin")
        folder.type = tarfile.DIRTYPE
        archive = _tar(self.root / "engine.tar.gz", [
            (folder, b""), (tarfile.TarInfo("build/bin/llama-server"), b"server"),
        ])
        modes = [False] + ([True] if hasattr(tarfile, "data_filter") else [])
        for with_filter in modes:
            target = self.root / f"out-{with_filter}"
            with mock.patch.object(provision, "_TAR_DATA_FILTER", with_filter):
                provision._extract_archive(archive, target)
            self.assertEqual((target / "build" / "bin" / "llama-server").read_bytes(), b"server", with_filter)

    def test_an_entry_that_leaves_the_target_folder_is_refused(self) -> None:
        link = tarfile.TarInfo("build/escape")
        link.type = tarfile.SYMTYPE
        link.linkname = "../../outside"
        for name, members in (
            ("dotdot", [(tarfile.TarInfo("../evil.txt"), b"evil")]),
            ("link", [(link, b"")]),
        ):
            archive = _tar(self.root / f"{name}.tar.gz", members)
            target = self.root / f"out-{name}" / "engine"
            with mock.patch.object(provision, "_TAR_DATA_FILTER", False):
                with self.assertRaisesRegex(RuntimeError, "outside the target folder"):
                    provision._extract_archive(archive, target)
            self.assertFalse((target.parent / "evil.txt").exists())
            self.assertEqual(list(target.iterdir()), [])


class TestNumbersOutOfRange(unittest.TestCase):
    def test_a_huge_number_is_a_field_error_not_a_crash(self) -> None:
        cfg = config.Config(mock=True, scan_dirs=[])
        _merged, error, field = settings.validate(cfg, settings.values(cfg), {"temp": 10 ** 400})
        self.assertEqual(field, "temp")
        self.assertIn("out of range", error)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "gemma-station.json"
            path.write_text('{"temp": 1' + "0" * 400 + "}", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "temp"):
                config.load_config(str(path))


if __name__ == "__main__":
    unittest.main()
