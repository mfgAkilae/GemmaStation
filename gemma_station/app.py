"""Gemma Station: dashboard HTTP API, pollers, local Gemma 4 library manager, updater, window lifecycle and CLI.

Detects the physical GPUs (NVIDIA, AMD, Intel), scans the configured local GGUF folders
(Artemis v1.2, Sprinkle Vanilla, Heretic, official Gemma 4 and MTP drafters are used in place,
not copied), fits context and KV cache to VRAM, picks the Gemma 4 tuning profile, and serves
the live dashboard.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import os
import secrets
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import webbrowser
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from . import __version__, clients, installer, metrics, provision, settings, updater
from .config import (
    ARTIFACTS,
    CONTEXT_CHOICES,
    DRAFT_SAMPLING_MODES,
    KV_BYTES_PER_ELEMENT,
    KV_CACHE_CHOICES,
    LLAMA_CPP_TAG,
    LOCAL_HOST,
    MODEL_ID,
    MODEL_SUBTITLE,
    MODEL_TITLE,
    NATIVE_MAX_CONTEXT,
    PRESETS,
    REASONING_MODES,
    SPEC_MODES,
    SUBAGENT_MODEL_ID,
    TEMPLATE_MODES,
    TUNING_PROFILES,
    VALID_BACKENDS,
    VALID_TUNING_PROFILES,
    Config,
    breaks_mtp_drafter,
    data_dir,
    fit_context,
    geometry_for_preset,
    is_blackwell,
    kv_bytes_per_token,
    load_config,
    resolve_backend,
    resource_path,
    save_settings,
    settings_path,
    tailored_catalog,
)
from .gguf_meta import LocalLibrary, inspect_gguf, local_model_id
from .gpu import GpuMonitor, free_without_model, query_once, select_relevant_gpu
from .gpu import short_name as gpu_short_name
from .mock import MockEngine, MockGpuMonitor
from .setup import Setup, uninstall_message
from .supervisor import (
    NO_DRAFTER_NOTE, SPLIT_NOTE, Supervisor, build_command, http_get, kv_card, plan_fit, resolve_ggml_device,
)

LOG = logging.getLogger("gemma-station")
SAMPLE_SECONDS = 1.0
HISTORY = 1800  # 30 minutes
MAX_BODY = 64 * 1024
LIBRARY_CACHE_TTL = 25.0
OTHER_BROWSERS = ("firefox", "zen-browser", "epiphany", "xdg-open")


def describe_plan(plan: dict, config: Config, preset_name: str, resolved: dict, card: dict | None) -> dict:
    """The plan of `plan_fit` as the settings window shows it: numbers for the VRAM bar and plain sentences."""
    target_ctx = int(plan["target_ctx"])
    fit = plan["fit"]
    second = plan["second"]
    notes: list[dict] = []

    def note(tone: str, text: str) -> None:
        notes.append({"tone": tone, "text": text})

    out = {
        "ok": True,
        "fitted": bool(plan["fitted"]),
        "fits": fit is not None,
        "target_context": target_ctx,
        "context": int(fit["context"]) if fit else target_ctx,
        "kv": f"{fit['kv_k']}/{fit['kv_v']}" if fit else f"{plan['kv_k']}/{plan['kv_v']}",
        "kv_auto": not plan["kv_explicit"],
        "drafter": bool(plan["has_drafter"] and not plan["drafter_reason"]),
        "gpu": gpu_short_name(card) if card else "",
        "second_gpu": gpu_short_name(second) if second else "",
        "free_gib": round(float(plan["free_mib"]) / 1024, 2) if plan["free_mib"] else None,
        "total_gib": None,
        "fixed_gib": None,
        "kv_gib": None,
        "needed_gib": None,
        "notes": notes,
    }
    if card and card.get("mem_total"):
        total = float(card["mem_total"]) + (float(second.get("mem_total") or 0) if second else 0.0)
        out["total_gib"] = round(total / 1024, 2)

    if not plan["fitted"]:
        # Nothing is fitted: show what the full context costs with the format Auto falls back to.
        fit = fit_context(
            1e9, preset_name, max_context=target_ctx, vision=plan["vision"],
            kv_override=(plan["kv_k"], plan["kv_v"]), kv_explicit=True, slots=max(1, int(config.slots)),
            spec_enabled=plan["has_drafter"], local_meta=resolved.get("target_meta"),
            drafter_meta=plan["drafter_meta"] if plan["has_drafter"] else None,
            mmproj_meta=resolved.get("mmproj_meta") if plan["vision"] else None, card=card,
        )
        out["fits"] = fit is not None
        if card is None or card.get("mem_free") is None:
            note("info", "No GPU memory reading, so the context is not fitted to the free VRAM.")
        else:
            note("warn", "Fit context is off: the model starts with this context even if it does not fit the VRAM.")
    if fit:
        out.update(fixed_gib=fit["fixed_gib"], kv_gib=fit["kv_gib"], needed_gib=fit["needed_gib"])

    if plan["fitted"] and fit is None:
        note("bad", f"{resolved['short']} does not fit the free VRAM, not even with the smallest context.")
    elif plan["fitted"]:
        if out["context"] < target_ctx and plan["context_explicit"]:
            note("warn", f"The context is lowered from {target_ctx:,} to {out['context']:,} tokens, the most that fits the free VRAM.")
        elif out["context"] < target_ctx:
            note("info", f"{out['context']:,} tokens is the most that fits the free VRAM; the default for this model is {target_ctx:,}.")
        if fit.get("kv_downgraded"):
            note("info", f"KV cache {out['kv']}: the most precise format that holds {out['context']:,} tokens.")
    if plan["kv_note"]:
        note("warn", plan["kv_note"])
    for text in resolved.get("rejected") or []:
        note("warn", text)
    unchecked = resolved.get("unchecked") or []
    if unchecked:
        names = ", ".join(unchecked)
        note(
            "info",
            f"Not checked yet: {names}. The next start compares {'it' if len(unchecked) == 1 else 'them'} with the "
            "pinned SHA-256 checksum (once per file). A catalog file that does not match blocks the start, a "
            "file Gemma Station paired on its own is left out, and a file you picked yourself is loaded with a "
            "warning.",
        )
    if plan["use_second"]:
        note("info", f"{plan['split_reason']}: spread over {out['gpu']} and {out['second_gpu']}. {SPLIT_NOTE}")
    if plan["drafter_reason"]:
        note("warn", f"{plan['drafter_reason']}: it starts with ngram-mod instead. {NO_DRAFTER_NOTE}")
    if (
        plan["kv_explicit"] and out["drafter"] and "draft-mtp" in (resolved.get("spec_type") or "")
        and breaks_mtp_drafter(plan["kv_k"], plan["kv_v"], card)
    ):
        note("warn", f"FP8 KV breaks the MTP drafter on {out['gpu']}. Pick Auto or q8_0/nvfp4.")
    if plan["kv_explicit"] and "nvfp4" in (plan["kv_k"], plan["kv_v"]) and card and not is_blackwell(card):
        note("warn", f"NVFP4 KV runs at about half speed on {out['gpu']}. Pick Auto or q4_0/q4_0.")
    return out


class Station:
    def __init__(self, config: Config, supervisor=None, gpu_monitor=None) -> None:
        self.config = config
        if config.agents_kept and config.register_clients and not config.mock:
            # No agent choice made in this version yet: keep the agents an earlier version entered the model
            # in, add none. A list saved by 0.1.0 narrows that further (an agent switched off there stays off).
            config.agents = clients.kept_agents(config.agents_legacy)
        self.token = secrets.token_urlsafe(24)
        self._lib_lock = threading.Lock()
        self._lib_scan_lock = threading.Lock()
        self._lib_cache: LocalLibrary | None = None
        self._lib_time: float = 0.0
        self._lib_refreshing: bool = False
        self.supervisor = supervisor or (
            MockEngine(config) if config.mock else Supervisor(config, library_provider=self.get_library)
        )
        self.supervisor.before_start = self.apply_pending
        self.setup = Setup(config, self.supervisor.log, library_provider=self.get_library)
        self.setup.on_done = self._on_setup_done
        self.updater = updater.Updater(config, self.supervisor.log)
        self.auto_setup = False
        self.setup_location = ""
        self._switch_lock = threading.Lock()
        self._switch_autostart = False
        self._switching_to = ""
        self._mock_installed: set[str] = {
            config.preset,
            "artemis-v1.2-q5ks-32g",
            "sprinkle-vanilla-q6k-32g",
            "sprinkle-vanilla-iq4xs-24g",
            "gemma4-31b-q4xl-32g",
        }
        self.gpu = gpu_monitor or (
            MockGpuMonitor(config.preset)
            if config.mock
            else GpuMonitor(
                config.gpu_match,
                requested_backend=config.backend,
                vision=config.vision,
                library_provider=self.get_library,
            )
        )
        self.tracker = metrics.Tracker(context_limit=config.effective_target_context(config.preset))
        self.samples: deque[dict] = deque(maxlen=HISTORY)
        self.metrics_error: str | None = None
        self.quit_event = threading.Event()
        self.started = time.time()
        self.last_poll = 0.0
        self.bye_at = 0.0
        self.window_opened_at = 0.0
        self.browser: subprocess.Popen | None = None
        self.browser_tracked: bool | None = None
        self._generation = -1
        self._metric_failures = 0
        self._idle_slots: list | None = None
        self._slots_busy = False
        self._lock = threading.Lock()
        self._settings_lock = threading.Lock()
        self.settings_file = Path(config.config_path) if config.config_path else settings_path()
        self.pending: dict = {}
        self.after_restart: dict = {}
        self.httpd: ThreadingHTTPServer | None = None
        self._handoff_path: Path | None = None

    # ---- local GGUF library ------------------------------------------------------

    def _refresh_library_sync(self) -> LocalLibrary:
        with self._lib_scan_lock:
            with self._lib_lock:
                self._lib_refreshing = True
            try:
                lib = self.config.scan_library()
                with self._lib_lock:
                    self._lib_cache = lib
                    self._lib_time = time.time()
                return lib
            finally:
                with self._lib_lock:
                    self._lib_refreshing = False

    def get_library(self, refresh: bool = False, allow_stale: bool = False) -> LocalLibrary:
        if self.config.mock:
            return LocalLibrary()
        now = time.time()
        with self._lib_lock:
            cached = self._lib_cache
            fresh = cached is not None and (now - self._lib_time) < LIBRARY_CACHE_TTL
            if not refresh and fresh:
                return cached
            if allow_stale:
                if not self._lib_refreshing:
                    self._lib_refreshing = True
                    threading.Thread(target=self._refresh_library_sync, name="lib-scan", daemon=True).start()
                return cached if cached is not None else LocalLibrary()
        return self._refresh_library_sync()

    def invalidate_library(self) -> LocalLibrary:
        return self.get_library(refresh=True)

    def add_local_model(self, raw_path: str) -> dict:
        text = (raw_path or "").strip().strip('"').strip("'")
        if not text:
            return {"ok": False, "error": "Enter the full path to a local Gemma 4 .gguf file."}
        p = Path(text)
        if not p.is_file():
            return {"ok": False, "error": f"File not found: {text}"}
        meta = inspect_gguf(p)
        if not meta:
            return {"ok": False, "error": "The file is not a valid GGUF v3 model."}
        role = meta.get("role")
        if role in ("drafter_mtp", "drafter_dflash"):
            return {
                "ok": False,
                "error": (
                    f"{p.name} is a speculative drafter ({meta['architecture']}), not a base model. "
                    "Add its folder as a scan folder or pick it in Settings -> Gemma 4 tuning -> MTP / DFlash drafter model."
                ),
            }
        if role == "mmproj":
            return {
                "ok": False,
                "error": f"{p.name} is a vision projector (mmproj), not a base model. Keep it in the same folder as your Gemma 4 GGUF.",
            }
        if role != "target":
            return {
                "ok": False,
                "error": f"{p.name} has architecture '{meta.get('architecture') or 'unknown'}', not 'gemma4'.",
            }
        resolved = str(p.resolve())
        with self._settings_lock:
            existing = list(self.config.custom_models)
            if resolved.lower() not in {x.lower() for x in existing}:
                existing.append(resolved)
                self.config.custom_models = existing
                if not self.config.mock:
                    save_settings({"custom_models": existing}, self.settings_file)
        lib = self.invalidate_library()
        lid = local_model_id(resolved)
        # If this file matches a curated preset byte for byte, return that curated preset ID
        matched_id = lid
        for pid, preset in PRESETS.items():
            art = ARTIFACTS[preset["target"]]
            if art["local"].lower() == meta["filename"].lower() and art["bytes"] == meta["bytes"]:
                matched_id = pid
                break
        self.supervisor.log.add(
            f"--- Added local Gemma 4 model: {meta['filename']} ({meta['family']}, {meta['quant']}, {meta['bytes']/1e9:.1f} GB)",
            "step",
        )
        return {
            "ok": True,
            "id": matched_id,
            "local_id": lid,
            "path": resolved,
            "filename": meta["filename"],
            "family": meta.get("family", "Gemma 4"),
            "quant": meta.get("quant", "GGUF"),
            "gb": round(meta["bytes"] / 1e9, 2),
            "targets_found": len(lib.targets),
        }

    def remove_local_model(self, raw_path: str) -> dict:
        target = (raw_path or "").strip().lower()
        with self._settings_lock:
            updated = [x for x in self.config.custom_models if x.lower() != target]
            self.config.custom_models = updated
            if not self.config.mock:
                save_settings({"custom_models": updated}, self.settings_file)
        self.invalidate_library()
        return {"ok": True, "custom_models": updated}

    def add_scan_dir(self, raw_dir: str) -> dict:
        text = (raw_dir or "").strip().strip('"').strip("'")
        if not text:
            return {"ok": False, "error": "Enter a folder path containing Gemma 4 GGUF files."}
        p = Path(text)
        if not p.is_dir():
            return {"ok": False, "error": f"Folder does not exist: {text}"}
        resolved = str(p.resolve())
        with self._settings_lock:
            dirs = list(self.config.scan_dirs)
            if resolved.lower() not in {d.lower() for d in dirs}:
                dirs.append(resolved)
                self.config.scan_dirs = dirs
                if not self.config.mock:
                    save_settings({"scan_dirs": dirs}, self.settings_file)
        lib = self.invalidate_library()
        self.supervisor.log.add(
            f"--- Scanned {resolved}: {len(lib.targets)} Gemma 4 models, {len(lib.drafters)} drafters, {len(lib.mmprojs)} mmproj",
            "step",
        )
        return {
            "ok": True,
            "scan_dirs": list(self.config.scan_dirs),
            "targets": len(lib.targets),
            "drafters": len(lib.drafters),
            "mmprojs": len(lib.mmprojs),
        }

    def remove_scan_dir(self, raw_dir: str) -> dict:
        target = (raw_dir or "").strip().lower()
        with self._settings_lock:
            dirs = [d for d in self.config.scan_dirs if d.lower() != target]
            self.config.scan_dirs = dirs
            if not self.config.mock:
                save_settings({"scan_dirs": dirs}, self.settings_file)
        lib = self.invalidate_library()
        return {
            "ok": True,
            "scan_dirs": dirs,
            "targets": len(lib.targets),
            "drafters": len(lib.drafters),
        }

    # ---- polling -----------------------------------------------------------------

    def start_background(self) -> None:
        self.gpu.start()
        threading.Thread(target=self._poll_loop, name="poller", daemon=True).start()
        threading.Thread(target=self._update_loop, name="updater", daemon=True).start()

    def _update_loop(self) -> None:
        if self.config.mock:
            return
        if self.quit_event.wait(updater.STARTUP_CHECK_DELAY_SECONDS):
            return
        while not self.quit_event.is_set():
            if self.config.check_updates:
                self.updater.check_sync(manual=False)
            if self.quit_event.wait(updater.CHECK_INTERVAL_SECONDS):
                return

    def _poll_loop(self) -> None:
        tick = 0
        while not self.quit_event.is_set():
            started = time.time()
            try:
                self.poll_once(tick)
            except Exception:
                LOG.exception("poll tick failed")
            tick += 1
            self.quit_event.wait(max(0.05, SAMPLE_SECONDS - (time.time() - started)))

    def poll_once(self, tick: int = 0) -> None:
        sup = self.supervisor
        state = sup.state
        host = LOCAL_HOST if self.config.bind_host in (LOCAL_HOST, "0.0.0.0") else self.config.bind_host
        base = f"http://{host}:{self.config.api_port}"
        api_key = self.config.api_key
        if sup.generation != self._generation:
            self._generation = sup.generation
            self.tracker.reset(context_limit=sup.context)
            self._metric_failures = 0
            self._idle_slots = None
            self._slots_busy = False
        live = None
        if state == "starting" and tick % 2 == 0:
            try:
                if http_get(f"{base}/health", timeout=1.5, api_key=api_key)[0] == 200:
                    sup.mark_ready()
            except (OSError, urllib.error.URLError):
                pass
        elif state == "ready":
            try:
                status, body = http_get(f"{base}/metrics", timeout=2.0, api_key=api_key)
                if status != 200:
                    raise OSError(f"HTTP {status}")
                parsed = metrics.parse_prometheus(body.decode("utf-8", "replace"))
                snapshot = metrics.extract(parsed)
                slot_log = sup.live_slot() if hasattr(sup, "live_slot") else None
                busy = snapshot["running"] > 0 or bool(slot_log and slot_log.get("active"))
                # GET /slots resets llama-server's idle timer; /metrics does not. With idle unload on,
                # /slots is read only while a request runs and once after it ends, so the server can sleep.
                slots = self._idle_slots
                if getattr(sup, "sleeping", False):
                    slots = self._idle_slots = None
                elif not self.config.idle_unload_minutes or busy or self._slots_busy:
                    slots = None
                    try:
                        s_status, s_body = http_get(f"{base}/slots", timeout=1.0, api_key=api_key)
                        if s_status == 200:
                            s_parsed = json.loads(s_body.decode("utf-8", "replace"))
                            if isinstance(s_parsed, list):
                                slots = s_parsed
                    except (OSError, urllib.error.URLError, ValueError):
                        slots = None
                    self._idle_slots = None if busy else slots
                self._slots_busy = busy
                live = self.tracker.update(snapshot, slots=slots, slot_log=slot_log)
                self.metrics_error = None
                self._metric_failures = 0
            except (OSError, urllib.error.URLError, ValueError) as exc:
                self._metric_failures += 1
                self.metrics_error = f"/metrics does not respond: {exc}"
                if sup.external and self._metric_failures >= 5:
                    sup.log.add("The server started elsewhere no longer responds.", "warn")
                    sup.external_gone()
        card = self.gpu.latest
        fresh = card is not None and time.time() - card.get("t", 0) < 8
        sample = {
            "t": round(time.time(), 3),
            "tps": live["tps"] if live else None,
            "running": live["running"] if live else None,
            "kv": live["kv"] if live else None,
            "util": card["util"] if fresh else None,
            "vram": card["mem_used"] if fresh else None,
            "power": card["power"] if fresh else None,
            "temp": card["temp"] if fresh else None,
        }
        with self._lock:
            self.samples.append(sample)

    # ---- GPU selection -----------------------------------------------------------

    def apply_gpu_selection(self, sel: dict, *, recheck: bool = False) -> None:
        card = sel.get("card")
        backend = sel.get("backend") or resolve_backend(self.config.backend, card)
        preset = self.config.preset
        if not self.config.preset_explicit and card is not None:
            preset = sel.get("recommended_preset") or preset
            self.config.preset = preset
        lib = self.get_library()
        resolved = provision.resolve_model_paths(self.config, preset, library=lib)
        self.supervisor.preset = preset
        self.supervisor.context = self.config.effective_target_context(preset, local_meta=resolved.get("target_meta"))
        self.supervisor.kv_k, self.supervisor.kv_v = self.config.effective_kv(
            preset, local_meta=resolved.get("target_meta"), card=card
        )
        self.supervisor.backend = backend
        self.supervisor.active_title = resolved["title"]
        self.supervisor.active_short = resolved["short"]
        self.supervisor.active_variant = resolved["variant"]
        self.supervisor.active_family = resolved["geometry"].family
        self.supervisor.active_spec_type = resolved["spec_type"]
        self.supervisor.active_tuning = self.config.resolve_tuning(preset, local_meta=resolved.get("target_meta"))
        if hasattr(self.supervisor, "facts") and isinstance(self.supervisor.facts, dict):
            self.supervisor.facts["backend"] = backend
        self.setup.preset = preset
        self.setup.backend = backend
        self.setup.gpu_selection = sel
        if sel.get("reason"):
            self.supervisor.log.add(f"=== Startup GPU detection: {sel['reason']}", "step")
        if recheck and not self.config.mock:
            self.setup.state = "checking"
            threading.Thread(
                target=self.setup.check,
                args=(preset, sel),
                name="setup-check",
                daemon=True,
            ).start()

    def select_gpu(self, gpu_match: str) -> dict:
        match = (gpu_match or "").strip()
        self.config.gpu_match = match
        self.config.preset_explicit = False
        save_settings({"gpu_match": match}, self.settings_file)
        sel = self.gpu.set_match(match)
        self.apply_gpu_selection(sel, recheck=True)
        return {
            "ok": True,
            "gpu_match": match,
            "selected": sel["card"]["name"] if sel.get("card") else None,
            "backend": sel.get("backend"),
            "preset": self.config.preset,
            "reason": sel.get("reason", ""),
        }

    # ---- state for the dashboard -------------------------------------------------

    def _drafter_options(self, lib: LocalLibrary) -> list[dict]:
        """Build full list of curated + local Gemma 4 MTP/DFlash drafters with hidden-dim compatibility info."""
        out: list[dict] = []
        seen_paths: set[str] = set()
        models_dir = Path(self.setup.location) if self.setup.location else self.config.resolved_models_dir()

        # 1. Curated drafters
        family_by_dim = {5376: "31B / 37B", 2816: "26B-A4B MoE", 3840: "12B", 2560: "E4B", 1536: "E2B"}
        for key, art in ARTIFACTS.items():
            if art.get("role") != "drafter":
                continue
            found = provision.locate_artifact_path(self.config, key, lib) if not self.config.mock else None
            if found is not None:
                seen_paths.add(str(found.resolve()).lower())
            dim = int(art.get("width") or 5376)
            out.append({
                "value": key,
                "label": f"{Path(art['local']).stem} ({round(art['bytes']/1e6)} MB · {family_by_dim.get(dim, '')})",
                "spec_type": art.get("spec_type", "draft-mtp"),
                "embedding_length_out": dim,
                "gb": round(art["bytes"] / 1e9, 2),
                "present": (found is not None) or (self.config.mock and "artemis" in key),
                "source": "curated",
                "path": str(found) if found else str(models_dir / art["local"]),
            })

        # 2. Extra local drafters not already matched above
        for d in lib.drafters:
            rlow = d["path"].lower()
            if rlow in seen_paths:
                continue
            seen_paths.add(rlow)
            dim = int(d.get("embedding_length_out") or 0)
            out.append({
                "value": d["path"],
                "label": f"{Path(d['filename']).stem} ({round(d['bytes']/1e6)} MB · Local {family_by_dim.get(dim, '')})",
                "spec_type": d.get("spec_type", "draft-mtp"),
                "embedding_length_out": dim,
                "gb": round(d["bytes"] / 1e9, 2),
                "present": True,
                "source": "local",
                "path": d["path"],
            })
        return out

    def state_json(self, since: float = 0.0, log_seq: int = 0, request_seq: int = 0) -> dict:
        sup = self.supervisor
        snap = sup.snapshot()
        ready = snap["state"] == "ready"
        with self._lock:
            samples = [s for s in self.samples if s["t"] > since]
        card = self.gpu.latest
        sel = self.gpu.selection or self.setup.gpu_selection
        catalog_card = card or (sel.get("card") if sel else None)
        preset_key = snap["preset"]
        setup_snap = self.setup.snapshot()
        resolved_backend = snap.get("backend") or self.setup.backend or resolve_backend(self.config.backend, catalog_card)
        catalog_card = kv_card(self.config, catalog_card, resolved_backend)
        models_dir = Path(self.setup.location) if self.setup.location else self.config.resolved_models_dir()
        lib = self.get_library(allow_stale=True)
        catalog = tailored_catalog(
            catalog_card,
            resolved_backend,
            models_dir=None if self.config.mock else models_dir,
            vision=self.config.vision,
            spec_enabled=self.config.spec_enabled,
            library=None if self.config.mock else lib,
            spec_mode=self.config.spec_mode,
            drafter_override=self.config.drafter_override,
        )
        downloading_active = setup_snap.get("state") == "running"
        dl_preset = setup_snap.get("preset") or self.config.preset
        dl_progress: list[int] | None = None
        if downloading_active:
            done_b, total_b = 0, 0
            for st in setup_snap.get("steps", []):
                if st.get("id") in ("target", "drafter") and st.get("progress"):
                    done_b += int(st["progress"][0] or 0)
                    total_b += int(st["progress"][1] or 0)
            if total_b > 0:
                dl_progress = [done_b, total_b]
        switching_to = self._switching_to
        active_item = None
        for item in catalog:
            if self.config.mock:
                item["installed"] = item["id"] in self._mock_installed
            is_dl = bool(downloading_active and dl_preset == item["id"])
            item["active"] = item["id"] == preset_key
            if item["active"]:
                active_item = item
            item["switching"] = switching_to == item["id"]
            item["downloading"] = is_dl
            item["progress"] = dl_progress if is_dl else None

        active_tuning = snap.get("active_tuning") or self.config.resolve_tuning(preset_key)
        spec_type = snap.get("active_spec_type") or (active_item["spec_type"] if active_item else "none")
        with self._settings_lock:
            pending_keys = sorted(self.pending)
        return {
            "now": round(time.time(), 3),
            "station": {
                "version": __version__,
                "llama_cpp_tag": LLAMA_CPP_TAG,
                "backend": resolved_backend,
                "mock": self.config.mock,
                "packaged": installer.is_packaged(),
                "close_action": self.config.close_action,
                "lan": self.config.shared,
                "vision": self.config.vision,
                "spec_enabled": self.config.spec_enabled,
                "tuning_profile": self.config.tuning_profile,
                "effective_profile": active_tuning.get("profile", "gemma4-balanced"),
                "reasoning": active_tuning.get("reasoning", "on"),
                "reasoning_budget": active_tuning.get("reasoning_budget", -1),
                "chat_template_mode": active_tuning.get("chat_template_mode", "embedded"),
                "window_poll_age": round(time.time() - self.last_poll, 1) if self.last_poll else None,
            },
            "model": {
                "id": MODEL_ID,
                "title": MODEL_TITLE,
                "preset_title": snap.get("active_title") or (active_item["title"] if active_item else preset_key),
                "preset_short": snap.get("active_short") or (active_item["short"] if active_item else preset_key),
                "family": snap.get("active_family") or (active_item["family"] if active_item else "31B Dense"),
                "subtitle": MODEL_SUBTITLE,
                "context": snap["context"],
                "context_target": self.config.effective_target_context(preset_key),
                "max_seqs": snap.get("slots", self.config.slots),
                "slots": snap.get("slots", self.config.slots),
                "subagent_id": SUBAGENT_MODEL_ID,
                "subagent_context": snap.get("subagent_context", 0),
                "subagent_fits": snap.get("subagent_fits", False),
                "ram_cache_gib": self.config.ram_cache_gib,
                "draft_tokens": self.config.effective_draft_tokens(
                    preset_key, spec_type, profile=active_tuning.get("profile", "")
                ),
                "draft_sampling": self.config.draft_sampling,
                "spec_type": spec_type,
                "drafter": snap.get("active_drafter") or "",
                "kv_k": snap["kv_k"],
                "kv_v": snap["kv_v"],
                "tuning": active_tuning,
            },
            "api": {
                "base_url": self.config.api_base_url,
                "network_url": settings.network_url(self.config),
                "key_hint": settings.key_hint(self.config.api_key),
                "model": MODEL_ID,
                "subagent_model": SUBAGENT_MODEL_ID,
                "slug": clients.MODEL_SLUG,
                "subagent_slug": clients.SUBAGENT_SLUG,
            },
            "library": {
                "scanned_dirs": list(lib.scanned_dirs) if not self.config.mock else list(self.config.scan_dirs),
                "custom_models": list(self.config.custom_models),
                "targets": len(lib.targets),
                "drafters": len(lib.drafters),
                "mmprojs": len(lib.mmprojs),
            },
            "tuning_profiles": TUNING_PROFILES,
            "settings_pending": pending_keys,
            "catalog": catalog,
            "update": self.updater.snapshot(),
            **snap,
            "setup": setup_snap,
            "switching_to": switching_to,
            "phases": sup.phases() if snap["state"] in ("starting", "preflight") else [],
            "live": self.tracker.latest if ready else None,
            "totals": self.tracker.totals() if ready else None,
            "metrics_error": self.metrics_error if ready else None,
            "gpu": card if card and time.time() - card.get("t", 0) < 8 else (catalog_card if catalog_card else None),
            "gpus": list(self.gpu.all_gpus),
            "gpu_selection": {
                "auto": sel["auto"] if sel else not bool(self.config.gpu_match),
                "gpu_match": self.config.gpu_match,
                "backend": resolved_backend,
                "recommended_preset": sel["recommended_preset"] if sel else preset_key,
                "alternate_free_gpu": sel.get("alternate_free_gpu") if sel else None,
                "reason": sel["reason"] if sel else "",
            },
            "gpu_error": self.gpu.error,
            "samples": samples,
            "requests": [r for r in self.tracker.requests if r["seq"] > request_seq] if ready else [],
            "request_seq": self.tracker.request_seq,
            "log": sup.log.since(log_seq),
            "log_seq": sup.log.seq,
        }

    # ---- settings ----------------------------------------------------------------

    def _model_busy(self) -> bool:
        return self.supervisor.state in ("preflight", "starting", "ready", "stopping")

    def settings_json(self) -> dict:
        with self._settings_lock:
            saved = {**settings.values(self.config), **self.after_restart, **self.pending}
            pending = sorted(self.pending)
            after_restart = sorted(self.after_restart)
        key = saved.pop("api_key")
        preset_key = saved.get("preset") or self.supervisor.preset
        card = self.gpu.latest or (self.gpu.selection.get("card") if self.gpu.selection else None)
        resolved_backend = self.supervisor.backend or self.setup.backend or resolve_backend(self.config.backend, card)
        models_dir = Path(self.setup.location) if self.setup.location else self.config.resolved_models_dir()
        lib = self.get_library(allow_stale=True)
        catalog = tailored_catalog(
            kv_card(self.config, card, resolved_backend),
            resolved_backend,
            models_dir=None if self.config.mock else models_dir,
            vision=self.config.vision,
            spec_enabled=self.config.spec_enabled,
            library=None if self.config.mock else lib,
            spec_mode=self.config.spec_mode,
            drafter_override=self.config.drafter_override,
        )

        preset_options = []
        active_opt = None
        for m in catalog:
            g = m["geometry"]
            geom = geometry_for_preset(m["id"], local_meta={"geometry": g})
            kv_bpt_map = {
                pair: kv_bytes_per_token(geom, pair.split("/")[0], pair.split("/")[1])
                for pair in KV_CACHE_CHOICES
                if "/" in pair
            }
            opt = {
                "id": m["id"],
                "source": m["source"],
                "title": m["title"],
                "short": m["short"],
                "family": m["family"],
                "embedding_length": m["embedding_length"],
                "geometry": g,
                "kv_bpt": kv_bpt_map,
                "category": m["category"],
                "group": m["group"],
                "badge": m["role_badge"],
                "quant_badge": m["quant_badge"],
                "tagline": m["tagline"],
                "drafter_label": m["drafter_label"],
                "spec_type": m["spec_type"],
                "context": m["context_target"],
                "kv": f"{m['kv_k']}/{m['kv_v']}",
                "vram_gib": m["vram_gib"],
                "draft_tokens": int(m.get("draft_n_max") or 4),
                "model_gb": m["model_gb"],
                "missing_gb": m["missing_gb"],
                "installed": (m["id"] in self._mock_installed) if self.config.mock else m["installed"],
                "fits_gpu": m["fits_gpu"],
                "is_default": m["is_default"],
                "default_profile": m["default_profile"],
                "mmproj_present": m["mmproj_present"],
                "has_canonical_tool_fix": m["has_canonical_tool_fix"],
                "local_path": m.get("local_path", ""),
            }
            if opt["id"] == preset_key:
                active_opt = opt
            preset_options.append(opt)

        if active_opt is None and preset_options:
            active_opt = preset_options[0]

        return {
            "values": saved,
            "preset_options": preset_options,
            "drafter_options": self._drafter_options(lib),
            "tuning_profiles": TUNING_PROFILES,
            "library": {
                "scanned_dirs": list(lib.scanned_dirs) if not self.config.mock else list(self.config.scan_dirs),
                "custom_models": list(self.config.custom_models),
                "targets": len(lib.targets),
                "drafters": len(lib.drafters),
                "mmprojs": len(lib.mmprojs),
            },
            "key_hint": settings.key_hint(key),
            "pending": pending,
            "after_restart": after_restart,
            "addresses": settings.local_addresses(),
            "primary": settings.primary_address(),
            "running": self._model_busy(),
            "platform": "windows" if os.name == "nt" else "linux",
            "model": MODEL_ID,
            "subagent_model": SUBAGENT_MODEL_ID,
            "preset": preset_key,
            "preset_context": active_opt["context"] if active_opt else NATIVE_MAX_CONTEXT,
            "preset_kv": active_opt["kv"] if active_opt else "nvfp4/nvfp4",
            "preset_draft_tokens": active_opt["draft_tokens"] if active_opt else 4,
            "gpu_free_mib": card.get("mem_free") if card else None,
            "gpu_total_mib": card.get("mem_total") if card else None,
            "gpu_name": (card.get("short_name") or card.get("name")) if card else "",
            "agents": [{"id": agent, "label": clients.AGENTS[agent]} for agent in clients.AGENT_IDS],
            "clients": self.supervisor.clients,
            "file": "" if self.config.mock else str(self.settings_file),
            "choices": {
                "context": list(CONTEXT_CHOICES),
                "kv_cache": list(KV_CACHE_CHOICES),
                "tuning_profile": list(VALID_TUNING_PROFILES),
                "reasoning_mode": list(REASONING_MODES),
                "chat_template_mode": list(TEMPLATE_MODES),
                "spec_mode": list(SPEC_MODES),
                "draft_sampling": list(DRAFT_SAMPLING_MODES),
            },
            "limits": {
                "context_size": [0, NATIVE_MAX_CONTEXT],
                "draft_tokens": [0, settings.MAX_DRAFT_TOKENS],
                "slots": [1, settings.MAX_SLOTS],
                "ram_cache_gib": [0, settings.MAX_RAM_CACHE_GIB],
                "reasoning_budget": [-1, 131_072],
                "port": [settings.MIN_PORT, 65535],
            },
        }

    def plan(self, changes: dict) -> dict:
        """What a start would do with the settings in the form, before anything is saved. Loads nothing."""
        with self._settings_lock:
            saved = {**settings.values(self.config), **self.after_restart, **self.pending}
        merged, error, field_name = settings.validate(self.config, saved, changes)
        if error:
            return {"ok": False, "error": error, "field": field_name}
        draft = dataclasses.replace(self.config, **merged)
        preset_name = merged["preset"]
        card = self.gpu.latest or (self.gpu.selection.get("card") if self.gpu.selection else None)
        rows = list(self.gpu.all_gpus)
        holding = self._model_busy()
        if holding:
            # The loaded model goes away on a restart, so its VRAM counts as free.
            rows = free_without_model(rows, self.supervisor.free_at_start)
            card = free_without_model([card], self.supervisor.free_at_start)[0] if card else None
        backend = self.supervisor.backend or self.setup.backend or resolve_backend(draft.backend, card)
        try:
            resolved = provision.resolve_model_paths(draft, preset_name, library=self.get_library(allow_stale=True))
        except Exception as exc:  # a local model whose file is gone
            return {"ok": False, "error": str(exc), "field": "preset"}
        plan = plan_fit(draft, preset_name, resolved, card, rows, backend, preview=True)
        return dict(describe_plan(plan, draft, preset_name, resolved, card), holding=holding)

    def save_settings(self, changes: dict) -> dict:
        with self._settings_lock:
            saved = {**settings.values(self.config), **self.after_restart, **self.pending}
            merged, error, field_name = settings.validate(self.config, saved, changes)
            if error:
                return {"ok": False, "error": error, "field": field_name}
            changed = {key: value for key, value in merged.items() if saved[key] != value}
            if changed and not self.config.mock:
                to_write = dict(changed)
                if "ram_cache_gib" in to_write:
                    to_write["cache_ram_mib"] = int(to_write["ram_cache_gib"]) * 1024
                if "api_host" in to_write:
                    to_write["lan"] = to_write["api_host"] == "0.0.0.0"
                try:
                    save_settings(to_write, self.settings_file)
                except (OSError, ValueError) as exc:
                    return {"ok": False, "error": f"The settings file could not be written: {exc}", "field": ""}
            busy = self._model_busy()
            if not busy:
                for key, value in self.pending.items():
                    self._apply_one(key, value)
                self.pending = {}
            for key, value in changed.items():
                if key in settings.RESTART_KEYS:
                    self.after_restart[key] = value
                elif key in settings.MODEL_KEYS and busy:
                    self.pending[key] = value
                else:
                    self._apply_one(key, value)
            live = settings.values(self.config)
            self.pending = {key: value for key, value in self.pending.items() if live[key] != value}
            self.after_restart = {key: value for key, value in self.after_restart.items() if live[key] != value}
            if "scan_dirs" in changed:
                self.invalidate_library()
            if changed:
                self.supervisor.log.add("--- Settings saved: " + ", ".join(sorted(changed)), "step")
            return {
                "ok": True,
                "changed": sorted(changed),
                "pending": sorted(self.pending),
                "after_restart": sorted(self.after_restart),
                "clients": self._agents_changed(changed),
            }

    def _apply_one(self, key: str, value) -> None:
        setattr(self.config, key, value)
        if key == "preset":
            self.config.preset_explicit = True
            self.supervisor.preset = value
        elif key == "ram_cache_gib":
            self.config.cache_ram_mib = int(value) * 1024
        elif key == "api_host":
            self.config.lan = value == "0.0.0.0"

    def _agents_changed(self, changed: dict) -> dict:
        if "agents" in changed and not self.config.mock:
            self.config.agents_kept = False  # a choice made here may create entries
            if not self.config.register_locked:
                self.config.register_clients = True  # choosing agents replaces the old on/off switch of 0.1.0
        if "agents" not in changed or self.config.mock or not self.config.register_clients:
            return self.supervisor.clients
        self.supervisor.refresh_clients(write=True)
        return self.supervisor.clients

    def apply_pending(self) -> None:
        with self._settings_lock:
            for key, value in self.pending.items():
                self._apply_one(key, value)
            self.pending = {}

    def _on_setup_done(self) -> None:
        with self._switch_lock:
            force_start = self._switch_autostart
            self._switch_autostart = False
        if force_start:
            if not self.quit_event.is_set():
                self.supervisor.start(self.setup.preset or self.config.preset)
            return
        self._start_or_idle()

    def switch_model(self, preset_id: str) -> dict:
        """Download a curated or local Gemma 4 model if needed, then load it."""
        lib = self.get_library()
        is_local = preset_id not in PRESETS
        if is_local and not preset_id.startswith("local:"):
            return {"ok": False, "error": f"Unknown model: {preset_id}"}
        resolved = provision.resolve_model_paths(self.config, preset_id, library=lib)
        if is_local and not self.config.mock and resolved["target_path"] is None:
            return {"ok": False, "error": f"Local model file could not be found: {preset_id}"}

        with self._switch_lock:
            if self.setup.state == "running" or self._switching_to:
                return {"ok": False, "error": "Another model switch or download is already in progress."}
            backend = self.setup.backend or self.supervisor.backend or resolve_backend(self.config.backend, self.gpu.latest)
            if self.config.mock:
                installed = preset_id in self._mock_installed
                self._mock_installed.add(preset_id)
            else:
                install = provision.check_installation(self.config, preset_id, backend=backend, library=lib)
                installed = bool(install["ready"])
                if not installed:
                    disk_err = self.setup.disk_check_for_preset(preset_id, backend=backend)
                    if disk_err:
                        return {"ok": False, "error": disk_err}
            if not self.config.mock:
                try:
                    save_settings({"preset": preset_id}, self.settings_file)
                except (OSError, ValueError) as exc:
                    return {"ok": False, "error": f"The settings file could not be written: {exc}"}
            with self._settings_lock:
                self.config.preset = preset_id
                self.config.preset_explicit = True
                self.pending.pop("preset", None)
            self._switching_to = preset_id
            self.supervisor.log.add(f"--- Switching model to {resolved['title']}", "step")

        def _worker() -> None:
            try:
                if self._model_busy():
                    self.supervisor.stop()
                    self.quit_event.wait(1.8)
                if self.quit_event.is_set():
                    return
                self.apply_pending()
                self.supervisor.preset = preset_id
                self.setup.preset = preset_id
                if not self.config.mock:
                    cur_backend = self.setup.backend or self.supervisor.backend or resolve_backend(self.config.backend, self.gpu.latest)
                    ready_now = provision.check_installation(
                        self.config, preset_id, backend=cur_backend, library=self.get_library()
                    )["ready"]
                    if not ready_now:
                        with self._switch_lock:
                            self._switch_autostart = True
                        target_dir = self.setup.location or str(self.config.resolved_models_dir())
                        err = self.setup.start(target_dir, preset_name=preset_id)
                        if err:
                            with self._switch_lock:
                                self._switch_autostart = False
                            self.supervisor.log.add(f"Model download could not start: {err}", "error")
                        return
                self.supervisor.start(preset_id)
            finally:
                with self._switch_lock:
                    if self._switching_to == preset_id:
                        self._switching_to = ""

        threading.Thread(target=_worker, name="model-switch", daemon=True).start()
        return {"ok": True, "action": "loading" if installed else "downloading", "preset": preset_id}

    def restart_model(self) -> None:
        self.supervisor.stop()
        self.quit_event.wait(2.2)
        if not self.quit_event.is_set():
            self.apply_pending()
            preset = self.config.preset
            self.supervisor.preset = preset
            if not self.config.mock:
                backend = self.setup.backend or resolve_backend(self.config.backend, self.gpu.latest)
                install = provision.check_installation(self.config, preset, backend=backend, library=self.get_library())
                if not install["ready"]:
                    with self._switch_lock:
                        self._switch_autostart = True
                    target_dir = self.setup.location or str(self.config.resolved_models_dir())
                    err = self.setup.start(target_dir, preset_name=preset)
                    if err:
                        with self._switch_lock:
                            self._switch_autostart = False
                        self.setup.check(preset)
                    return
            self.supervisor.start(preset)

    def _on_update_ready(self, staged_path: Path) -> None:
        self._handoff_path = staged_path
        self.quit_event.set()

    # ---- window lifecycle --------------------------------------------------------

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.config.station_port}/"

    @property
    def chat_url(self) -> str:
        """llama-server's own chat page, served on the API port."""
        host = LOCAL_HOST if self.config.bind_host in (LOCAL_HOST, "0.0.0.0") else self.config.bind_host
        return f"http://{host}:{self.config.api_port}/"

    def open_chat(self) -> dict:
        """Open the chat page in the default browser; the dashboard opens it itself when that fails."""
        if self.config.mock:
            return {"ok": True, "url": "", "opened": False}
        try:
            opened = bool(webbrowser.open(self.chat_url))
        except Exception:
            opened = False
        return {"ok": True, "url": self.chat_url, "opened": opened}

    def open_window(self) -> None:
        self.window_opened_at = time.time()
        self.browser, self.browser_tracked = launch_window(self.url)
        if self.browser is not None:
            threading.Thread(target=self._classify_browser, daemon=True).start()

    def _classify_browser(self) -> None:
        assert self.browser is not None
        try:
            self.browser.wait(timeout=8)
            self.browser_tracked = False
        except subprocess.TimeoutExpired:
            self.browser_tracked = True

    def note_poll(self) -> None:
        self.last_poll = time.time()

    def window_gone(self) -> bool:
        if not self.window_opened_at:
            return False
        now = time.time()
        browser_alive = self.browser is not None and self.browser.poll() is None
        if not self.last_poll:
            return now - self.window_opened_at > 120 and not browser_alive
        idle = now - self.last_poll
        if idle <= 6:
            return False
        if self.bye_at >= self.last_poll:
            return True
        if self.browser_tracked:
            return not browser_alive
        if self.browser_tracked is None:
            return False
        return idle > 150

    # ---- lifecycle ---------------------------------------------------------------

    def make_server(self) -> ThreadingHTTPServer:
        handler = type("Handler", (_Handler,), {"station": self})
        httpd = ThreadingHTTPServer(("127.0.0.1", self.config.station_port), handler)
        httpd.daemon_threads = True
        return httpd

    def serve(self) -> None:
        self.httpd = self.make_server()
        threading.Thread(target=self.httpd.serve_forever, name="http", daemon=True).start()

    def shutdown(self) -> None:
        self.quit_event.set()
        try:
            self.setup.cancel()
            self.updater.cancel()
            self.supervisor.shutdown()
        finally:
            self.gpu.stop()
            if self.httpd is not None:
                self.httpd.shutdown()
                self.httpd.server_close()

    def _boot(self) -> None:
        try:
            if not self.config.mock:
                updater.cleanup_old_updates()
                self.setup.install_app_only()

            # Pre-scan local Gemma 4 library so GPU recommendation knows about Artemis v1.2 / Sprinkle Vanilla on disk
            lib = self.get_library(refresh=True)
            if not self.config.mock and lib.targets:
                self.supervisor.log.add(
                    f"=== Local library: {len(lib.targets)} Gemma 4 models, {len(lib.drafters)} drafters, "
                    f"{len(lib.mmprojs)} mmproj across {len(lib.scanned_dirs)} folder(s)",
                    "step",
                )

            sel = self.gpu.discover_now(timeout=8.0)
            self.apply_gpu_selection(sel, recheck=False)

            if not self.config.mock and self.supervisor.check_external():
                self.setup.install_app_only()
                self.setup.state = "done"
                return
            state = self.setup.check(gpu_selection=sel)
            resolved = provision.resolve_model_paths(self.config, self.setup.preset, library=lib)
            self.supervisor.preset = self.setup.preset
            self.supervisor.context = self.config.effective_target_context(
                self.setup.preset, local_meta=resolved.get("target_meta")
            )
            self.supervisor.kv_k, self.supervisor.kv_v = self.config.effective_kv(
                self.setup.preset, local_meta=resolved.get("target_meta"), card=sel.get("card")
            )
            self.supervisor.backend = self.setup.backend
            if state in ("off", "done"):
                self._start_or_idle()
            elif state == "needed" and self.auto_setup:
                error = self.setup.start(self.setup_location, preset_name=self.setup.preset)
                if error:
                    self.supervisor.log.add(f"ERROR: Auto-setup could not start: {error}", "error")
            elif not self.config.mock:
                self.supervisor.refresh_clients(write=False)
        except Exception:
            LOG.exception("boot failed")
            self.supervisor.log.add("Installation check failed. See station.log for details.", "error")
            self.setup.state = "needed"

    def _start_or_idle(self) -> None:
        if self.quit_event.is_set():
            return
        if self.config.autostart:
            self.supervisor.start(self.setup.preset or self.config.preset)
        elif not self.config.mock:
            self.supervisor.refresh_clients(write=False)

    def run(self) -> int:
        self.serve()
        self.start_background()
        if not self.config.mock:
            self.setup.state = "checking"
        if self.config.open_window:
            self.open_window()
        threading.Thread(target=self._boot, name="boot", daemon=True).start()
        if sys.stdout is not None:
            print(f"Gemma Station {__version__}: dashboard {self.url}, API {self.config.api_base_url} (model: {MODEL_ID})", flush=True)
        try:
            while not self.quit_event.wait(1.0):
                if self.config.close_action == "stop" and self.window_gone():
                    LOG.info("window closed, shutting down")
                    break
        except KeyboardInterrupt:
            pass
        self.shutdown()
        if self._handoff_path is not None and not self.config.mock:
            portable_target = None
            if os.name == "nt" and getattr(sys, "frozen", False) and not installer.is_installed():
                portable_target = Path(sys.executable).resolve()
            updater.spawn_handoff(self._handoff_path, os.getpid(), sys.argv[1:], portable_target=portable_target)
        return 0


def _app_browsers() -> list[Path]:
    if os.name == "nt":
        roots = [os.environ.get("ProgramFiles(x86)"), os.environ.get("ProgramFiles"), os.environ.get("LOCALAPPDATA")]
        relative = (r"Microsoft\Edge\Application\msedge.exe", r"Google\Chrome\Application\chrome.exe")
        return [Path(root) / tail for tail in relative for root in roots if root]
    names = ("google-chrome", "chromium", "chromium-browser", "microsoft-edge", "brave-browser")
    found = [shutil.which(name) for name in names]
    return [Path(p) for p in found if p]


def can_show_window() -> bool:
    if os.name == "nt":
        return True
    if not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
        return False
    if any(path.is_file() for path in _app_browsers()) or any(shutil.which(name) for name in OTHER_BROWSERS):
        return True
    tool = shutil.which("xdg-mime")
    if not tool:
        return False
    try:
        handler = subprocess.run(
            [tool, "query", "default", "x-scheme-handler/http"],
            capture_output=True, text=True, timeout=5,
        ).stdout
    except (OSError, subprocess.TimeoutExpired):
        return False
    return bool(handler.strip())


def launch_window(url: str) -> tuple[subprocess.Popen | None, bool | None]:
    for executable in _app_browsers():
        if not executable.is_file():
            continue
        profile = data_dir() / "window-profile"
        arguments = [
            str(executable),
            f"--app={url}",
            f"--user-data-dir={profile}",
            "--no-first-run",
            "--no-default-browser-check",
            "--disable-gpu",
            "--disable-gpu-compositing",
            "--disable-extensions",
            "--window-size=1360,940",
        ]
        try:
            return subprocess.Popen(
                arguments, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            ), None
        except OSError:
            LOG.exception("could not start %s", executable)
    webbrowser.open(url)
    return None, False


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = f"gemma-station/{__version__}"
    station: Station

    def log_message(self, format: str, *args) -> None:
        pass

    def _host_ok(self) -> bool:
        port = self.station.config.station_port
        return self.headers.get("Host", "") in (f"127.0.0.1:{port}", f"localhost:{port}")

    def _send(self, status: int, body: bytes, content_type: str = "application/json; charset=utf-8") -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, status: int, value) -> None:
        self._send(status, json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))

    def do_GET(self) -> None:
        if not self._host_ok():
            self._send(403, b"Forbidden", "text/plain")
            return
        url = urlsplit(self.path)
        query = parse_qs(url.query)
        if url.path in ("/", "/index.html"):
            page = resource_path("dashboard.html").read_text(encoding="utf-8").replace("__STATION_TOKEN__", self.station.token)
            body = page.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header(
                "Content-Security-Policy",
                "default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; "
                "connect-src 'self'; img-src data:; base-uri 'none'; form-action 'none'; frame-ancestors 'none'",
            )
            self.end_headers()
            self.wfile.write(body)
        elif url.path == "/api/ping":
            self._json(200, {"app": "gemma-station", "version": __version__})
        elif url.path == "/api/settings":
            if self.headers.get("X-Station-Token") != self.station.token:
                self._send(403, b"Forbidden", "text/plain")
                return
            self._json(200, self.station.settings_json())
        elif url.path == "/api/state":
            if self.headers.get("X-Station-Token") == self.station.token:
                self.station.note_poll()

            def number(name: str) -> float:
                try:
                    return float(query.get(name, ["0"])[0])
                except ValueError:
                    return 0.0

            self._json(200, self.station.state_json(number("since"), int(number("log")), int(number("req"))))
        elif url.path == "/favicon.ico":
            self._send(204, b"", "image/x-icon")
        else:
            self._send(404, b"Not found", "text/plain")

    def do_POST(self) -> None:
        if not self._host_ok():
            self._send(403, b"Forbidden", "text/plain")
            return
        url = urlsplit(self.path)
        station = self.station
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            length = -1
        if length < 0 or length > MAX_BODY:
            self._send(400, b"Bad request", "text/plain")
            return
        raw = self.rfile.read(length) if length else b""
        if url.path == "/api/bye":
            if parse_qs(url.query).get("token", [""])[0] == station.token:
                station.bye_at = time.time()
            self._send(204, b"")
            return
        if self.headers.get("X-Station-Token") != station.token:
            self._send(403, b"Forbidden", "text/plain")
            return
        try:
            payload = json.loads(raw) if raw else {}
        except ValueError:
            payload = None
        if not isinstance(payload, dict):
            self._json(400, {"error": "Body must be a JSON object"})
            return

        sup = station.supervisor
        if url.path == "/api/gpu/select":
            if sup.state in ("preflight", "starting", "ready", "stopping") or station.setup.state == "running":
                self._json(409, {"error": "Stop the model (or finish setup) before switching GPUs"})
                return
            self._json(200, station.select_gpu(str(payload.get("gpu_match") or "")))
        elif url.path == "/api/setup/start":
            preset = payload.get("preset") or sup.preset
            error = station.setup.start(str(payload.get("location") or ""), preset_name=preset)
            self._json(200, {"ok": not error, "error": error})
        elif url.path == "/api/setup/check":
            preset = payload.get("preset") or sup.preset
            reprobe = bool(payload.get("reprobe"))
            if "location" in payload and str(payload.get("location") or "").strip():
                loc = str(payload["location"]).strip()
                station.setup.location = loc
                station.config.models_dir = loc
            if preset in PRESETS or preset.startswith("local:"):
                sup.preset = preset
                station.config.preset = preset
                station.config.preset_explicit = True
                resolved = provision.resolve_model_paths(station.config, preset, library=station.get_library())
                sup.context = station.config.effective_target_context(preset, local_meta=resolved.get("target_meta"))
                sup.kv_k, sup.kv_v = station.config.effective_kv(
                    preset, local_meta=resolved.get("target_meta"), card=station.gpu.latest
                )
            if station.setup.state in ("needed", "failed", "done", "off"):
                if not reprobe and station.gpu.selection is not None:
                    station.setup.check(preset, gpu_selection=station.gpu.selection)
                else:
                    station.setup.state = "checking"
                    threading.Thread(target=station.setup.check, args=(preset,), name="setup-check", daemon=True).start()
            self._json(200, {"ok": True, "preset": station.setup.preset, "setup_state": station.setup.state})
        elif url.path == "/api/setup/cancel":
            threading.Thread(target=station.setup.cancel, name="setup-cancel", daemon=True).start()
            self._json(200, {"ok": True})
        elif url.path == "/api/start":
            preset = payload.get("preset") or sup.preset
            if preset not in PRESETS and not preset.startswith("local:"):
                self._json(400, {"error": "Unknown preset"})
                return
            if not station.config.mock:
                backend = station.setup.backend or resolve_backend(station.config.backend, station.gpu.latest)
                install = provision.check_installation(
                    station.config, preset, backend=backend, library=station.get_library()
                )
                if not install["ready"]:
                    station.setup.check(preset)
                    self._json(409, {"error": f"Finish setup for '{preset}' first"})
                    return
            save_settings({"preset": preset}, station.settings_file)
            self._json(200, {"ok": sup.start(preset, force=bool(payload.get("force")))})
        elif url.path == "/api/settings":
            values = payload.get("values")
            if not isinstance(values, dict):
                self._json(400, {"ok": False, "error": "values must be a JSON object", "field": ""})
                return
            self._json(200, station.save_settings(values))
        elif url.path == "/api/plan":
            values = payload.get("values")
            if not isinstance(values, dict):
                self._json(400, {"ok": False, "error": "values must be a JSON object", "field": ""})
                return
            self._json(200, station.plan(values))
        elif url.path == "/api/profile":
            prof = str(payload.get("profile") or "").strip()
            res = station.save_settings({"tuning_profile": prof})
            if res.get("ok") and payload.get("restart") and station._model_busy():
                threading.Thread(target=station.restart_model, name="restart-profile", daemon=True).start()
            self._json(200, res)
        elif url.path == "/api/models/scan":
            lib = station.invalidate_library()
            self._json(200, {
                "ok": True,
                "targets": len(lib.targets),
                "drafters": len(lib.drafters),
                "mmprojs": len(lib.mmprojs),
                "scanned_dirs": list(lib.scanned_dirs),
            })
        elif url.path == "/api/models/add-local":
            self._json(200, station.add_local_model(str(payload.get("path") or "")))
        elif url.path == "/api/models/remove-local":
            self._json(200, station.remove_local_model(str(payload.get("path") or "")))
        elif url.path == "/api/models/add-dir":
            self._json(200, station.add_scan_dir(str(payload.get("path") or "")))
        elif url.path == "/api/models/remove-dir":
            self._json(200, station.remove_scan_dir(str(payload.get("path") or "")))
        elif url.path == "/api/restart":
            threading.Thread(target=station.restart_model, name="restart", daemon=True).start()
            self._json(200, {"ok": True})
        elif url.path == "/api/model/switch":
            preset_id = str(payload.get("preset") or "").strip()
            self._json(200, station.switch_model(preset_id))
        elif url.path == "/api/update/check":
            started = station.updater.check_async(manual=True)
            self._json(200, {"ok": True, "started": started, "update": station.updater.snapshot()})
        elif url.path == "/api/update/install":
            self._json(200, station.updater.start_install(station._on_update_ready))
        elif url.path == "/api/update/cancel":
            station.updater.cancel()
            self._json(200, {"ok": True})
        elif url.path == "/api/update/dismiss":
            station.updater.dismiss()
            self._json(200, {"ok": True})
        elif url.path == "/api/chat/open":
            self._json(200, station.open_chat())
        elif url.path == "/api/stop":
            threading.Thread(target=sup.stop, name="stop", daemon=True).start()
            self._json(200, {"ok": True})
        elif url.path == "/api/quit":
            self._json(200, {"ok": True})
            station.quit_event.set()
        else:
            self._send(404, b"Not found", "text/plain")


# ---- entry point -------------------------------------------------------------------


def _message_box(text: str, title: str = "Gemma Station", icon: int = 0x10) -> None:
    if os.name != "nt" or (sys.stdout is not None and sys.stdout.isatty()):
        print(text, file=sys.stdout if icon == 0x40 and sys.stdout is not None else sys.stderr)
        return
    try:
        import ctypes
        ctypes.windll.user32.MessageBoxW(None, text, title, icon)
    except Exception:
        LOG.error(text)


def _free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def _running_instance_version(port: int) -> str | None:
    try:
        status, body = http_get(f"http://127.0.0.1:{port}/api/ping", timeout=1.5)
        data = json.loads(body)
        if status == 200 and data.get("app") == "gemma-station":
            return str(data.get("version") or "unknown")
    except (OSError, urllib.error.URLError, ValueError):
        pass
    return None


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="Gemma-Station",
        description="Runs Gemma 4 models (Artemis v1.2, Sprinkle Vanilla, Official 31B/26B-A4B/12B/E4B, Heretic or any local GGUF) on llama.cpp.",
    )
    p.add_argument("--config", help="Path to gemma-station.json")
    p.add_argument("--preset", help="Curated preset ID or local:<id> model")
    p.add_argument("--model-file", dest="model_file", help="Path to a local Gemma 4 .gguf file to load at start")
    p.add_argument("--backend", choices=VALID_BACKENDS, help="GPU backend: auto (default), cuda, vulkan or rocm")
    p.add_argument("--profile", choices=VALID_TUNING_PROFILES, dest="tuning_profile", help="Gemma 4 tuning profile")
    p.add_argument("--reasoning", choices=REASONING_MODES, dest="reasoning_mode", help="Gemma 4 thinking mode: auto, on, or off")
    p.add_argument("--reasoning-budget", type=int, dest="reasoning_budget", help="Thinking token cap (-1 unlimited, 0 off)")
    p.add_argument("--template", choices=TEMPLATE_MODES, dest="chat_template_mode", help="Chat template: embedded or canonical (2026-07-09 tool-calling fix)")
    p.add_argument("--api-host", dest="api_host", help="IPv4 address to bind API (default: 127.0.0.1)")
    p.add_argument("--api-key", dest="api_key", help="Bearer API key required by clients")
    p.add_argument("--api-port", "--port", type=int, dest="api_port", help="Port of the OpenAI API (default: 8002)")
    p.add_argument("--station-port", type=int, help="Port of the dashboard (default: 8012)")
    p.add_argument("--context", type=int, dest="context_size", help="Context window (0=model default, up to 262144)")
    p.add_argument("--kv-cache", choices=KV_CACHE_CHOICES, dest="kv_cache", help="KV cache format (default: auto)")
    p.add_argument("--slots", type=int, dest="slots", help="Concurrent request slots sharing unified KV (1..4)")
    p.add_argument("--main-first", action="store_true", dest="main_first", default=None,
                   help="Expose gemma-4-subagent with subagent context budget when slots >= 2")
    p.add_argument("--ram-cache-gib", type=int, dest="ram_cache_gib", help="Host-RAM prefix cache in GiB (0..128)")
    p.add_argument("--idle-unload", type=int, dest="idle_unload_minutes", metavar="MINUTES",
                   help="Free the VRAM after this many idle minutes; the next request reloads (0 = never)")
    p.add_argument("--spec-mode", choices=SPEC_MODES, dest="spec_mode", help="Speculative mode (auto, draft-mtp, ngram-mod,draft-mtp, draft-dflash, ngram-mod, none)")
    p.add_argument("--drafter", dest="drafter_override", help="Override drafter (.gguf path, artifact key, or 'none')")
    p.add_argument("--draft-tokens", type=int, dest="draft_tokens", help="Speculative draft tokens per round (0=default, 1..16)")
    p.add_argument("--draft-sampling", choices=DRAFT_SAMPLING_MODES, dest="draft_sampling",
                   help="Speculative draft sampling: probabilistic (default) or greedy")
    p.add_argument("--vision", action="store_true", default=None, help="Load matching multimodal mmproj GGUF")
    p.add_argument("--no-spec", action="store_false", dest="spec_enabled", default=None, help="Disable speculative decoding")
    p.add_argument("--lan", action="store_true", default=None, help="Bind API to 0.0.0.0 (LAN)")
    p.add_argument("--no-autostart", action="store_false", dest="autostart", default=None)
    p.add_argument("--no-window", "--no-browser", action="store_false", dest="open_window", default=None)
    p.add_argument("--no-register-clients", action="store_false", dest="register_clients", default=None)
    p.add_argument("--no-fit-context", action="store_false", dest="fit_context", default=None)
    p.add_argument("--second-gpu", action="store_true", dest="second_gpu", default=None,
                   help="Spread a model over two NVIDIA cards when it does not fit the first")
    p.add_argument("--keep", action="store_const", const="keep", dest="close_action", default=None,
                   help="Keep the model running when the window closes")
    p.add_argument("--gpu", dest="gpu_match", help="Substring of target GPU name (e.g. 5090, 3080)")
    p.add_argument("--models-dir", "--location", dest="models_dir", help="Folder holding downloaded GGUFs")
    p.add_argument("--llama-bin", dest="llama_server_bin", help="Path to llama-server(.exe)")
    p.add_argument("--extra-args", help="Extra arguments appended to llama-server")
    p.add_argument("--extra-env", dest="extra_env", help="Extra KEY=VALUE environment pairs for llama-server")
    p.add_argument("--mock", action="store_true", default=None, help="Run a mock server instead of loading a model on the GPU")
    p.add_argument("--setup", action="store_true", help="Download llama.cpp b12910 + missing preset GGUFs and exit")
    p.add_argument("--scan", action="store_true", help="Scan configured local folders and print discovered Gemma 4 GGUFs as JSON")
    p.add_argument("--check", action="store_true", help="Print installation, GPU and VRAM fit state as JSON")
    p.add_argument("--dry-run", action="store_true", help="Print resulting llama-server command and exit")
    p.add_argument("--list-presets", action="store_true", help="List all curated and local Gemma 4 models with their VRAM estimates")
    p.add_argument("--uninstall", action="store_true",
                   help="Remove the installed app and shortcuts (engine binaries and models are kept)")
    p.add_argument("--version", action="store_true")
    return p


def _detect_selection_and_defaults(config: Config) -> tuple[dict, str, str, LocalLibrary]:
    lib = config.scan_library()
    rows = query_once(config.gpu_match, include_all=True)
    sel = select_relevant_gpu(
        rows, match=config.gpu_match, requested_backend=config.backend, vision=config.vision, library=lib
    )
    backend = sel["backend"]
    preset = config.preset if config.preset_explicit else sel["recommended_preset"]
    return sel, backend, preset, lib


def _utf8_stdio() -> None:
    """Piped or redirected output is UTF-8 on every platform; Windows would use the ANSI code page."""
    for stream in (sys.stdout, sys.stderr):
        try:
            if stream is not None and not stream.isatty():
                stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError, OSError):
            pass


def main(argv: list[str] | None = None) -> int:
    _utf8_stdio()
    args = build_parser().parse_args(argv)
    if args.version:
        _message_box(f"Gemma Station {__version__} (llama.cpp {LLAMA_CPP_TAG})", icon=0x40)
        return 0
    logging.basicConfig(
        filename=str(data_dir() / "station.log"),
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    try:
        overrides = {
            k: getattr(args, k)
            for k in (
                "preset", "backend", "tuning_profile", "reasoning_mode", "reasoning_budget",
                "chat_template_mode", "api_host", "api_key", "api_port", "station_port",
                "context_size", "kv_cache", "slots", "main_first", "ram_cache_gib", "idle_unload_minutes",
                "spec_mode", "drafter_override", "draft_tokens", "draft_sampling", "vision",
                "spec_enabled", "lan", "autostart", "open_window", "close_action", "gpu_match",
                "models_dir", "llama_server_bin", "extra_args", "extra_env",
                "register_clients", "fit_context", "second_gpu", "mock",
            )
            if getattr(args, k, None) is not None
        }
        config = load_config(args.config, overrides)

        # Direct local GGUF loading via --model-file <path>
        if args.model_file:
            mf = Path(args.model_file)
            if not mf.is_file():
                raise FileNotFoundError(f"Model file not found: {args.model_file}")
            meta = inspect_gguf(mf)
            if not meta or meta.get("role") != "target":
                raise ValueError(f"{mf.name} is not a Gemma 4 target GGUF (architecture={meta.get('architecture') if meta else 'invalid'})")
            resolved_path = str(mf.resolve())
            if resolved_path.lower() not in {x.lower() for x in config.custom_models}:
                config.custom_models.append(resolved_path)
            config.preset = local_model_id(resolved_path)
            config.preset_explicit = True

        if args.uninstall:
            _message_box(uninstall_message(config), icon=0x40)
            installer.uninstall_app()
            return 0

        if args.scan:
            lib = config.scan_library()
            print(json.dumps({
                "scanned_dirs": lib.scanned_dirs,
                "targets": [
                    {
                        "id": local_model_id(t["path"]),
                        "filename": t["filename"],
                        "family": t["family"],
                        "quant": t["quant"],
                        "gb": round(t["bytes"] / 1e9, 2),
                        "has_canonical_tool_fix": t["has_canonical_tool_fix"],
                        "path": t["path"],
                    }
                    for t in lib.targets
                ],
                "drafters": [
                    {
                        "filename": d["filename"],
                        "spec_type": d["spec_type"],
                        "embedding_length_out": d.get("embedding_length_out"),
                        "mb": round(d["bytes"] / 1e6, 1),
                        "path": d["path"],
                    }
                    for d in lib.drafters
                ],
                "mmprojs": [
                    {"filename": m["filename"], "mb": round(m["bytes"] / 1e6, 1), "path": m["path"]}
                    for m in lib.mmprojs
                ],
            }, indent=2, ensure_ascii=False))
            return 0

        if args.list_presets:
            sel, backend, _, lib = _detect_selection_and_defaults(config)
            card = kv_card(config, sel["card"], backend)
            catalog = tailored_catalog(
                card,
                backend,
                models_dir=config.resolved_models_dir(),
                vision=config.vision,
                spec_enabled=config.spec_enabled,
                library=lib,
                spec_mode=config.spec_mode,
                drafter_override=config.drafter_override,
            )
            print(f"Gemma Station {__version__} · llama.cpp {LLAMA_CPP_TAG}")
            print(f"GPU: {sel['reason']}\n")
            for item in catalog:
                tag = {
                    "recommended": "DEFAULT ",
                    "tailored": "TAILORED",
                    "compact": "COMPACT ",
                    "too_large": "OVER-VRM",
                }[item["group"]]
                ctx_s = f"{item['context_fit_gpu'] // 1024}K" if item["context_fit_gpu"] else "-"
                inst = " [on disk]" if item["installed"] else ""
                print(
                    f"[{tag}] {item['id']:28s} | {item['family']:11s} | {item['model_gb']:5.1f} GB | "
                    f"ctx: {ctx_s:4s} | {item['kv_k']}/{item['kv_v']} | {item['spec_type']}{inst}"
                )
                print(f"           {item['title']} ({item['role_badge']}) -- {item['note']}")
            return 0

        if args.setup:
            sel, backend, preset, lib = _detect_selection_and_defaults(config)
            print(f"=== {sel['reason']}", flush=True)
            result = provision.provision_preset(
                config, preset, backend=backend, progress=lambda m: print(m, flush=True), library=lib
            )
            if installer.install_needed():
                try:
                    print(f"=== App installed: {installer.install_app()}", flush=True)
                except Exception as exc:
                    print(f"WARNING: Could not install shortcuts ({exc})", flush=True)
            print(json.dumps(result, indent=2, ensure_ascii=False))
            return 0 if result["ready"] else 1

        if args.check:
            sel, backend, preset, lib = _detect_selection_and_defaults(config)
            card = kv_card(config, sel["card"], backend)
            install = provision.check_installation(config, preset, backend=backend, library=lib)
            resolved = provision.resolve_model_paths(config, preset, library=lib)
            catalog = tailored_catalog(
                card,
                backend,
                models_dir=config.resolved_models_dir(),
                vision=config.vision,
                spec_enabled=config.spec_enabled,
                library=lib,
                spec_mode=config.spec_mode,
                drafter_override=config.drafter_override,
            )
            plan = plan_fit(config, preset, resolved, card, sel["all_gpus"], backend)
            fit_cur = plan["fit"]
            print(json.dumps({
                "version": __version__,
                "llama_cpp_tag": LLAMA_CPP_TAG,
                "packaged": installer.is_packaged(),
                "preset": preset,
                "backend_resolved": backend,
                "tuning": config.resolve_tuning(preset, local_meta=resolved.get("target_meta")),
                "gpu_selection": {
                    "auto": sel["auto"],
                    "reason": sel["reason"],
                    "recommended_preset": sel["recommended_preset"],
                },
                "gpu_selected": card,
                "gpus": sel["all_gpus"],
                "library": {
                    "scanned_dirs": lib.scanned_dirs,
                    "targets": len(lib.targets),
                    "drafters": len(lib.drafters),
                    "mmprojs": len(lib.mmprojs),
                },
                "install": install,
                "fit_current_gpu": fit_cur,
                "plan": describe_plan(plan, config, preset, resolved, card),
                "installed_models": [
                    {"id": m["id"], "title": m["title"], "family": m["family"], "context_fit_gpu": m["context_fit_gpu"]}
                    for m in catalog
                    if m["installed"]
                ],
            }, indent=2, ensure_ascii=False))
            return 0

        if args.dry_run:
            sel, backend, preset, lib = _detect_selection_and_defaults(config)
            card = kv_card(config, sel["card"], backend)
            resolved = provision.resolve_model_paths(config, preset, library=lib)
            # The same plan a start acts on: context, KV pair, second card, drafter.
            plan = plan_fit(config, preset, resolved, card, sel["all_gpus"], backend)
            fit = plan["fit"]
            ref_mib = plan["free_mib"]
            ctx = fit["context"] if fit else plan["target_ctx"]
            kv_k = fit["kv_k"] if fit else plan["kv_k"]
            kv_v = fit["kv_v"] if fit else plan["kv_v"]
            if plan["drafter_reason"]:
                resolved = dict(resolved, drafter_path=None, drafter_meta=None, drafter_key=None, spec_type="ngram-mod")
            second = plan["second"]
            server = provision.find_llama_server(config, backend=backend) or (
                provision.backend_bin_dir(config, backend) / ("llama-server.exe" if sys.platform == "win32" else "llama-server")
            )
            gpu_idx = card["index"] if (card and card.get("vendor") == "nvidia") else None
            device_id = resolve_ggml_device(server, card, backend)
            cmd, env = build_command(
                config, server, preset, ctx, kv_k, kv_v,
                backend=backend, gpu_index=gpu_idx, device_id=device_id, resolved=resolved, free_mib=ref_mib,
                second_gpu_index=int(second["index"]) if second else None,
            )
            print(f"# {sel['reason']}")
            for line in describe_plan(plan, config, preset, resolved, card)["notes"]:
                print(f"# {'WARNING: ' if line['tone'] in ('warn', 'bad') else ''}{line['text']}")
            print(f"# Model: {resolved['title']} ({resolved['geometry'].family}) · spec={resolved['spec_type']} · ctx={ctx:,} · KV={kv_k}/{kv_v}")
            if backend == "cuda" and "CUDA_VISIBLE_DEVICES" in env:
                print(f"# CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES={env['CUDA_VISIBLE_DEVICES']}  (GPU: {card['name']})")
            print(" ".join(cmd))
            return 0

        if config.mock and args.api_port is None:
            config.api_port = _free_port()

        if config.open_window and not can_show_window():
            config.open_window = False

        running_ver = _running_instance_version(config.station_port)
        if running_ver is not None:
            if running_ver != __version__:
                _message_box(
                    f"Gemma Station {running_ver} is already running on port {config.station_port}.\n\n"
                    f"Click Quit in the running window first, then launch Gemma Station {__version__}.",
                    icon=0x30,
                )
                return 0
            if config.open_window:
                launch_window(f"http://127.0.0.1:{config.station_port}/")
            return 0

        if installer.image_dir() is not None and not config.mock:
            arguments = list(sys.argv[1:] if argv is None else argv)
            if not arguments and not can_show_window():
                arguments = ["--setup"]
            problem = installer.linux_handover(arguments)
            if problem:
                LOG.warning("app not installed: %s", problem)
                print(f"The app could not be installed ({problem}). Running from the image this time.", file=sys.stderr)

        station = Station(config)
        station.auto_setup = bool(args.setup)
        station.setup_location = config.models_dir or ""

        def stop(signum, frame) -> None:
            station.quit_event.set()

        for sig_name in ("SIGTERM", "SIGHUP"):
            if hasattr(signal, sig_name):
                try:
                    signal.signal(getattr(signal, sig_name), stop)
                except (ValueError, OSError):
                    pass

        return station.run()
    except OSError as exc:
        LOG.exception("startup failed")
        _message_box(f"Gemma Station could not start:\n{exc}\n\nIs the dashboard port already in use?")
        return 1
    except (ValueError, json.JSONDecodeError) as exc:
        LOG.exception("configuration error")
        _message_box(f"Error in the configuration:\n{exc}")
        return 2
    except Exception as exc:
        LOG.exception("fatal")
        _message_box(f"Gemma Station crashed:\n{exc!r}\n\nDetails: {data_dir() / 'station.log'}")
        return 3


if __name__ == "__main__":
    raise SystemExit(main())
