"""Mock server for development and unit tests without a GPU or loading real weights.

Emulates a live llama-server b12910 Gemma 4 instance (/health, /metrics with 4-position MTP
acceptance counters, /slots, /v1/models) and telemetry for two GPUs (RTX 5090 and RTX 3080 Ti).
"""

from __future__ import annotations

import json
import math
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .config import (
    LLAMA_CPP_TAG,
    MODEL_ID,
    PRESETS,
    Config,
    compute_subagent_context,
    geometry_for_preset,
)
from . import provision
from .gguf_meta import LocalLibrary
from .gpu import gpu_key
from .supervisor import LogBuffer, plan_fit


class MockEngine:
    def __init__(self, config: Config) -> None:
        self.config = config
        self.log = LogBuffer()
        self.state = "idle"
        self.preset = config.preset
        self.backend = "cuda"
        rows = MockGpuMonitor()._build_rows()
        # The mock cards as they are before a model is loaded.
        self.free_at_start: dict[str, float] = {gpu_key(rows[0]): 31100.0, gpu_key(rows[1]): 11868.0}
        self.context, self.kv_k, self.kv_v = self._planned()
        self.slots = config.slots
        self.subagent_context, self.subagent_fits = compute_subagent_context(
            self.context, self.slots, config.main_first
        )
        p = PRESETS.get(self.preset)
        self.active_title = p["title"] if p else self.preset
        self.active_short = p["short"] if p else self.preset
        self.active_variant = p["variant"] if p else self.preset
        self.active_family = geometry_for_preset(self.preset).family
        self.active_spec_type = (p["spec_type"] if p else "draft-mtp") if config.spec_enabled else "none"
        self.active_drafter = "mtp-Artemis-31B-v1.2-Q8_0.gguf" if "artemis" in self.preset else ""
        self.active_tuning = config.resolve_tuning(self.preset)
        self.before_start = None
        self.message = ""
        self.error: dict | None = None
        self.warnings: list[str] = []
        self.preflight: list[dict] = []
        self.gpu_processes: list[dict] = []
        self.facts: dict = {
            "llama_build": LLAMA_CPP_TAG,
            "kv_tokens": self.context,
            "kv_type": f"{self.kv_k}/{self.kv_v}",
            "backend": "cuda (mock)",
            "profile": self.active_tuning["profile"],
            "reasoning": self.active_tuning["reasoning"],
            "spec_type": self.active_spec_type,
        }
        self.clients: dict = {}
        self.external = False
        self.generation = 0
        self.started_at = 0.0
        self.ready_at = 0.0
        self._httpd: ThreadingHTTPServer | None = None
        self._t0 = time.time()
        self._prompt_new = 3600
        self._prompt_cached = 19200
        self._gen_tokens = 0
        self._drafts = 0
        self._draft_tokens = 0
        self._accepted = 0
        self._per_pos = [0] * 4
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._sim_thread: threading.Thread | None = None

    def _planned(self) -> tuple[int, str, str]:
        """Context and KV pair as a real start plans them on the empty mock RTX 5090."""
        rows = [dict(row, mem_free=self.free_at_start[gpu_key(row)]) for row in MockGpuMonitor()._build_rows()]
        resolved = provision.resolve_model_paths(self.config, self.preset, library=LocalLibrary())
        plan = plan_fit(self.config, self.preset, resolved, rows[0], rows, "cuda", preview=True)
        fit = plan["fit"]
        if fit:
            return int(fit["context"]), fit["kv_k"], fit["kv_v"]
        return int(plan["target_ctx"]), plan["kv_k"], plan["kv_v"]

    def snapshot(self) -> dict:
        return {
            "state": self.state,
            "preset": self.preset,
            "backend": self.backend,
            "context": self.context,
            "kv_k": self.kv_k,
            "kv_v": self.kv_v,
            "slots": self.slots,
            "subagent_context": self.subagent_context,
            "subagent_fits": self.subagent_fits,
            "active_title": self.active_title,
            "active_short": self.active_short,
            "active_family": self.active_family,
            "active_spec_type": self.active_spec_type,
            "active_drafter": self.active_drafter,
            "active_tuning": dict(self.active_tuning),
            "fit": {
                "context": self.context,
                "kv_gib": 5.8,
                "fixed_gib": 22.1,
                "needed_gib": 28.75,
                "kv_k": self.kv_k,
                "kv_v": self.kv_v,
                "kv_downgraded": False,
            },
            "message": self.message,
            "error": self.error,
            "warning": " · ".join(self.warnings) if self.warnings else None,
            "warnings": list(self.warnings),
            "preflight": list(self.preflight),
            "gpu_processes": list(self.gpu_processes),
            "facts": dict(self.facts),
            "clients": dict(self.clients),
            "external": self.external,
            "generation": self.generation,
            "started_at": self.started_at,
            "ready_at": self.ready_at,
            "command": ["llama-server", "--mock", "--model", self.active_short],
        }

    def phases(self) -> list[dict]:
        return [{"key": "mock", "label": "Start mock Gemma 4 server", "status": "done", "typical": 1, "seconds": 0.2}]

    def refresh_clients(self, write: bool = False) -> dict:
        return self.clients

    def check_external(self) -> bool:
        return False

    def external_gone(self) -> None:
        self.state = "stopped"

    def mark_ready(self) -> None:
        self.state = "ready"
        self.ready_at = time.time()

    def start(self, preset_name: str | None = None, force: bool = False) -> bool:
        if self.before_start is not None:
            self.before_start()
        if preset_name and (preset_name in PRESETS or preset_name.startswith("local:")):
            self.preset = preset_name
        p = PRESETS.get(self.preset)
        self.active_title = p["title"] if p else self.preset
        self.active_short = p["short"] if p else self.preset
        self.active_variant = p["variant"] if p else self.preset
        self.active_family = geometry_for_preset(self.preset).family
        self.active_spec_type = (p["spec_type"] if p else "draft-mtp") if self.config.spec_enabled else "none"
        self.active_tuning = self.config.resolve_tuning(self.preset)
        self.context, self.kv_k, self.kv_v = self._planned()
        self.slots = self.config.slots
        self.subagent_context, self.subagent_fits = compute_subagent_context(
            self.context, self.slots, self.config.main_first
        )
        self.facts.update({
            "kv_tokens": self.context,
            "kv_type": f"{self.kv_k}/{self.kv_v}",
            "backend": "cuda (mock)",
            "profile": self.active_tuning["profile"],
            "reasoning": self.active_tuning["reasoning"],
            "spec_type": self.active_spec_type,
        })
        if self.state == "ready":
            return False
        self.generation += 1
        self.started_at = time.time()
        self._stop.clear()
        self._start_http()
        self.state = "ready"
        self.ready_at = time.time()
        self.log.add(f"=== Mock Gemma 4 ready ({self.active_title}, {self.active_tuning['profile']}).", "step")
        self._sim_thread = threading.Thread(target=self._simulate, daemon=True)
        self._sim_thread.start()
        return True

    def stop(self) -> None:
        self._stop.set()
        self.state = "stopped"
        self.message = "Stopped"
        with self._lock:
            httpd, self._httpd = self._httpd, None
        if httpd is not None:
            httpd.shutdown()
            httpd.server_close()

    def shutdown(self) -> None:
        self.stop()

    def _simulate(self) -> None:
        tick = 0
        is_moe = "26b" in self.preset
        pace = 215 if is_moe else 118
        while not self._stop.is_set():
            tick += 1
            if tick % 10 < 7:
                self._gen_tokens += pace
                drafts = 40 if is_moe else 34
                self._drafts += drafts
                self._draft_tokens += drafts * 4
                rates = (0.84, 0.68, 0.51, 0.36)
                for idx, r in enumerate(rates):
                    inc = int(round(drafts * r))
                    self._per_pos[idx] += inc
                    self._accepted += inc
            elif tick % 10 == 7:
                self._prompt_new += 1200
                self._prompt_cached += 18800
            self._stop.wait(1.0)

    def _render_metrics(self) -> str:
        elapsed = max(1.0, time.time() - self._t0)
        running = 1 if int(elapsed) % 10 < 7 else 0
        base_tps = 215.0 if "26b" in self.preset else 118.0
        pf_tps = 3800.0 if "26b" in self.preset else 2450.0
        lines = [
            f"llamacpp:prompt_tokens_total {self._prompt_new}",
            f"llamacpp:prompt_tokens_cached_total {self._prompt_cached}",
            f"llamacpp:prompt_seconds_total {round(self._prompt_new / pf_tps, 3)}",
            f"llamacpp:tokens_predicted_total {self._gen_tokens}",
            f"llamacpp:tokens_predicted_seconds_total {round(self._gen_tokens / base_tps, 3)}",
            f"llamacpp:n_decode_total {max(1, self._drafts)}",
            f"llamacpp:n_tokens_max {min(self.context, 22800)}",
            f"llamacpp:spec_decode_num_drafts_total {self._drafts}",
            f"llamacpp:spec_decode_num_draft_tokens_total {self._draft_tokens}",
            f"llamacpp:spec_decode_num_accepted_tokens_total {self._accepted}",
            f"llamacpp:prompt_tokens_seconds {pf_tps}",
            f"llamacpp:predicted_tokens_seconds {round(base_tps + 6.0 * math.sin(elapsed), 1)}",
            f"llamacpp:requests_processing {running}",
            "llamacpp:requests_deferred 0",
        ]
        for idx, val in enumerate(self._per_pos):
            lines.append(f'llamacpp:spec_decode_num_accepted_tokens_per_pos_total{{position="{idx}"}} {val}')
        return "\n".join(lines) + "\n"

    def _start_http(self) -> None:
        engine = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):
                return

            def do_GET(self):
                if self.path == "/health":
                    body = b'{"status":"ok"}'
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                elif self.path == "/metrics":
                    body = engine._render_metrics().encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "text/plain; charset=utf-8")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                elif self.path == "/slots":
                    elapsed = max(1.0, time.time() - engine._t0)
                    running = int(elapsed) % 10 < 7
                    body = json.dumps([{
                        "id": 0,
                        "n_ctx": engine.context,
                        "speculative": True,
                        "is_processing": running,
                        "id_task": int(elapsed // 10) + 1,
                        "n_prompt_tokens": 22800,
                        "n_prompt_tokens_processed": 22800 if running else 0,
                        "n_prompt_tokens_cache": 19200 if running else 0,
                        "next_token": [{"n_decoded": engine._gen_tokens if running else 0, "n_remain": 512}],
                    }]).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                elif self.path == "/v1/models":
                    body = json.dumps({"object": "list", "data": [{"id": MODEL_ID}]}).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                else:
                    self.send_error(404)

        self._httpd = ThreadingHTTPServer(("127.0.0.1", self.config.api_port), Handler)
        threading.Thread(target=self._httpd.serve_forever, daemon=True).start()


class MockGpuMonitor:
    def __init__(self, preset: str = "artemis-v1.2-q5ks-32g") -> None:
        self.preset = preset
        self.match = ""
        self.error: str | None = None
        self.latest: dict | None = None
        self.all_gpus: list[dict] = []
        self.selection: dict | None = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _build_rows(self, dt: float = 0.0) -> list[dict]:
        rtx5090 = {
            "index": 0,
            "name": "NVIDIA GeForce RTX 5090 (Mock)",
            "short_name": "RTX 5090 (Mock)",
            "vendor": "nvidia",
            "discrete": True,
            "supported": True,
            "backend": "cuda",
            "recommended_preset": "artemis-v1.2-q5ks-32g",
            "free_fit_preset": "artemis-v1.2-q5ks-32g",
            "fits_now": True,
            "role": "primary",
            "selected": True,
            "util": round(84.0 + 7.0 * math.sin(dt / 2.0), 1),
            "mem_used": 27900.0,
            "mem_total": 32607.0,
            "mem_free": 4707.0,
            "power": round(325.0 + 18.0 * math.sin(dt / 3.0), 1),
            "power_limit": 575.0,
            "temp": round(64.0 + 2.0 * math.sin(dt / 5.0), 1),
            "fan": 42.0,
            "source": "mock",
            "t": round(time.time(), 3),
        }
        rtx3080ti = {
            "index": 1,
            "name": "NVIDIA GeForce RTX 3080 Ti (Mock)",
            "short_name": "RTX 3080 Ti (Mock)",
            "vendor": "nvidia",
            "discrete": True,
            "supported": True,
            "backend": "cuda",
            "recommended_preset": "gemma4-12b-q4xl-12g",
            "free_fit_preset": "gemma4-12b-q4xl-12g",
            "fits_now": True,
            "role": "eligible",
            "selected": False,
            "util": 2.0,
            "mem_used": 420.0,
            "mem_total": 12288.0,
            "mem_free": 11868.0,
            "power": 28.0,
            "power_limit": 350.0,
            "temp": 41.0,
            "fan": 0.0,
            "source": "mock",
            "t": round(time.time(), 3),
        }
        return [rtx5090, rtx3080ti]

    def discover_now(self, timeout: float = 8.0) -> dict:
        rows = self._build_rows(0.0)
        card = rows[1] if ("3080" in self.match.lower() or self.match == "1") else rows[0]
        for r in rows:
            r["selected"] = r is card
            r["role"] = "primary" if r is card else "eligible"
        self.all_gpus = rows
        self.latest = card
        self.selection = {
            "card": card,
            "all_gpus": rows,
            "auto": not bool(self.match),
            "backend": card["backend"],
            "recommended_preset": card["recommended_preset"],
            "alternate_free_gpu": None,
            "reason": f"Mock GPU: {card['short_name']} ({card['backend']})",
        }
        return self.selection

    def set_match(self, match: str) -> dict:
        self.match = match
        return self.discover_now()

    def start(self) -> None:
        self.discover_now()
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()

    def _run(self) -> None:
        t0 = time.time()
        while not self._stop.is_set():
            rows = self._build_rows(time.time() - t0)
            card = rows[1] if ("3080" in self.match.lower() or self.match == "1") else rows[0]
            for r in rows:
                r["selected"] = r is card
                r["role"] = "primary" if r is card else "eligible"
            self.all_gpus = rows
            self.latest = card
            self._stop.wait(1.0)
