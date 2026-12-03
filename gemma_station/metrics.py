"""Prometheus /metrics + live /slots + slot timing parser for llama-server (b12910+).

Combines /metrics counters, /slots live token state, and `slot print_timing` stdout lines to provide
smooth 1-second live tok/s, prefill progress, zero completion-spike artifacts, and trimmed per-position
MTP/DFlash draft acceptance bars.
"""

from __future__ import annotations

import re
import time
from collections import deque

_SAMPLE = re.compile(r"^([A-Za-z_:][A-Za-z0-9_:]*)(?:\{(.*)\})?\s+(\S+)(?:\s+\S+)?$")
_LABEL = re.compile(r'([A-Za-z_][A-Za-z0-9_]*)="((?:[^"\\]|\\.)*)"')


def parse_prometheus(text: str) -> dict[str, list[tuple[dict[str, str], float]]]:
    samples: dict[str, list[tuple[dict[str, str], float]]] = {}
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        match = _SAMPLE.match(line)
        if not match:
            continue
        name, label_text, value_text = match.groups()
        try:
            value = float(value_text)
        except ValueError:
            continue
        if value != value:  # NaN
            continue
        labels = {key: val.replace('\\"', '"') for key, val in _LABEL.findall(label_text or "")}
        samples.setdefault(name, []).append((labels, value))
    return samples


def _total(samples: dict, *names: str) -> float | None:
    for name in names:
        rows = samples.get(name)
        if rows:
            return sum(value for _, value in rows)
    return None


def _by_label(samples: dict, label: str, *names: str) -> dict[str, float]:
    for name in names:
        rows = samples.get(name)
        if rows:
            out: dict[str, float] = {}
            for labels, value in rows:
                key = labels.get(label, "")
                out[key] = out.get(key, 0.0) + value
            return out
    return {}


COUNTER_KEYS = (
    "prompt_tokens_processed",
    "prompt_tokens_cached",
    "prompt_seconds",
    "generation_tokens",
    "decode_seconds",
    "drafts",
    "draft_tokens",
    "accepted_tokens",
)


def extract(samples: dict) -> dict:
    """Flatten the llama-server --metrics families used by the dashboard."""
    per_pos_raw = _by_label(samples, "position", "llamacpp:spec_decode_num_accepted_tokens_per_pos_total")
    per_pos: dict[int, float] = {}
    for key, value in per_pos_raw.items():
        try:
            per_pos[int(key)] = value
        except ValueError:
            continue

    def number(*names: str) -> float:
        return _total(samples, *names) or 0.0

    prompt_new = number("llamacpp:prompt_tokens_total")
    prompt_cached = number("llamacpp:prompt_tokens_cached_total")
    return {
        "running": number("llamacpp:requests_processing"),
        "waiting": number("llamacpp:requests_deferred"),
        "n_tokens_max": number("llamacpp:n_tokens_max"),
        "prompt_tokens_processed": prompt_new,
        "prompt_tokens_cached": prompt_cached,
        "prompt_tokens_total": prompt_new + prompt_cached,
        "prompt_seconds": number("llamacpp:prompt_seconds_total"),
        "generation_tokens": number("llamacpp:tokens_predicted_total"),
        "decode_seconds": number("llamacpp:tokens_predicted_seconds_total"),
        "prompt_tps_gauge": number("llamacpp:prompt_tokens_seconds"),
        "decode_tps_gauge": number("llamacpp:predicted_tokens_seconds"),
        "drafts": number("llamacpp:spec_decode_num_drafts_total"),
        "draft_tokens": number("llamacpp:spec_decode_num_draft_tokens_total"),
        "accepted_tokens": number("llamacpp:spec_decode_num_accepted_tokens_total"),
        "accepted_per_pos": per_pos,
    }


def _ratio(numerator: float, denominator: float) -> float | None:
    return numerator / denominator if denominator and denominator > 0 else None


def _trim_per_pos(per_pos: dict[int, float], drafts: float) -> list[tuple[int, float]]:
    if drafts <= 0 or not per_pos:
        return []
    last_nz = max((pos for pos, val in per_pos.items() if val > 0), default=-1)
    if last_nz < 0:
        return []
    return [
        (pos, round(min(1.0, per_pos.get(pos, 0.0) / drafts), 4))
        for pos in range(last_nz + 1)
    ]


def summarize_slots(slots: list[dict] | None) -> dict | None:
    """Aggregate live token counters from llama-server GET /slots."""
    if not isinstance(slots, list) or not slots:
        return None
    processing = 0
    decoded_total = 0
    prompt_done = 0
    prompt_total = 0
    current_tokens = 0
    n_ctx = 0
    task_sig: list[tuple] = []
    for slot in slots:
        if not isinstance(slot, dict):
            continue
        ctx = int(slot.get("n_ctx") or 0)
        if ctx > n_ctx:
            n_ctx = ctx
        pt_tot = int(slot.get("n_prompt_tokens") or 0)
        pt_proc = int(slot.get("n_prompt_tokens_processed") or 0)
        pt_cache = int(slot.get("n_prompt_tokens_cache") or 0)
        next_list = slot.get("next_token")
        n_dec = 0
        if isinstance(next_list, list) and next_list and isinstance(next_list[0], dict):
            n_dec = int(next_list[0].get("n_decoded") or 0)
        if slot.get("is_processing"):
            processing += 1
            decoded_total += max(0, n_dec)
            prompt_done += max(0, pt_proc)
            prompt_total += max(0, pt_tot, pt_proc + pt_cache)
            current_tokens = max(current_tokens, pt_tot, pt_proc + pt_cache, pt_proc + max(0, n_dec))
            task_sig.append((slot.get("id"), slot.get("id_task")))
        else:
            current_tokens = max(current_tokens, pt_tot)
    return {
        "processing": processing,
        "n_decoded": decoded_total,
        "n_prompt_processed": prompt_done,
        "n_prompt_total": prompt_total,
        "current_tokens": current_tokens,
        "n_ctx": n_ctx,
        "task_sig": tuple(task_sig),
    }


class Tracker:
    """Turn successive /metrics + /slots + log-timing snapshots into live rates and per-request rows."""

    SPEED_WINDOW_SECONDS = 3.0

    def __init__(self, max_requests: int = 60, context_limit: int = 262144) -> None:
        self.context_limit = max(1, context_limit)
        self.requests: deque[dict] = deque(maxlen=max_requests)
        self.request_seq = 0
        self._previous: dict | None = None
        self._mark: dict | None = None
        self._was_running = False
        self._last_t: float | None = None
        self._window: deque[tuple[float, float]] = deque()
        self._slot_task_sig: tuple = ()
        self._slot_decode_window: deque[tuple[float, int]] = deque()
        self._slot_prefill_window: deque[tuple[float, int]] = deque()
        self._slot_decode_start: float | None = None
        self._slot_prefill_start: float | None = None
        self._saw_live_decode = False
        self._activity = "idle"
        self._activity_since = time.time()
        self._ttft_sum = 0.0
        self._ttft_count = 0
        self.latest: dict | None = None

    def reset(self, context_limit: int | None = None) -> None:
        if context_limit:
            self.context_limit = max(1, context_limit)
        self._previous = None
        self._mark = None
        self._was_running = False
        self._last_t = None
        self._window.clear()
        self._reset_slot_windows()
        self._saw_live_decode = False
        self._ttft_sum = 0.0
        self._ttft_count = 0
        self.latest = None
        self._set_activity("idle", time.time())

    def _reset_slot_windows(self) -> None:
        self._slot_task_sig = ()
        self._slot_decode_window.clear()
        self._slot_prefill_window.clear()
        self._slot_decode_start = None
        self._slot_prefill_start = None

    def _set_activity(self, activity: str, now: float) -> None:
        if activity != self._activity:
            self._activity = activity
            self._activity_since = now

    def update(
        self,
        snapshot: dict,
        now: float | None = None,
        slots: list[dict] | None = None,
        slot_log: dict | None = None,
    ) -> dict:
        now = time.time() if now is None else now
        previous = self._previous
        if previous is not None and any(
            snapshot[k] < previous[k] for k in COUNTER_KEYS if k in snapshot and k in previous
        ):
            previous = None
            self._window.clear()
            self._reset_slot_windows()
            self._was_running = False
            self._saw_live_decode = False
            self._ttft_sum = 0.0
            self._ttft_count = 0
        if previous is None or self._mark is None:
            self._mark = dict(snapshot)

        slot_info = summarize_slots(slots)
        log_fresh = bool(
            slot_log
            and slot_log.get("active")
            and (now - float(slot_log.get("updated_at") or 0.0)) <= 6.0
        )

        running_count = max(
            int(snapshot["running"]),
            slot_info["processing"] if slot_info else 0,
            1 if log_fresh else 0,
        )
        running = running_count > 0

        self._window.append((now, snapshot["generation_tokens"]))
        while len(self._window) > 2 and now - self._window[0][0] > self.SPEED_WINDOW_SECONDS:
            self._window.popleft()
        oldest_time, oldest_tokens = self._window[0]
        span = now - oldest_time
        counter_delta_win = snapshot["generation_tokens"] - oldest_tokens
        counter_delta_tick = snapshot["generation_tokens"] - previous["generation_tokens"] if previous else 0.0
        counter_decode_s_tick = snapshot["decode_seconds"] - previous["decode_seconds"] if previous else 0.0

        live_decode_tps: float | None = None
        live_prefill_tps: float | None = None
        live_n_gen: int | None = None
        prefill_progress: float | None = None

        if slot_info and slot_info["processing"] > 0:
            sig = slot_info["task_sig"]
            if sig != self._slot_task_sig:
                self._reset_slot_windows()
                self._slot_task_sig = sig
                self._slot_prefill_start = self._last_t if self._last_t and (now - self._last_t) <= 2.5 else now
            n_dec = slot_info["n_decoded"]
            pt_proc = slot_info["n_prompt_processed"]
            pt_tot = slot_info["n_prompt_total"]
            if n_dec > 0:
                live_n_gen = n_dec
                if self._slot_decode_start is None:
                    self._slot_decode_start = self._last_t if self._last_t and (now - self._last_t) <= 2.5 else now
                self._slot_decode_window.append((now, n_dec))
                while len(self._slot_decode_window) > 2 and now - self._slot_decode_window[0][0] > self.SPEED_WINDOW_SECONDS:
                    self._slot_decode_window.popleft()
                dt = now - self._slot_decode_window[0][0]
                dn = n_dec - self._slot_decode_window[0][1]
                if dt >= 0.4 and dn > 0:
                    live_decode_tps = dn / dt
                elif self._slot_decode_start is not None and now - self._slot_decode_start >= 0.25:
                    live_decode_tps = n_dec / (now - self._slot_decode_start)
            elif pt_proc > 0:
                self._slot_prefill_window.append((now, pt_proc))
                while len(self._slot_prefill_window) > 2 and now - self._slot_prefill_window[0][0] > self.SPEED_WINDOW_SECONDS:
                    self._slot_prefill_window.popleft()
                dt_p = now - self._slot_prefill_window[0][0]
                dn_p = pt_proc - self._slot_prefill_window[0][1]
                if dt_p >= 0.4 and dn_p > 0:
                    live_prefill_tps = dn_p / dt_p
                elif self._slot_prefill_start is not None and now - self._slot_prefill_start >= 0.25:
                    live_prefill_tps = pt_proc / (now - self._slot_prefill_start)
                if pt_tot > 0:
                    prefill_progress = min(1.0, pt_proc / pt_tot)
        elif not running:
            self._reset_slot_windows()

        if log_fresh and slot_log:
            if slot_log.get("phase") == "decode":
                if live_decode_tps is None and slot_log.get("tg_3s"):
                    live_decode_tps = float(slot_log["tg_3s"])
                if live_n_gen is None and slot_log.get("n_gen"):
                    live_n_gen = int(slot_log["n_gen"])
            elif slot_log.get("phase") == "prefill":
                if live_prefill_tps is None and slot_log.get("prefill_tps"):
                    live_prefill_tps = float(slot_log["prefill_tps"])
                if prefill_progress is None and slot_log.get("prefill_progress") is not None:
                    prefill_progress = float(slot_log["prefill_progress"])

        speed = 0.0
        if running:
            if live_decode_tps is not None and live_decode_tps > 0:
                speed = live_decode_tps
                self._saw_live_decode = True
                self._set_activity("decode", now)
            elif live_n_gen and live_n_gen > 0:
                self._saw_live_decode = True
                self._set_activity("decode", now)
            elif counter_delta_tick > 0 and span > 0:
                speed = counter_delta_win / span
                self._saw_live_decode = True
                self._set_activity("decode", now)
            else:
                self._set_activity("prefill", now)
        else:
            self._set_activity("idle", now)
            if self._was_running and not self._saw_live_decode and counter_delta_tick > 0:
                if counter_decode_s_tick > 0:
                    speed = counter_delta_tick / counter_decode_s_tick
                elif span > 0:
                    speed = counter_delta_win / span
            if counter_delta_tick > 0:
                self._window.clear()
                self._window.append((now, snapshot["generation_tokens"]))
            self._saw_live_decode = False

        gen_delta_mark = snapshot["generation_tokens"] - self._mark["generation_tokens"]
        prompt_delta_mark = snapshot["prompt_tokens_total"] - self._mark["prompt_tokens_total"]
        if (self._was_running and not running and (gen_delta_mark > 0 or prompt_delta_mark > 0)) or (
            not running and not self._was_running and gen_delta_mark > 0 and previous is not None
        ):
            self._record_request(snapshot, now)
            self._mark = dict(snapshot)

        self._was_running = running
        self._last_t = now
        self._previous = dict(snapshot)

        ctx_cap = max(1, (slot_info["n_ctx"] if slot_info and slot_info["n_ctx"] > 0 else 0) or self.context_limit)
        current_tokens = (
            slot_info["current_tokens"]
            if (slot_info and slot_info["current_tokens"] > 0)
            else int(snapshot["n_tokens_max"])
        )
        kv_est = min(1.0, current_tokens / ctx_cap)

        drafts = snapshot["drafts"]
        draft_tokens = snapshot["draft_tokens"]
        accepted = snapshot["accepted_tokens"]
        prompt_total = snapshot["prompt_tokens_total"]
        cached = snapshot["prompt_tokens_cached"]
        trimmed_pos = _trim_per_pos(snapshot["accepted_per_pos"], drafts)
        per_pos_pct = [{"pos": pos, "rate": rate} for pos, rate in trimmed_pos]

        avg_prompt_tps = (
            snapshot["prompt_tokens_processed"] / snapshot["prompt_seconds"]
            if snapshot["prompt_seconds"] > 0 and snapshot["prompt_tokens_processed"] > 0
            else snapshot["prompt_tps_gauge"]
        )
        avg_decode_tps = (
            snapshot["generation_tokens"] / snapshot["decode_seconds"]
            if snapshot["decode_seconds"] > 0 and snapshot["generation_tokens"] > 0
            else snapshot["decode_tps_gauge"]
        )

        self.latest = {
            "t": round(now, 3),
            "activity": self._activity,
            "activity_since": round(self._activity_since, 3),
            "activity_seconds": round(now - self._activity_since, 1),
            "running": running_count,
            "waiting": int(snapshot["waiting"]),
            "tps": round(max(0.0, speed), 1),
            "prompt_tps": round(live_prefill_tps if live_prefill_tps is not None else avg_prompt_tps, 1),
            "decode_tps": round(live_decode_tps if live_decode_tps is not None else avg_decode_tps, 1),
            "n_gen": live_n_gen,
            "prefill_progress": round(prefill_progress, 3) if prefill_progress is not None else None,
            "kv": round(kv_est, 4),
            "n_tokens_current": int(current_tokens),
            "n_tokens_max": int(snapshot["n_tokens_max"]),
            "cache_hit_rate": round(_ratio(cached, prompt_total) or 0.0, 4) if prompt_total > 0 else None,
            "draft_accept_rate": round(_ratio(accepted, draft_tokens) or 0.0, 4) if draft_tokens > 0 else None,
            "tokens_per_round": round(1.0 + accepted / drafts, 2) if drafts > 0 else None,
            "per_pos": per_pos_pct,
        }
        return self.latest

    def _record_request(self, snapshot: dict, now: float) -> None:
        mark = self._mark
        assert mark is not None
        prompt_new = max(0.0, snapshot["prompt_tokens_processed"] - mark["prompt_tokens_processed"])
        cached = max(0.0, snapshot["prompt_tokens_cached"] - mark["prompt_tokens_cached"])
        prompt_total = prompt_new + cached
        output = max(0.0, snapshot["generation_tokens"] - mark["generation_tokens"])
        prefill_s = max(0.0, snapshot["prompt_seconds"] - mark["prompt_seconds"])
        decode_s = max(0.0, snapshot["decode_seconds"] - mark["decode_seconds"])
        drafts = max(0.0, snapshot["drafts"] - mark["drafts"])
        accepted = max(0.0, snapshot["accepted_tokens"] - mark["accepted_tokens"])
        if prefill_s > 0:
            self._ttft_sum += prefill_s
            self._ttft_count += 1
        self.request_seq += 1
        self.requests.appendleft({
            "seq": self.request_seq,
            "t": round(now, 3),
            "count": 1,
            "prompt_tokens": int(round(prompt_total)),
            "prompt_new": int(round(prompt_new)),
            "cached_tokens": int(round(cached)),
            "output_tokens": int(round(output)),
            "ttft_s": round(prefill_s, 2) if prefill_s > 0 else None,
            "prefill_tps": round(prompt_new / prefill_s, 1) if prefill_s > 0 and prompt_new > 0 else None,
            "decode_tps": round(output / decode_s, 1) if decode_s > 0 and output > 0 else None,
            "tokens_per_round": round(1.0 + accepted / drafts, 2) if drafts > 0 else None,
        })

    def totals(self) -> dict | None:
        if self._previous is None:
            return None
        s = self._previous
        drafts = s["drafts"]
        draft_tokens = s["draft_tokens"]
        accepted = s["accepted_tokens"]
        prompt_total = s["prompt_tokens_total"]
        cached = s["prompt_tokens_cached"]
        per_pos_list = [rate for _, rate in _trim_per_pos(s["accepted_per_pos"], drafts)]
        prefill_tps_avg = (
            round(s["prompt_tokens_processed"] / s["prompt_seconds"], 1)
            if s["prompt_seconds"] > 0 and s["prompt_tokens_processed"] > 0
            else (round(s["prompt_tps_gauge"], 1) if s["prompt_tps_gauge"] > 0 else None)
        )
        decode_tps_avg = (
            round(s["generation_tokens"] / s["decode_seconds"], 1)
            if s["decode_seconds"] > 0 and s["generation_tokens"] > 0
            else (round(s["decode_tps_gauge"], 1) if s["decode_tps_gauge"] > 0 else None)
        )
        return {
            "requests": self.request_seq,
            "prompt_tokens": int(prompt_total),
            "prompt_tokens_cached": int(cached),
            "generation_tokens": int(s["generation_tokens"]),
            "ttft_avg_s": round(self._ttft_sum / self._ttft_count, 2) if self._ttft_count else None,
            "prefill_tps_avg": prefill_tps_avg,
            "decode_tps_avg": decode_tps_avg,
            "prefix_hit_rate": round(cached / prompt_total, 4) if prompt_total > 0 else None,
            "accept_length": round(1.0 + accepted / drafts, 2) if drafts > 0 else None,
            "accept_rate": round(accepted / draft_tokens, 4) if draft_tokens > 0 else None,
            "accept_per_pos": per_pos_list,
            "deferred": int(s["waiting"]),
            "drafts": int(drafts),
            "draft_tokens": int(draft_tokens),
            "accepted_tokens": int(accepted),
        }
