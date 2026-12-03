"""Dashboard-editable settings: validation, local network addresses and change classification."""

from __future__ import annotations

import dataclasses
import ipaddress
import json
import os
import re
import shutil
import socket
import subprocess
import threading
import time
from pathlib import Path

from .config import (
    AGENT_IDS,
    ANY_HOST,
    API_KEY_PATTERN,
    ARTIFACTS,
    DRAFT_SAMPLING_MODES,
    KV_CACHE_CHOICES,
    LOCAL_HOST,
    MAX_DRAFT_TOKENS,
    MAX_IDLE_UNLOAD_MINUTES,
    MAX_RAM_CACHE_GIB,
    MAX_SLOTS,
    MIN_FIT_CONTEXT,
    NATIVE_MAX_CONTEXT,
    PRESETS,
    REASONING_MODES,
    SPEC_MODES,
    TEMPLATE_MODES,
    VALID_TUNING_PROFILES,
    Config,
)
from .gguf_meta import inspect_gguf

NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)

# Applied when the model starts: changes wait for the next start while llama-server is running.
MODEL_KEYS = (
    "preset",
    "api_host",
    "api_port",
    "api_key",
    "context_size",
    "kv_cache",
    "slots",
    "main_first",
    "tuning_profile",
    "reasoning_mode",
    "reasoning_budget",
    "chat_template_mode",
    "temp",
    "top_p",
    "top_k",
    "min_p",
    "repeat_penalty",
    "presence_penalty",
    "dry_multiplier",
    "spec_enabled",
    "spec_mode",
    "drafter_override",
    "draft_tokens",
    "draft_sampling",
    "ram_cache_gib",
    "idle_unload_minutes",
    "vision",
    "fit_context",
    "second_gpu",
    "extra_args",
    "extra_env",
)
# Applied immediately without restarting llama-server.
APP_KEYS = ("autostart", "close_action", "check_updates", "agents", "scan_dirs")
# Dashboard's own listening port: applies next time Gemma Station starts.
RESTART_KEYS = ("station_port",)
EDITABLE = MODEL_KEYS + APP_KEYS + RESTART_KEYS

KINDS: dict[str, type | tuple[type, ...]] = {
    "preset": str,
    "api_host": str,
    "api_port": int,
    "api_key": str,
    "station_port": int,
    "context_size": int,
    "kv_cache": str,
    "slots": int,
    "main_first": bool,
    "tuning_profile": str,
    "reasoning_mode": str,
    "reasoning_budget": int,
    "chat_template_mode": str,
    "temp": (int, float),
    "top_p": (int, float),
    "top_k": int,
    "min_p": (int, float),
    "repeat_penalty": (int, float),
    "presence_penalty": (int, float),
    "dry_multiplier": (int, float),
    "spec_enabled": bool,
    "spec_mode": str,
    "drafter_override": str,
    "draft_tokens": int,
    "draft_sampling": str,
    "ram_cache_gib": int,
    "idle_unload_minutes": int,
    "vision": bool,
    "fit_context": bool,
    "second_gpu": bool,
    "extra_args": str,
    "extra_env": str,
    "autostart": bool,
    "close_action": str,
    "check_updates": bool,
    "agents": list,
    "scan_dirs": list,
}

MIN_PORT = 1024
MAX_TEXT = 2000

_cache_lock = threading.Lock()
_cache: tuple[float, list[dict]] = (0.0, [])
_refreshing = False


def values(config: Config) -> dict:
    """Return all editable settings as currently active on config."""
    current = {key: getattr(config, key) for key in EDITABLE}
    current["api_host"] = config.bind_host
    current["agents"] = list(config.agents)
    current["scan_dirs"] = list(config.scan_dirs)
    return current


def primary_address() -> str:
    """Return this machine's outbound IPv4 address without sending any network packet."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
            probe.connect(("192.0.2.1", 9))
            address = probe.getsockname()[0]
    except OSError:
        return ""
    return "" if address.startswith(("127.", "0.")) else address


def _usable(address: str) -> bool:
    return not address.startswith(("127.", "169.254.", "0."))


def _windows_addresses() -> list[dict]:
    script = (
        "Get-NetIPAddress -AddressFamily IPv4 | Where-Object { $_.AddressState -eq 'Preferred' } | "
        "ForEach-Object { [pscustomobject]@{ address = $_.IPAddress; name = $_.InterfaceAlias } } | "
        "ConvertTo-Json -Compress"
    )
    result = subprocess.run(
        ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", script],
        capture_output=True, text=True, timeout=15, creationflags=NO_WINDOW,
    )
    loaded = json.loads(result.stdout) if result.stdout.strip() else []
    return loaded if isinstance(loaded, list) else [loaded]


def _linux_addresses() -> list[dict]:
    tool = shutil.which("ip")
    if not tool:
        return []
    result = subprocess.run([tool, "-4", "-o", "addr", "show"], capture_output=True, text=True, timeout=10)
    found = re.findall(r"^\d+:\s+(\S+)\s+inet\s+([\d.]+)/", result.stdout, re.M)
    return [{"address": address, "name": name} for name, address in found]


def _quick_addresses() -> list[dict]:
    try:
        found = {info[4][0] for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET)}
    except OSError:
        found = set()
    return [{"address": address, "name": ""} for address in sorted(found)]


def _ordered(found: list[dict]) -> list[dict]:
    primary = primary_address()
    rows = [
        {"address": str(row.get("address", "")), "name": str(row.get("name", ""))}
        for row in found
        if isinstance(row, dict) and _usable(str(row.get("address", "")))
    ]
    if primary and primary not in [row["address"] for row in rows]:
        rows.append({"address": primary, "name": ""})
    rows.sort(key=lambda row: row["address"] != primary)
    return rows


def refresh_addresses() -> list[dict]:
    global _cache
    try:
        found = _windows_addresses() if os.name == "nt" else _linux_addresses()
    except (OSError, subprocess.TimeoutExpired, ValueError):
        found = []
    rows = _ordered(found or _quick_addresses())
    with _cache_lock:
        _cache = (time.time(), rows)
    return list(rows)


def local_addresses(max_age: float = 30.0) -> list[dict]:
    """Return local IPv4 addresses immediately, refreshing interface names asynchronously on Windows."""
    global _refreshing
    with _cache_lock:
        age, rows = time.time() - _cache[0], list(_cache[1])
        stale = (not rows or age > max_age) and not _refreshing
        if stale and os.name == "nt":
            _refreshing = True
    if stale and os.name != "nt":
        return refresh_addresses()
    if stale:
        def work() -> None:
            global _refreshing
            try:
                refresh_addresses()
            finally:
                _refreshing = False
        threading.Thread(target=work, name="addresses", daemon=True).start()
    return rows or _ordered(_quick_addresses())


def key_hint(key: str) -> str:
    """Short masked preview of an API key."""
    return f"{key[:5]}…{key[-3:]}" if key else ""


def network_url(config: Config) -> str:
    """Address reachable from other devices, or '' when listening only on loopback."""
    if not config.shared:
        return ""
    host = primary_address() if config.bind_host == ANY_HOST else config.bind_host
    return f"http://{host}:{config.api_port}/v1" if host else ""


def validate(
    config: Config,
    current: dict,
    changes: dict,
    addresses: list[dict] | None = None,
) -> tuple[dict, str, str]:
    """Validate proposed setting changes against current values.

    Returns (merged_values, error_message, failing_field_name).
    """
    merged = dict(current)
    for key, value in changes.items():
        if key not in KINDS:
            return {}, f"Unknown setting: {key}", key
        kind = KINDS[key]
        is_float_field = isinstance(kind, tuple)
        if isinstance(value, bool) and (kind is int or is_float_field):
            return {}, "This value has the wrong type.", key
        if not isinstance(value, kind):
            return {}, "This value has the wrong type.", key
        if kind is str:
            merged[key] = value.strip()
        elif is_float_field:
            try:
                number = float(value)  # an integer beyond the float range raises OverflowError
            except (OverflowError, ValueError):
                return {}, "This number is out of range.", key
            if number != number or number in (float("inf"), float("-inf")):
                return {}, "This number is out of range.", key
            merged[key] = round(number, 4)
        else:
            merged[key] = value

    preset = merged["preset"]
    if preset not in PRESETS and not preset.startswith("local:"):
        return {}, f"Unknown model preset: {preset}", "preset"

    host = merged["api_host"]
    try:
        ipaddress.IPv4Address(host)
    except ValueError:
        return {}, "Enter an IPv4 address such as 192.168.1.20, or pick one from the list.", "api_host"
    if host.startswith("127.") and host != LOCAL_HOST:
        return {}, f"For this computer only, use {LOCAL_HOST}.", "api_host"
    if host not in (LOCAL_HOST, ANY_HOST) and host != current.get("api_host") and not config.mock:
        known = [row["address"] for row in (local_addresses() if addresses is None else addresses)]
        if host not in known and addresses is None:
            known = [row["address"] for row in refresh_addresses()]
        if host not in known:
            return {}, f"This computer has no network address {host}.", "api_host"

    if merged["api_key"] and not API_KEY_PATTERN.fullmatch(merged["api_key"]):
        return {}, "A key has 8 to 128 characters: letters, digits and . _ ~ + / = - (no spaces).", "api_key"

    for key, label in (("api_port", "The API port"), ("station_port", "The dashboard port")):
        if not MIN_PORT <= merged[key] <= 65535:
            return {}, f"{label} must be between {MIN_PORT} and 65535.", key
    if merged["api_port"] == merged["station_port"]:
        return {}, "The API and the dashboard need different ports.", "api_port"

    ctx = merged["context_size"]
    if ctx != 0 and not (MIN_FIT_CONTEXT <= ctx <= NATIVE_MAX_CONTEXT):
        return (
            {},
            f"Context size must be 0 (model default) or between {MIN_FIT_CONTEXT:,} and {NATIVE_MAX_CONTEXT:,} tokens (256K is the model maximum).",
            "context_size",
        )
    if merged["kv_cache"] not in KV_CACHE_CHOICES:
        return {}, "Choose a supported KV cache format.", "kv_cache"
    if not 1 <= merged["slots"] <= MAX_SLOTS:
        return {}, f"Between 1 and {MAX_SLOTS} requests at the same time.", "slots"

    # Gemma 4 tuning profile, reasoning, template, and samplers
    if merged["tuning_profile"] not in VALID_TUNING_PROFILES:
        return {}, "Choose a supported Gemma 4 tuning profile.", "tuning_profile"
    if merged["reasoning_mode"] not in REASONING_MODES:
        return {}, "Choose auto, on, or off for Gemma 4 thinking mode.", "reasoning_mode"
    if not -1 <= merged["reasoning_budget"] <= 131_072:
        return {}, "Reasoning budget must be -1 (unlimited), 0 (off), or up to 131,072 tokens.", "reasoning_budget"
    if merged["chat_template_mode"] not in TEMPLATE_MODES:
        return {}, "Choose embedded or canonical chat template.", "chat_template_mode"
    if not 0.0 <= merged["temp"] <= 2.5:
        return {}, "Temperature must be between 0.0 and 2.5.", "temp"
    if not 0.05 <= merged["top_p"] <= 1.0:
        return {}, "top_p must be between 0.05 and 1.0.", "top_p"
    if not 0 <= merged["top_k"] <= 500:
        return {}, "top_k must be between 0 (disabled) and 500.", "top_k"
    if not 0.0 <= merged["min_p"] <= 0.5:
        return {}, "min_p must be between 0.0 and 0.5.", "min_p"
    if not 0.8 <= merged["repeat_penalty"] <= 2.0:
        return {}, "repeat_penalty must be between 0.8 and 2.0 (1.0 = off).", "repeat_penalty"
    if not -2.0 <= merged["presence_penalty"] <= 2.0:
        return {}, "presence_penalty must be between -2.0 and 2.0 (0.0 = off).", "presence_penalty"
    if not 0.0 <= merged["dry_multiplier"] <= 3.0:
        return {}, "DRY multiplier must be between 0.0 (off) and 3.0.", "dry_multiplier"

    # Speculative decoding & drafter override
    if merged["spec_mode"] not in SPEC_MODES:
        return {}, "Choose a supported speculative decoding mode.", "spec_mode"
    if not 0 <= merged["draft_tokens"] <= MAX_DRAFT_TOKENS:
        return {}, f"Draft tokens must be 0 (preset default) or between 1 and {MAX_DRAFT_TOKENS}.", "draft_tokens"
    if merged["draft_sampling"] not in DRAFT_SAMPLING_MODES:
        return {}, "Choose probabilistic or greedy draft sampling.", "draft_sampling"
    drafter = merged["drafter_override"]
    if drafter and drafter != "none":
        if drafter in ARTIFACTS:
            if ARTIFACTS[drafter].get("role") != "drafter":
                return {}, f"{drafter} is not a speculative drafter artifact.", "drafter_override"
        elif not config.mock:
            p = Path(drafter)
            if not p.is_file():
                return {}, f"Drafter file not found: {drafter}", "drafter_override"
            meta = inspect_gguf(p)
            if not meta or meta.get("role") not in ("drafter_mtp", "drafter_dflash"):
                return {}, "Selected drafter file is not a valid Gemma 4 MTP or DFlash GGUF.", "drafter_override"

    if not 0 <= merged["ram_cache_gib"] <= MAX_RAM_CACHE_GIB:
        return {}, f"Between 0 (off) and {MAX_RAM_CACHE_GIB} GiB.", "ram_cache_gib"
    if not 0 <= merged["idle_unload_minutes"] <= MAX_IDLE_UNLOAD_MINUTES:
        return {}, f"Between 0 (never) and {MAX_IDLE_UNLOAD_MINUTES} minutes.", "idle_unload_minutes"
    if merged["close_action"] not in ("stop", "keep"):
        return {}, "Choose what happens when the window closes.", "close_action"

    agents = merged["agents"]
    if any(agent not in AGENT_IDS for agent in agents) or len(set(agents)) != len(agents):
        return {}, "Choose agents from the list.", "agents"
    merged["agents"] = [agent for agent in AGENT_IDS if agent in agents]

    raw_dirs = merged["scan_dirs"]
    clean_dirs: list[str] = []
    seen_dirs: set[str] = set()
    for item in raw_dirs:
        if not isinstance(item, str):
            return {}, "Scan folders must be text paths.", "scan_dirs"
        s = item.strip()
        if not s:
            continue
        if len(s) > MAX_TEXT or "\n" in s or "\r" in s:
            return {}, "Invalid scan folder path.", "scan_dirs"
        low = s.lower()
        if low not in seen_dirs:
            seen_dirs.add(low)
            clean_dirs.append(s)
    merged["scan_dirs"] = clean_dirs

    for key in ("extra_args", "extra_env"):
        if len(merged[key]) > MAX_TEXT or "\n" in merged[key] or "\r" in merged[key]:
            return {}, f"One line, at most {MAX_TEXT} characters.", key
    for pair in merged["extra_env"].split():
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*=.*", pair):
            return {}, f'Write the environment as KEY=VALUE pairs separated by spaces; "{pair}" is not one.', "extra_env"

    try:
        dataclasses.replace(config, **merged).validate()
    except ValueError as exc:
        return {}, str(exc), ""
    return merged, "", ""
