"""Start, supervise and stop the llama-server process for Gemma 4 (CUDA, Vulkan or ROCm).

Handles:
- Single-GPU pinning on multi-GPU hosts (for example two NVIDIA cards) via CUDA_DEVICE_ORDER=PCI_BUS_ID,
  CUDA_VISIBLE_DEVICES and --split-mode none --main-gpu 0
- Curated presets and any local Gemma 4 GGUF (`local:*`)
- Gemma 4 tuning profiles, the optional 2026-07-09 tool-calling template override,
  --reasoning on/off + --reasoning-budget (Gemma 4 has no --reasoning-effort), and GPU
  --backend-sampling when no CPU-only samplers are active
- Speculative decoding with an MTP drafter, DFlash, or ngram-mod (no VRAM)
"""

from __future__ import annotations

import os
import re
import shlex
import socket
import subprocess
import sys
import threading
import time
import traceback
import urllib.error
import urllib.request
from collections import deque
from pathlib import Path

from . import clients, gpu, provision
from .config import (
    ARTIFACTS,
    LLAMA_CPP_TAG,
    LOCAL_HOST,
    MIN_FIT_CONTEXT,
    MIN_SECOND_GPU_FREE_MIB,
    MODEL_ID,
    PRESETS,
    SUBAGENT_MODEL_ID,
    Config,
    canonical_template_path,
    compute_subagent_context,
    drafter_tradeoff,
    default_batch_sizes,
    effective_batch_sizes,
    fit_context,
    fixed_vram_gib,
    breaks_mtp_drafter,
    has_fp4,
    is_blackwell,
    kv_steps,
    resolve_backend,
    second_gpu_reason,
    SPLIT_FIT_TARGET_MIB,
)

NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
_ANSI = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")
_POLL_NOISE = re.compile(r'"GET /(?:metrics|health|slots) HTTP')

PHASES = (
    ("prepare", "Check requirements and VRAM", None, 2),
    ("weights", "Load Gemma 4 weights into VRAM", re.compile(r"llama_model_load_from_file|load_tensors"), 14),
    ("drafter", "Load MTP / DFlash drafter", re.compile(r"draft|speculative|gemma4-assistant|dflash", re.I), 3),
    ("kv", "Allocate KV cache", re.compile(r"llama_kv_cache|kv_self|context_size|n_ctx"), 3),
    ("api", "Start OpenAI-compatible API", re.compile(r"server is listening on|HTTP server listening|all slots are idle"), 2),
)

_READY_RE = re.compile(r"server is listening on|HTTP server listening|all slots are idle", re.I)
_FACT_CTX = re.compile(r"\bn_ctx\s*=\s*(\d+)")
_SLOT_LAUNCH_RE = re.compile(r"slot\s+launch_slot_:.*?\btask\s+(\d+)")
_SLOT_PREFILL_RE = re.compile(
    r"slot\s+print_timing:.*?prompt processing,\s*n_tokens\s*=\s*(\d+),\s*progress\s*=\s*([0-9.]+),\s*t\s*=\s*[0-9.]+\s*s\s*/\s*([0-9.]+)\s*tokens per second"
)
_SLOT_DECODE_RE = re.compile(
    r"slot\s+print_timing:.*?n_gen\s*=\s*(\d+),\s*tg\s*=\s*([0-9.]+)\s*t/s,\s*tg_3s\s*=\s*([0-9.]+)\s*t/s"
)
_SLOT_RELEASE_RE = re.compile(r"slot\s+release:.*?stop processing:\s*n_tokens\s*=\s*(\d+)")
_OFFLOAD_RE = re.compile(r"offloaded (\d+)/(\d+) layers to GPU")
_SLEEP_ENTER_RE = re.compile(r"server is entering sleeping state")
_SLEEP_EXIT_RE = re.compile(r"server is exiting sleeping state")

OOM_HINT = (
    "Not enough free VRAM. Close other GPU apps, lower the context size, switch the KV cache to nvfp4 or q4_0, "
    "or pick a smaller quant."
)
# On two cards llama.cpp first tries to run them in parallel, which needs a second compute buffer. When that
# does not fit it logs an out-of-memory error, goes on without it and loads normally.
_OOM_RECOVERED_RE = re.compile(r"retrying without pipeline parallelism", re.I)

LIBRARY_HINT = "llama-server could not load a library it needs."

_HINTS = (
    (re.compile(r"Gemma 4 assistant requires embedding_length_out|mismatch.*embedding_length", re.I),
     "The drafter does not match the model size. Pick the MTP drafter for your model, for example the 31B drafter for 31B/37B or the 26B drafter for 26B-A4B."),
    (re.compile(r"reasoning_effort.*not supported", re.I),
     "Gemma 4 thinking is on or off (--reasoning on/off) and has no reasoning_effort. Remove any custom --reasoning-effort flag."),
    (re.compile(r"out of memory|failed to allocate|VK_ERROR_OUT_OF_DEVICE_MEMORY|hipErrorOutOfMemory|CUDA error: out of memory", re.I),
     OOM_HINT),
    (re.compile(r"CUDA driver version is insufficient|cublas.*not found|cudart.*not found", re.I),
     "The NVIDIA driver is too old for CUDA 13.5. Update the driver or switch to --backend vulkan."),
    (re.compile(r"createDevice:\s*ErrorInitializationFailed", re.I),
     "The GPU driver refused to create a device (ErrorInitializationFailed). Close unused GPU apps, press Win+Ctrl+Shift+B to reset the driver, or reboot."),
    (re.compile(r"DeviceLostError|VK_ERROR_DEVICE_LOST", re.I),
     "The Vulkan driver timed out (TDR). Update your GPU driver or lower --ubatch-size."),
    (re.compile(r"address already in use|bind.*failed", re.I),
     "The API port is already in use."),
    (re.compile(r"error while loading shared libraries", re.I), LIBRARY_HINT),
)


def engine_recovery(config: Config, backend: str, server_bin: Path) -> str:
    """What to do about a llama-server that cannot load its libraries. It depends on whose engine it is."""
    own = provision.backend_bin_dir(config, backend)
    # What happens without this llama-server: the lookup of provision.find_llama_server, then the setup.
    search = "Gemma Station then looks for an engine in its own folder, in Inkling Station's folder and on PATH"
    search += (
        ". It does not download ROCm builds." if backend == "rocm"
        else " and, when it finds none, offers to download one in the setup plan."
    )
    if config.llama_server_bin:
        return (
            f"This is the llama-server you set ({server_bin}). Repair that llama.cpp build, or remove the "
            f"llama-server path (--llama-bin, llama_server_bin). {search}"
        )
    if own in server_bin.parents and backend == "rocm":
        return (
            f"This is the ROCm build in {own}, which Gemma Station does not download. Repair that build or put "
            "a working one in its place."
        )
    if own in server_bin.parents:
        # Rename, not delete: the folder may hold a build the user placed there, and a rename can be undone.
        return f"Its folder may be incomplete. Rename {own} and restart Gemma Station. {search}"
    return (
        f"This llama-server ({server_bin}) was not installed by Gemma Station, so Gemma Station cannot repair "
        "it. Repair that llama.cpp build."
    )


def describe_exit_code(code: int, backend: str, output_lines: int = 0, recovery: str = "") -> str:
    """Translate Windows NTSTATUS crash codes into messages the user can act on."""
    u32 = code & 0xFFFFFFFF
    if u32 == 0xC0000005:
        if backend == "cuda" and output_lines == 0:
            return (
                "llama-server crashed before producing output (0xC0000005 Access Violation in nvcuda64.dll during CUDA init). "
                "This happens when too many GPU apps use up the NVIDIA driver contexts or the display driver hangs. "
                "Close unused GPU apps, press Win+Ctrl+Shift+B to reset the driver, or reboot Windows."
            )
        return f"llama-server crashed with a memory access violation (0xC0000005, code {code})."
    if u32 == 0xC0000135:
        return " ".join(part for part in (
            f"llama-server could not start because a required DLL was not found (0xC0000135, code {code}).",
            recovery,
            "If the engine itself is complete, install the Visual C++ Redistributable.",
        ) if part)
    if u32 == 0xC000001D:
        return f"llama-server crashed with an unsupported CPU instruction (0xC000001D, code {code})."
    if u32 == 0xC0000409:
        return f"llama-server aborted abnormally (0xC0000409, code {code})."
    return f"llama-server exited with code {code}."


def http_get(url: str, timeout: float = 2.0, api_key: str = "") -> tuple[int, bytes]:
    headers = {"Accept": "*/*"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    request = urllib.request.Request(url, headers=headers)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(request, timeout=timeout) as response:
            return response.status, response.read()
    except urllib.error.HTTPError as exc:
        try:
            return exc.code, exc.read()
        finally:
            exc.close()


def _port_open(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.4)
        return sock.connect_ex(("127.0.0.1", port)) == 0


class LogBuffer:
    def __init__(self, size: int = 3000) -> None:
        self._lines: deque[dict] = deque(maxlen=size)
        self._seq = 0
        self._lock = threading.Lock()

    @property
    def seq(self) -> int:
        return self._seq

    def add(self, text: str, level: str | None = None, progress: bool = False) -> None:
        text = _ANSI.sub("", text).rstrip()
        if not text:
            return
        if level is None:
            if re.search(r"\bERROR\b|Traceback|Error:|Exception|GGML_ABORT|failed to allocate", text, re.I):
                level = "error"
            elif re.search(r"\bWARN(?:ING)?\b", text, re.I):
                level = "warn"
            elif text.startswith(("===", "---")):
                level = "step"
            else:
                level = "info"
        with self._lock:
            if progress and self._lines and self._lines[-1].get("progress"):
                self._lines.pop()
            self._seq += 1
            self._lines.append({
                "seq": self._seq,
                "t": round(time.time(), 3),
                "text": text[:2000],
                "level": level,
                "progress": progress,
            })

    def since(self, seq: int, limit: int = 400) -> list[dict]:
        with self._lock:
            lines = [line for line in self._lines if line["seq"] > seq]
        return lines[-limit:]

    def errors(self, count: int = 6) -> list[str]:
        with self._lock:
            return [line["text"] for line in self._lines if line["level"] == "error"][-count:]


_DEVICE_LINE = re.compile(r"^\s*([A-Za-z0-9_.-]+):\s*(.+?)\s*(?:\([^)]*\))?\s*$")


def parse_ggml_devices(output: str) -> list[tuple[str, str]]:
    """Parse `llama-server --list-devices` output into [(device_id, description), ...]."""
    devices: list[tuple[str, str]] = []
    for raw in output.splitlines():
        line = _ANSI.sub("", raw).strip()
        if not line or line.lower().startswith("available devices"):
            continue
        match = _DEVICE_LINE.match(line)
        if not match:
            continue
        dev_id, desc = match.group(1), match.group(2).strip()
        if any(dev_id.lower().startswith(p) for p in ("vulkan", "cuda", "rocm", "hip", "sycl", "metal")):
            devices.append((dev_id, desc))
    return devices


def match_ggml_device(devices: list[tuple[str, str]], card_name: str, backend: str) -> str | None:
    if not devices or not card_name:
        return None
    prefixes = {
        "vulkan": ("vulkan",),
        "rocm": ("rocm", "hip"),
        "cuda": ("cuda",),
    }.get(backend, ())
    pool = [(d, desc) for d, desc in devices if not prefixes or d.lower().startswith(prefixes)]
    if not pool:
        return None
    target = card_name.lower()
    for dev_id, desc in pool:
        if target in desc.lower() or desc.lower() in target:
            return dev_id
    tokens = [tok for tok in re.findall(r"[a-z0-9]+", target) if len(tok) >= 2 and tok not in ("nvidia", "geforce", "amd", "radeon", "graphics")]
    if tokens:
        scored = sorted(
            ((sum(1 for tok in tokens if tok in desc.lower()), dev_id) for dev_id, desc in pool),
            key=lambda item: -item[0],
        )
        if scored and scored[0][0] > 0:
            return scored[0][1]
    return None


def resolve_ggml_device(server_bin: Path, card: dict | None, backend: str) -> str | None:
    if backend not in ("vulkan", "rocm") or not card or not card.get("name") or not server_bin.is_file():
        return None
    env = dict(os.environ)
    if backend == "rocm" and sys.platform != "win32":
        env.setdefault("HSA_OVERRIDE_GFX_VERSION", "10.3.0")
    elif backend == "vulkan" and sys.platform == "win32":
        env.setdefault("VK_LOADER_LAYERS_DISABLE", "~implicit~")
    try:
        result = subprocess.run(
            [str(server_bin), "--list-devices"],
            capture_output=True, text=True, timeout=8, creationflags=NO_WINDOW, env=env,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    devices = parse_ggml_devices((result.stdout or "") + "\n" + (result.stderr or ""))
    return match_ggml_device(devices, card["name"], backend)


_KV_SUPPORT_CACHE: dict[tuple[str, float, str], bool] = {}


def server_supports_kv_type(server_bin: Path, kv_type: str, backend: str = "cuda") -> bool:
    """Check whether `llama-server --help` advertises `kv_type` (e.g. 'nvfp4') for --cache-type-k."""
    if kv_type in ("f16", "f32", "bf16", "q8_0", "q4_0", "q4_1", "q5_0", "q5_1", "iq4_nl"):
        return True
    if not server_bin.is_file():
        return False
    try:
        mtime = server_bin.stat().st_mtime
    except OSError:
        mtime = 0.0
    cache_key = (str(server_bin), mtime, kv_type)
    cached = _KV_SUPPORT_CACHE.get(cache_key)
    if cached is not None:
        return cached
    env = dict(os.environ)
    if backend == "cuda" and sys.platform != "win32":
        lib_dir = str(server_bin.parent)
        env["LD_LIBRARY_PATH"] = f"{lib_dir}:{env['LD_LIBRARY_PATH']}" if env.get("LD_LIBRARY_PATH") else lib_dir
    elif backend == "vulkan" and sys.platform == "win32":
        env.setdefault("VK_LOADER_LAYERS_DISABLE", "~implicit~")
    try:
        res = subprocess.run(
            [str(server_bin), "--help"],
            capture_output=True, text=True, timeout=8, creationflags=NO_WINDOW, env=env,
        )
        text = (res.stdout or "") + "\n" + (res.stderr or "")
    except (OSError, subprocess.TimeoutExpired):
        return False
    m = re.search(r"--cache-type-k\b[^\n]*\n(?:[ \t]+[^\n]*\n){0,4}", text)
    block = m.group(0) if m else text
    supported = re.search(rf"\b{re.escape(kv_type)}\b", block) is not None
    _KV_SUPPORT_CACHE[cache_key] = supported
    return supported


def build_command(
    config: Config,
    server_bin: Path,
    preset_name: str,
    context: int,
    kv_k: str,
    kv_v: str,
    backend: str | None = None,
    gpu_index: int | None = None,
    device_id: str | None = None,
    resolved: dict | None = None,
    free_mib: float | None = None,
    second_gpu_index: int | None = None,
) -> tuple[list[str], dict[str, str]]:
    """Build the llama.cpp b12910 llama-server command line and environment for a Gemma 4 model.

    With `second_gpu_index` the model is spread over both cards: llama.cpp places the layers itself
    (`--fit on`) and keeps `SPLIT_FIT_TARGET_MIB` free on each.
    """
    split = second_gpu_index is not None and gpu_index is not None
    resolved_backend = backend or ("vulkan" if config.backend == "auto" else config.backend)
    info = resolved if resolved is not None else provision.resolve_model_paths(config, preset_name)
    geom = info["geometry"]
    preset = PRESETS.get(preset_name)
    models_dir = config.resolved_models_dir()

    target_path = info["target_path"]
    if target_path is None and preset is not None:
        target_path = models_dir / ARTIFACTS[preset["target"]]["local"]
    if target_path is None:
        raise FileNotFoundError(f"Could not resolve GGUF file for model '{preset_name}'")

    weight_bytes = (
        int(info["target_meta"]["bytes"])
        if info.get("target_meta")
        else (ARTIFACTS[preset["target"]]["bytes"] if preset else 20_000_000_000)
    )
    preset_b, preset_ub = default_batch_sizes(preset, geom)
    batch_size, ubatch_size = effective_batch_sizes(
        weight_bytes, geom, free_mib=free_mib, preset_b=preset_b, preset_ub=preset_ub
    )

    host = config.bind_host
    slots = max(1, int(config.slots))
    aliases = f"{MODEL_ID},{SUBAGENT_MODEL_ID}" if (config.main_first and slots > 1) else MODEL_ID

    cmd: list[str] = [
        str(server_bin),
        "--model", str(target_path),
        "--alias", aliases,
        "--host", host,
        "--port", str(config.api_port),
        "--ctx-size", str(context),
        "--parallel", str(slots),
    ]
    if split:
        cmd += ["--split-mode", "layer", "--main-gpu", "0", "--fit", "on", "--fit-target", str(SPLIT_FIT_TARGET_MIB)]
    else:
        cmd += ["--n-gpu-layers", "99", "--split-mode", "none", "--main-gpu", "0"]
    if slots > 1:
        cmd += ["--kv-unified"]
    if config.api_key:
        cmd += ["--api-key-file", str(config.key_file_path)]
    if device_id and not split:
        cmd += ["--device", device_id]

    tuning = config.resolve_tuning(preset_name, local_meta=info.get("target_meta"))
    temp = float(tuning["temp"])
    top_p = float(tuning["top_p"])
    top_k = int(tuning["top_k"])
    min_p = float(tuning["min_p"])
    repeat_penalty = float(tuning["repeat_penalty"])
    presence_penalty = float(tuning["presence_penalty"])
    dry_multiplier = float(tuning["dry_multiplier"])
    reasoning_flag = "off" if tuning["reasoning"] == "off" else "on"
    reasoning_budget = int(tuning["reasoning_budget"])

    cmd += [
        "--flash-attn", "on",
        "--cache-type-k", kv_k,
        "--cache-type-v", kv_v,
        "--batch-size", str(batch_size),
        "--ubatch-size", str(ubatch_size),
        "--cache-ram", str(config.effective_cache_ram_mib),
        "--ctx-checkpoints", str(config.ctx_checkpoints),
        "--checkpoint-min-step", str(config.checkpoint_min_step),
        "--jinja",
    ]
    # Idle unload: llama-server frees model and KV after N idle seconds and reloads on the next request.
    if config.idle_unload_minutes > 0:
        cmd += ["--sleep-idle-seconds", str(int(config.idle_unload_minutes) * 60)]

    # Optional Google 2026-07-09 chat template (fixes tool-calling loops and the thinking turn order)
    if tuning.get("chat_template_mode") == "canonical":
        tmpl = canonical_template_path()
        if tmpl.is_file():
            cmd += ["--chat-template-file", str(tmpl)]

    # Gemma 4 thinking is on/off (--reasoning) with an optional --reasoning-budget; it has no --reasoning-effort.
    cmd += ["--reasoning", reasoning_flag]
    if reasoning_flag != "off" and reasoning_budget >= 0:
        cmd += ["--reasoning-budget", str(reasoning_budget)]

    # Sampler chain: GPU --backend-sampling when no CPU penalty/DRY samplers are active
    has_penalties = abs(repeat_penalty - 1.0) > 1e-4 or abs(presence_penalty) > 1e-4
    has_dry = dry_multiplier > 1e-4
    chain: list[str] = []
    if has_penalties:
        chain.append("penalties")
    if has_dry:
        chain.append("dry")
    chain.extend(["top_k", "top_p"])
    if min_p > 1e-5:
        chain.append("min_p")
    chain.append("temperature")

    if not has_penalties and not has_dry:
        cmd += ["--backend-sampling"]
    cmd += [
        "--samplers", ";".join(chain),
        "--temp", f"{temp:g}",
        "--top-p", f"{top_p:g}",
        "--top-k", str(top_k),
        "--min-p", f"{min_p:g}",
        "--repeat-penalty", f"{repeat_penalty:g}",
    ]
    if abs(presence_penalty) > 1e-4:
        cmd += ["--presence-penalty", f"{presence_penalty:g}"]
    if has_dry:
        cmd += ["--dry-multiplier", f"{dry_multiplier:g}"]
    cmd += ["--metrics"]

    # Vision (the mmproj file that belongs to this model)
    if config.vision:
        mm_path = info["mmproj_path"]
        if mm_path is None and info.get("mmproj_key") in ARTIFACTS:
            mm_path = models_dir / ARTIFACTS[info["mmproj_key"]]["local"]
        if mm_path is not None:
            cmd += ["--mmproj", str(mm_path)]

    # Speculative decoding (MTP drafter, DFlash with f16 draft KV, or ngram-mod without VRAM)
    spec_type = info.get("spec_type") or "none"
    if config.spec_enabled and spec_type != "none":
        draft_max = config.effective_draft_tokens(preset_name, spec_type, profile=tuning["profile"])
        cmd += ["--spec-type", spec_type]
        drafter_path = info["drafter_path"]
        if drafter_path is None and info.get("drafter_key") in ARTIFACTS:
            drafter_path = models_dir / ARTIFACTS[info["drafter_key"]]["local"]
        if drafter_path is not None and "draft-" in spec_type:
            cmd += [
                "--spec-draft-model", str(drafter_path),
                "--n-gpu-layers-draft", "99",
            ]
            if "dflash" in spec_type:
                cmd += ["--spec-draft-type-k", "f16", "--spec-draft-type-v", "f16"]
            cmd += [
                "--spec-draft-n-max", str(draft_max),
                "--spec-draft-n-min", "0",
                "--spec-draft-sampling", config.draft_sampling,
            ]
        elif draft_max:
            cmd += ["--spec-draft-n-max", str(draft_max)]

    if config.extra_args.strip():
        cmd += shlex.split(config.extra_args.strip())

    env = dict(os.environ)
    if resolved_backend == "cuda":
        env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        if gpu_index is not None:
            env["CUDA_VISIBLE_DEVICES"] = f"{gpu_index},{second_gpu_index}" if split else str(gpu_index)
        env.setdefault("GGML_CUDA_PDL", "1")
        env.setdefault("GGML_CUDA_GRAPH_OPT", "1")
        env.setdefault("GGML_CUDA_GRAPH_CHUNK_SIZE", "4096")
        if sys.platform != "win32":
            lib_dir = str(server_bin.parent)
            env["LD_LIBRARY_PATH"] = f"{lib_dir}:{env['LD_LIBRARY_PATH']}" if env.get("LD_LIBRARY_PATH") else lib_dir
    elif resolved_backend == "vulkan" and sys.platform == "win32":
        env.setdefault("VK_LOADER_LAYERS_DISABLE", "~implicit~")
    elif resolved_backend == "rocm" and sys.platform != "win32":
        env.setdefault("HSA_OVERRIDE_GFX_VERSION", "10.3.0")
    if config.extra_env.strip():
        for pair in config.extra_env.strip().split():
            if "=" in pair:
                k, v = pair.split("=", 1)
                if k:
                    env[k] = v
    return cmd, env


SPLIT_NOTE = "Reading the prompt is about 30 % slower than on one card."
NO_DRAFTER_NOTE = "Decoding is slower without the drafter; a smaller context or quantization brings it back."


# KV formats a llama-server can lack, and the format it gets instead. NVFP4 and Q4_0 take the same memory;
# Q8_0 takes a little more than FP8, so the swap happens before the fit.
STOCK_KV = {"nvfp4": "q4_0", "f8_e4m3": "q8_0"}
_ENGINE_CACHE: dict[tuple[str, str, str], tuple[float, Path]] = {}


def installed_server(config: Config, backend: str) -> Path | None:
    """The llama-server a start would use, None while none is installed.

    Looking it up walks the engine folders, and the settings window asks often, so a server that was found is
    remembered for 30 s (and only while its file is still there). "Not installed" is never remembered: the
    setup can finish at any moment, and the engine it installs can differ from the one that was expected.
    """
    if config.mock:
        return None
    key = (backend, str(config.llama_server_bin), str(config.resolved_bin_dir()))
    cached = _ENGINE_CACHE.get(key)
    now = time.monotonic()
    if cached and now - cached[0] < 30.0 and cached[1].is_file():
        return cached[1]
    server = provision.find_llama_server(config, backend=backend)
    if server is None:
        _ENGINE_CACHE.pop(key, None)
        return None
    _ENGINE_CACHE[key] = (now, Path(server))
    return Path(server)


def engine_has_kv(config: Config, backend: str, kv_type: str = "nvfp4", server_bin: Path | None = None) -> bool:
    """Whether the llama-server a start would use stores this KV format.

    NVFP4 exists only in the Windows CUDA 13.5 build that Gemma Station installs; the stock builds (Linux,
    Vulkan, the Windows fallback) lack it. FP8 is in every b12910 build, but a llama-server set by hand can
    lack it. With `server_bin` that binary answers (a start passes the one it is about to run). Without it
    the installed engine answers, and before one is installed the answer is what the setup will install.
    """
    if kv_type not in STOCK_KV:
        return True
    server = Path(server_bin) if server_bin else installed_server(config, backend)
    if server is None:
        return kv_type != "nvfp4" or (backend == "cuda" and os.name == "nt")
    return server_supports_kv_type(server, kv_type, backend=backend)


def kv_card(config: Config, card: dict | None, backend: str, server_bin: Path | None = None) -> dict | None:
    """The card as the KV choice sees it: marked without NVFP4 when the engine cannot store it."""
    if not card or not is_blackwell(card) or "nvfp4" in card:
        return card
    return dict(card, nvfp4=engine_has_kv(config, backend, "nvfp4", server_bin))


def planned_drafter_meta(resolved: dict) -> dict | None:
    """Size and kind of the drafter a start loads. A catalog head that is not downloaded yet counts with its
    catalog size, so the plan before the download matches the start after it."""
    meta = resolved.get("drafter_meta")
    key = resolved.get("drafter_key")
    if meta is None and key in ARTIFACTS:
        art = ARTIFACTS[key]
        return {"bytes": art["bytes"], "spec_type": art.get("spec_type", "draft-mtp")}
    return meta


def plan_fit(
    config: Config, preset_name: str, resolved: dict, card: dict | None, rows: list[dict], backend: str,
    preview: bool = False, server_bin: Path | None = None,
) -> dict:
    """What a start does with these settings on this card: context, KV pair, second card, drafter. Loads nothing.

    The start acts on this plan and the settings window shows it, so both always agree.
    `fitted` is False when the context is not fitted (no card known, or fitting switched off).
    With `preview` the files of a catalog model count as present, so a model can be planned before its download.
    A start passes the llama-server it is about to run as `server_bin`, so the KV formats in the plan are the
    ones that binary stores.
    """
    card = kv_card(config, card, backend, server_bin)
    target_ctx = config.effective_target_context(preset_name, local_meta=resolved.get("target_meta"))
    kv_explicit = config.kv_cache != "auto"

    def stored(pair: tuple[str, str]) -> tuple[str, str]:
        """The pair as this engine stores it: a format it lacks becomes the closest stock one."""
        k, v = (
            STOCK_KV[t] if (t in STOCK_KV and not engine_has_kv(config, backend, t, server_bin)) else t for t in pair
        )
        return k, v

    asked = config.effective_kv(preset_name, local_meta=resolved.get("target_meta"), card=card)
    kv_k, kv_v = stored(asked)
    kv_note = ""
    if kv_explicit and (kv_k, kv_v) != tuple(asked):
        lacking = [t for t in dict.fromkeys(asked) if t not in (kv_k, kv_v)]
        kv_note = (
            f"This llama-server ({backend}) has no {' / '.join(lacking)} KV cache ({asked[0]}/{asked[1]}); "
            f"using {kv_k}/{kv_v}."
        )
    has_drafter = bool(config.spec_enabled and "draft-" in (resolved.get("spec_type") or ""))
    drafter_meta = planned_drafter_meta(resolved) if has_drafter else None
    context_explicit = config.context_size >= MIN_FIT_CONTEXT
    plan = {
        "target_ctx": target_ctx, "context_explicit": context_explicit,
        "kv_k": kv_k, "kv_v": kv_v, "kv_explicit": kv_explicit, "kv_note": kv_note,
        "has_drafter": has_drafter, "drafter_meta": drafter_meta, "fitted": False, "fit": None, "free_mib": None,
        "second": None, "use_second": False, "split_reason": "", "drafter_reason": "",
    }
    has_mmproj = resolved.get("mmproj_path") is not None or bool(preview and PRESETS.get(preset_name, {}).get("mmproj"))
    vision_on = plan["vision"] = bool(config.vision and has_mmproj)  # what a start loads, fitted or not
    if not (config.fit_context and card and card.get("mem_free") is not None):
        if not kv_explicit:
            # Nothing is fitted, so Auto takes the format that needs the least VRAM.
            smaller = kv_steps(kv_k, kv_v, has_fp4(card) if card else None)
            if smaller:
                plan["kv_k"], plan["kv_v"] = stored(smaller[-1])
        return plan
    free_mib = float(card["mem_free"])
    second = None
    if config.second_gpu and backend == "cuda" and card.get("vendor") == "nvidia":
        second = gpu.second_card(rows, card, MIN_SECOND_GPU_FREE_MIB)
    both_free_mib = free_mib + float(second["mem_free"]) if second else free_mib

    def fit(with_drafter: bool, both: bool = False) -> dict | None:
        return fit_context(
            both_free_mib if both else free_mib,
            preset_name,
            max_context=target_ctx,
            vision=vision_on,
            kv_override=(kv_k, kv_v),
            kv_explicit=kv_explicit,
            slots=max(1, int(config.slots)),
            spec_enabled=with_drafter,
            local_meta=resolved.get("target_meta"),
            drafter_meta=drafter_meta if with_drafter else None,
            mmproj_meta=resolved.get("mmproj_meta"),
            card=card,
            second_card=second if both else None,
        )

    result = fit(has_drafter)
    use_second = False
    if second is not None:
        # Two cards hold a larger model or context; one card reads the prompt faster.
        fit_both = fit(has_drafter, both=True)
        plan["split_reason"] = second_gpu_reason(result, fit_both, target_ctx, context_explicit)
        if plan["split_reason"]:
            result, use_second = fit_both, True
    if has_drafter:
        # A drafter roughly doubles decode speed and costs VRAM that could hold context instead.
        without = fit(False, both=use_second)
        plan["drafter_reason"] = drafter_tradeoff(result, without, target_ctx, context_explicit)
        if plan["drafter_reason"]:
            result = without
    plan.update(
        fitted=True, fit=result, second=second if use_second else None, use_second=use_second,
        free_mib=both_free_mib if use_second else free_mib,
    )
    return plan


class Supervisor:
    """Manage the lifecycle of the llama-server process for Gemma 4."""

    def __init__(self, config: Config, library_provider=None) -> None:
        self.config = config
        self._library_provider = library_provider
        self.log = LogBuffer()
        self.state = "idle"  # idle | stopped | preflight | starting | ready | stopping | blocked | failed
        self.preset = config.preset
        self.backend = "vulkan" if config.backend == "auto" else config.backend
        self.gpu_label = ""
        self.context = config.effective_target_context(config.preset)
        self.kv_k, self.kv_v = config.effective_kv(config.preset)
        self.slots = config.slots
        self.subagent_context = 0
        self.subagent_fits = False
        self.active_title = PRESETS[config.preset]["title"] if config.preset in PRESETS else config.preset
        self.active_short = PRESETS[config.preset]["short"] if config.preset in PRESETS else config.preset
        self.active_variant = PRESETS[config.preset]["variant"] if config.preset in PRESETS else config.preset
        self.active_family = "31B Dense"
        self.active_spec_type = "none"
        self.active_drafter = ""
        self.active_tuning: dict = config.resolve_tuning(config.preset)
        self.before_start = None
        self.free_at_start: dict[str, float] = {}   # free VRAM per card just before the model was loaded
        self.fit_info: dict | None = None
        self.last_command: list[str] = []
        self.message = ""
        self.error: dict | None = None
        self.warnings: list[str] = []
        self.preflight: list[dict] = []
        self.gpu_processes: list[dict] = []
        self.facts: dict = {"llama_build": LLAMA_CPP_TAG, "kv_tokens": None, "backend": self.backend}
        self.clients: dict = {}
        self.generation = 0
        self.started_at = 0.0
        self.ready_at = 0.0
        self.external = False
        self.sleeping = False
        self.sleep_since = 0.0
        self._phase_index = 0
        self._phase_start: dict[int, float] = {}
        self._phase_done: dict[int, float] = {}
        self._has_drafter = False
        self._slot: dict = {
            "active": False,
            "phase": "idle",
            "task_id": None,
            "n_gen": None,
            "tg_avg": None,
            "tg_3s": None,
            "prefill_tps": None,
            "prefill_tokens": None,
            "prefill_progress": None,
            "updated_at": 0.0,
        }
        self._process: subprocess.Popen | None = None
        self._lock = threading.Lock()
        self._start_cancel = threading.Event()   # set by stop(): the start that holds it gives up
        self._worker = threading.local()         # .cancel: the event of the start running in this thread

    def _lib(self):
        return self._library_provider() if self._library_provider else self.config.scan_library()

    def live_slot(self) -> dict:
        with self._lock:
            return dict(self._slot)

    @staticmethod
    def _idle_slot() -> dict:
        return {
            "active": False,
            "phase": "idle",
            "task_id": None,
            "n_gen": None,
            "tg_avg": None,
            "tg_3s": None,
            "prefill_tps": None,
            "prefill_tokens": None,
            "prefill_progress": None,
            "updated_at": 0.0,
        }

    def _reset_slot(self) -> None:
        with self._lock:
            self._slot = self._idle_slot()

    def _parse_slot_line(self, line: str) -> None:
        now = time.time()
        m_dec = _SLOT_DECODE_RE.search(line)
        if m_dec:
            with self._lock:
                self._slot.update({
                    "active": True,
                    "phase": "decode",
                    "n_gen": int(m_dec.group(1)),
                    "tg_avg": float(m_dec.group(2)),
                    "tg_3s": float(m_dec.group(3)),
                    "updated_at": now,
                })
            return
        m_pf = _SLOT_PREFILL_RE.search(line)
        if m_pf:
            with self._lock:
                self._slot.update({
                    "active": True,
                    "phase": "prefill",
                    "prefill_tokens": int(m_pf.group(1)),
                    "prefill_progress": float(m_pf.group(2)),
                    "prefill_tps": float(m_pf.group(3)),
                    "updated_at": now,
                })
            return
        m_launch = _SLOT_LAUNCH_RE.search(line)
        if m_launch:
            with self._lock:
                self._slot.update({
                    "active": True,
                    "phase": "prefill",
                    "task_id": int(m_launch.group(1)),
                    "n_gen": 0,
                    "tg_avg": None,
                    "tg_3s": None,
                    "prefill_tps": None,
                    "prefill_tokens": 0,
                    "prefill_progress": 0.0,
                    "updated_at": now,
                })
            return
        if _SLOT_RELEASE_RE.search(line):
            with self._lock:
                self._slot["active"] = False
                self._slot["phase"] = "idle"
                self._slot["updated_at"] = now

    def _note_hints(self, line: str) -> None:
        """Turn a known llama-server error line into a warning the dashboard shows."""
        for hint_re, hint_text in _HINTS:
            if hint_re.search(line):
                self._warn(hint_text)
                self._worker.hint = hint_text  # what llama-server itself said went wrong
        if _OOM_RECOVERED_RE.search(line):
            with self._lock:
                if OOM_HINT in self.warnings and not self._stale():
                    self.warnings.remove(OOM_HINT)
            if getattr(self._worker, "hint", None) == OOM_HINT:
                self._worker.hint = None

    def _parse_sleep_line(self, line: str) -> None:
        if _SLEEP_ENTER_RE.search(line):
            with self._lock:
                self.sleeping = True
                self.sleep_since = time.time()
            self.log.add(
                f"--- Idle for {self.config.idle_unload_minutes} min: model unloaded, VRAM is free. "
                "The next request loads it again.",
                "step",
            )
        elif _SLEEP_EXIT_RE.search(line):
            with self._lock:
                self.sleeping = False
                self.sleep_since = 0.0
            self.log.add("--- Request received: loading the model again.", "step")

    def snapshot(self) -> dict:
        with self._lock:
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
                "fit": self.fit_info,
                "message": self.message,
                "error": self.error,
                "warning": " · ".join(self.warnings) if self.warnings else None,
                "warnings": list(self.warnings),
                "preflight": list(self.preflight),
                "gpu_processes": list(self.gpu_processes),
                "facts": dict(self.facts),
                "clients": dict(self.clients),
                "external": self.external,
                "sleeping": self.sleeping,
                "sleep_since": self.sleep_since,
                "generation": self.generation,
                "started_at": self.started_at,
                "ready_at": self.ready_at,
                "command": list(self.last_command),
            }

    def phases(self) -> list[dict]:
        now = time.time()
        out = []
        with self._lock:
            p_idx = self._phase_index
            has_drafter = self._has_drafter
            for idx, (key, label, _, typical) in enumerate(PHASES):
                if key == "drafter" and not has_drafter:
                    status = "skipped"
                    sec = 0.0
                elif idx < p_idx:
                    status = "done"
                    sec = self._phase_done.get(idx, 0.0)
                elif idx == p_idx:
                    status = "active"
                    sec = max(0.0, now - self._phase_start.get(idx, self.started_at or now))
                else:
                    status = "pending"
                    sec = 0.0
                out.append({
                    "key": key,
                    "label": label,
                    "status": status,
                    "typical": typical,
                    "seconds": round(sec, 1),
                })
        return out

    def _enter_phase(self, idx: int) -> None:
        now = time.time()
        with self._lock:
            if idx <= self._phase_index or self._stale():
                return
            for prev in range(self._phase_index, idx):
                start_t = self._phase_start.get(prev, self.started_at or now)
                self._phase_done.setdefault(prev, max(0.1, now - start_t))
            self._phase_index = idx
            self._phase_start[idx] = now

    def refresh_clients(self, write: bool = False) -> dict:
        if self.config.mock:
            return self.clients
        report = clients.sync_all(
            self.config.api_base_url,
            self.context,
            self.active_variant,
            vision=self.config.vision,
            write=write and self.config.register_clients,
            gpu_label=self.gpu_label,
            slots=self.slots,
            api_key=self.config.api_key,
            key_file=self.config.key_file_path,
            subagent=self.subagent_context,
            agents=self.config.agents,
            existing_only=self.config.agents_kept,
        )
        with self._lock:
            self.clients = report
        return report

    def check_external(self) -> bool:
        try:
            host = LOCAL_HOST if self.config.bind_host in (LOCAL_HOST, "0.0.0.0") else self.config.bind_host
            status, _ = http_get(
                f"http://{host}:{self.config.api_port}/health",
                timeout=1.2,
                api_key=self.config.api_key,
            )
            if status == 200:
                with self._lock:
                    if self._stale():
                        return False
                    self.state = "ready"
                    self.external = True
                    self.ready_at = time.time()
                    self.generation += 1
                self.refresh_clients(write=False)
                self.log.add("Detected an already running llama-server on the API port.", "step")
                return True
        except (OSError, urllib.error.URLError):
            pass
        return False

    def external_gone(self) -> None:
        with self._lock:
            if self.external:
                self.external = False
                self.state = "stopped"
                self.message = "The external server stopped"

    def mark_ready(self) -> None:
        now = time.time()
        with self._lock:
            if self.state != "starting" or self._stale():
                return
            for prev in range(self._phase_index, len(PHASES)):
                start_t = self._phase_start.get(prev, self.started_at or now)
                self._phase_done.setdefault(prev, max(0.1, now - start_t))
            self._phase_index = len(PHASES)
            self.state = "ready"
            self.ready_at = now
        self.refresh_clients(write=True)
        elapsed = round(self.ready_at - self.started_at, 1) if self.started_at else 0
        self.log.add(
            f"=== {self.active_short} ready in {elapsed} s ({self.context:,} context, {self.kv_k}/{self.kv_v} KV, {self.backend}).",
            "step",
        )

    def start(self, preset_name: str | None = None, force: bool = False) -> bool:
        with self._lock:
            if self.state in ("preflight", "starting", "ready", "stopping"):
                return False
            if preset_name and (preset_name in PRESETS or preset_name.startswith("local:")):
                self.preset = preset_name
                self.config.preset = preset_name
            self.state = "preflight"
            self.message = ""
            self.error = None
            self.warnings = []
            self.preflight = []
            self.gpu_processes = []
            self._phase_index = 0
            self._phase_start = {0: time.time()}
            self._phase_done = {}
            self.started_at = time.time()
            self.ready_at = 0.0
            self.external = False
            self.sleeping = False
            self.sleep_since = 0.0
            self.generation += 1
            self._start_cancel.set()  # whatever is left of an earlier start is over
            cancel = self._start_cancel = threading.Event()
        threading.Thread(target=self._run_start, args=(force, cancel), name="server-start", daemon=True).start()
        return True

    def _stale(self) -> bool:
        """Call with the lock held. True in the worker of a start that was stopped or replaced by a newer one.

        Every start has its own cancel event; `_start_cancel` is the one of the current start. A stale worker
        must not change the state, the warnings or the process of the supervisor. Other threads are never stale.
        """
        cancel = getattr(self._worker, "cancel", None)
        return cancel is not None and (cancel.is_set() or self._start_cancel is not cancel)

    def _warn(self, text: str) -> None:
        """Add a warning for the start that runs in this thread."""
        with self._lock:
            if not self._stale() and text not in self.warnings:
                self.warnings.append(text)

    def _block(self, title: str, checks: list[dict], forceable: bool = False, hogs: list[dict] | None = None) -> None:
        detail = "; ".join(c["detail"] for c in checks if not c.get("ok") and c.get("detail"))
        with self._lock:
            if self._stale():
                return
            self.state = "blocked"
            self.preflight = checks
            self.gpu_processes = hogs or []
            self.error = {"title": title, "detail": detail, "raw": "", "forceable": forceable}
        self.log.add(f"WARNING: {title}" + (f": {detail}" if detail else ""), "warn")

    def _fail(self, title: str, detail: str, raw: str = "") -> None:
        with self._lock:
            if self._stale():
                return
            self.state = "failed"
            self.error = {"title": title, "detail": detail, "raw": raw, "forceable": False}
        self.log.add(f"ERROR: {title}: {detail}", "error")

    def _run_start(self, force: bool = False, cancel: threading.Event | None = None) -> None:
        """The start worker. `cancel` is set by stop(); the start then ends without spawning llama-server."""
        if cancel is None:
            with self._lock:
                cancel = self._start_cancel = threading.Event()
        self._worker.cancel = cancel
        self._worker.proc = None
        self._worker.hint = None
        try:
            self._start(force, cancel)
        except provision.DownloadCancelled:
            pass  # stopped while a file was being hashed
        except Exception as exc:  # noqa: BLE001  a start must never hang in "Checking"
            proc = self._worker.proc
            if proc is not None:
                # Nobody reads its output any more, so it would stall once the pipe is full.
                try:
                    proc.kill()
                    proc.wait(timeout=10)
                except (OSError, subprocess.TimeoutExpired):
                    pass
                with self._lock:
                    if self._process is proc:
                        self._process = None
            self.log.add(f"ERROR: start failed: {traceback.format_exc()}", "error")
            if isinstance(exc, OSError) and proc is None:
                self._fail("The start could not access a file", str(exc))
            else:
                self._fail("The start failed unexpectedly", f"{type(exc).__name__}: {exc}")
        finally:
            self._worker.cancel = None
            self._worker.proc = None
            with self._lock:
                if self._start_cancel is cancel and self._process is None and self.state in ("preflight", "starting"):
                    # Stopped before llama-server ran. (A start that ends any other way has set its own state.)
                    self.state, self.message = "stopped", "Stopped"

    def _verified(self, preset_name: str, resolved: dict, lib, cancel: threading.Event) -> dict | None:
        """Check the files of this start against the catalog checksums. Returns the files to start with, or
        None when the start is blocked.

        A file found by name and size is hashed once before its first start; the result is remembered.
        """
        def verifying(text: str) -> None:
            with self._lock:
                if self._stale():
                    return
                self.message = text
            self.log.add(f"=== {text}", "step")

        def blocked(detail: str) -> None:
            self._block(
                "A model file does not match its checksum",
                [{"label": "Checksum", "ok": False, "detail": detail}],
                forceable=False,
            )

        def own_files() -> list[tuple[str, Path]]:
            return provision.verify_own_files(
                self.config, resolved, catalog_paths, progress=verifying, cancel_event=cancel,
            )

        try:
            keys = provision.needed_artifacts(self.config, preset_name, resolved)
            problems = provision.verify_artifacts(self.config, keys, library=lib, progress=verifying, cancel_event=cancel)
            if problems:
                blocked(" ".join(problems))
                return None
            # Files that were not picked from the catalog (a local model, the head or projector paired with it)
            # have no pinned checksum. One that carries the name and size of a catalog file claims to be that
            # file, so it is checked all the same.
            catalog_paths = [provision.locate_artifact_path(self.config, key, lib) for key in keys]
            failed = own_files()
            left_out: set[str] = set()
            while True:
                paired = [
                    path for role, path in failed
                    if (role == "drafter" and resolved.get("drafter_opportunistic"))
                    or (role == "mmproj" and resolved.get("mmproj_auto"))
                ]
                if not paired:
                    break
                again = [path for path in paired if str(path) in left_out]
                if again:
                    # Cannot happen while a failed result is remembered. If it does, the start stops here
                    # rather than load a file that failed its check or go round for ever.
                    blocked(f"{again[0]} does not match the checksum of the catalog file it claims to be.")
                    return None
                left_out.update(str(path) for path in paired)
                # Gemma Station paired this file with the model, not the user, so it is not loaded. Its result
                # is remembered: resolving again leaves it out (as the settings preview does from now on),
                # pairs the next file on disk if there is one, and says so in `rejected`. Every round leaves
                # out at least one more file, so the loop ends when the files on disk are used up.
                resolved = provision.resolve_model_paths(self.config, preset_name, library=lib)
                failed = own_files()
            for _role, path in failed:
                self._warn(
                    f"{path.name} has the name and size of a catalog file but not its SHA-256 checksum. "
                    "You picked this file yourself, so it is loaded as it is."
                )
            return resolved
        finally:
            with self._lock:
                if not self._stale():
                    self.message = ""

    def _start(self, force: bool, cancel: threading.Event) -> None:
        if self.before_start is not None:
            self.before_start()
        preset_name = self.preset
        lib = self._lib()
        resolved = self._verified(preset_name, provision.resolve_model_paths(self.config, preset_name, library=lib), lib, cancel)
        if resolved is None or cancel.is_set():
            return
        geom = resolved["geometry"]
        tuning = self.config.resolve_tuning(preset_name, local_meta=resolved.get("target_meta"))
        checks: list[dict] = []

        for note in resolved.get("rejected") or []:
            self._warn(note)
        if resolved.get("drafter_warning"):
            self._warn(resolved["drafter_warning"])
        hint = ARTIFACTS.get(resolved.get("drafter_hint") or "")
        if hint:
            self._warn(
                f"No MTP drafter for {resolved['short']} is on disk, so it decodes slower than it could. "
                f"Pick {Path(hint['local']).stem} under Settings -> Gemma 4 tuning -> Drafter: "
                f"Gemma Station downloads it ({hint['bytes'] / 1e6:.0f} MB) and pairs it."
            )

        # 1. Detect GPUs, rank relevant GPU, and resolve backend
        card = None
        selection = None
        rows: list[dict] = []
        try:
            rows = gpu.query_once(self.config.gpu_match, timeout=8.0, include_all=True)
            with self._lock:
                if self._stale():
                    return
                self.free_at_start = {
                    gpu.gpu_key(row): float(row["mem_free"]) for row in rows if row.get("mem_free") is not None
                }
            selection = gpu.select_relevant_gpu(
                rows,
                match=self.config.gpu_match,
                requested_backend=self.config.backend,
                vision=self.config.vision,
                library=lib,
            )
            card = selection["card"]
            if selection["reason"]:
                self.log.add(f"=== GPU selection: {selection['reason']}", "step")
        except Exception as exc:
            self._warn(f"GPU preflight skipped ({exc}); using default context.")

        backend = selection["backend"] if selection else resolve_backend(self.config.backend, card)
        gpu_idx = card["index"] if (card and card.get("vendor") == "nvidia") else None
        with self._lock:
            if self._stale():
                return
            self.backend = backend
            self.gpu_label = gpu.short_name(card) if card else ""
            self.active_title = resolved["title"]
            self.active_short = resolved["short"]
            self.active_variant = resolved["variant"]
            self.active_family = geom.family
            self.active_spec_type = resolved["spec_type"]
            self.active_drafter = resolved["drafter_path"].name if resolved["drafter_path"] else ""
            self.active_tuning = tuning
            self._has_drafter = bool(self.config.spec_enabled and resolved["drafter_path"] and "draft-" in resolved["spec_type"])
            self.facts["backend"] = backend

        # 2. Binary & models
        install = provision.check_installation(self.config, preset_name, backend=backend, library=lib)
        checks.append({
            "label": f"llama-server ({LLAMA_CPP_TAG} {backend})",
            "ok": install["llama_server_ok"],
            "detail": install["llama_server"] if install["llama_server_ok"] else "Missing. Run Setup first.",
        })
        missing = install["missing_models"]
        checks.append({
            "label": f"Model ({resolved['short']})",
            "ok": not missing,
            "detail": (
                f"Ready ({resolved['target_path'].name})" if (not missing and resolved["target_path"])
                else "Present and verified" if not missing
                else "Missing: " + ", ".join(ARTIFACTS[k]["local"] if k in ARTIFACTS else k for k in missing)
            ),
        })

        # 3. Port check
        port_busy = _port_open(self.config.api_port)
        if port_busy and self.check_external():
            return
        checks.append({
            "label": f"API port {self.config.api_port}",
            "ok": not port_busy,
            "detail": "Free" if not port_busy else f"Port {self.config.api_port} is already in use by another program",
        })

        if not install["llama_server_ok"] or missing or port_busy:
            self._block("Cannot start yet", checks, forceable=False)
            return
        if cancel.is_set():
            return

        if self.config.vision and resolved["mmproj_path"] is None:
            self._warn(f"Vision enabled, but no mmproj GGUF was found for {resolved['short']}; running text-only.")

        # 4. Fit the context to free VRAM (global layers with head_dim=512 grow with context, SWA layers stay at W=1024)
        target_ctx = self.config.effective_target_context(preset_name, local_meta=resolved.get("target_meta"))
        chosen_ctx = target_ctx
        slots = max(1, int(self.config.slots))
        server_bin = Path(install["llama_server"])
        # The plan asks this very binary which KV formats it stores, so the fit and the start cannot differ.
        plan = plan_fit(self.config, preset_name, resolved, card, rows, backend, server_bin=server_bin)
        chosen_k, chosen_v = plan["kv_k"], plan["kv_v"]
        kv_explicit = plan["kv_explicit"]
        kv_override = (chosen_k, chosen_v)
        if plan["kv_note"]:
            self._warn(plan["kv_note"])
        if kv_explicit and "nvfp4" in kv_override and card and not is_blackwell(card):
            self._warn(
                f"NVFP4 KV runs at about half speed on {card['name']}; set KV cache to Auto or q4_0/q4_0 for full speed."
            )
        if (
            kv_explicit and self.config.spec_enabled and "draft-mtp" in (resolved.get("spec_type") or "")
            and breaks_mtp_drafter(chosen_k, chosen_v, card)
        ):
            self._warn(
                f"FP8 KV breaks the MTP drafter on {card['name']}: it accepts few of its drafts and decoding is "
                "no faster than without a drafter. Set KV cache to Auto or q8_0/nvfp4."
            )
        fit_result = plan["fit"]
        second: dict | None = plan["second"]
        use_second: bool = plan["use_second"]
        free_mib_val: float | None = plan["free_mib"]
        if plan["fitted"]:
            free_mib = float(card["mem_free"])
            total_mib = float(card.get("mem_total") or 0)
            if use_second:
                self._warn(
                    f"{plan['split_reason']}: spread over {gpu.short_name(card)} and {gpu.short_name(second)}. "
                    + SPLIT_NOTE
                )
                with self._lock:
                    if self._stale():
                        return
                    self.gpu_label = f"{gpu.short_name(card)} + {gpu.short_name(second)}"
            if plan["drafter_reason"]:
                resolved = dict(resolved)
                resolved["drafter_path"] = None
                resolved["drafter_meta"] = None
                resolved["drafter_key"] = None
                resolved["drafter_opportunistic"] = False
                resolved["spec_type"] = "ngram-mod"
                with self._lock:
                    if self._stale():
                        return
                    self.active_spec_type = "ngram-mod"
                    self.active_drafter = ""
                    self._has_drafter = False
                self._warn(f"{plan['drafter_reason']}: running with ngram-mod, which needs no VRAM. " + NO_DRAFTER_NOTE)
            if fit_result is None:
                hogs = gpu.gpu_processes(max_mib=total_mib or 32768)
                t_bytes = (
                    int(resolved["target_meta"]["bytes"])
                    if resolved.get("target_meta")
                    else ARTIFACTS[PRESETS[preset_name]["target"]]["bytes"]
                )
                d_bytes = int(plan["drafter_meta"]["bytes"]) if plan["drafter_meta"] else 0
                min_gib = fixed_vram_gib(
                    t_bytes,
                    geom,
                    drafter_bytes=d_bytes,
                    drafter_type=resolved["spec_type"],
                    vision=bool(self.config.vision and resolved["mmproj_path"] is not None),
                    slots=slots,
                    card_total_mib=total_mib or None,
                ) + 0.9
                checks.append({
                    "label": "Free VRAM",
                    "ok": False,
                    "detail": (
                        f"{free_mib / 1024:.1f} GiB free on {card['name']} "
                        f"('{resolved['short']}' needs at least ~{min_gib:.1f} GiB)"
                    ),
                })
                if not force:
                    self._block("Not enough free VRAM", checks, forceable=True, hogs=hogs)
                    return
                self._warn("Started anyway with too little free VRAM. Windows may page GPU memory, which slows the model down.")
            else:
                chosen_ctx = fit_result["context"]
                chosen_k = fit_result["kv_k"]
                chosen_v = fit_result["kv_v"]
                where = (
                    f"{free_mib / 1024:.1f} GiB free on {card['name']} and "
                    f"{float(second['mem_free']) / 1024:.1f} GiB on {second['name']}"
                    if use_second else f"{free_mib / 1024:.1f} GiB free on {card['name']}"
                )
                checks.append({
                    "label": "Free VRAM",
                    "ok": True,
                    "detail": f"{where} → {chosen_ctx:,} tokens ({chosen_k}/{chosen_v} KV)",
                })
                if chosen_ctx < target_ctx:
                    fitted_note = (
                        f"Context fitted from {target_ctx:,} to {chosen_ctx:,} tokens, the most that fits "
                        f"{(free_mib_val or free_mib) / 1024:.1f} GiB of free VRAM"
                    )
                    if plan["context_explicit"]:
                        self._warn(fitted_note + ".")
                    else:
                        self.log.add(f"=== {fitted_note}", "step")
                if fit_result.get("kv_downgraded"):
                    self.log.add(
                        f"=== KV cache: {chosen_k}/{chosen_v}, the most precise format that holds "
                        f"{chosen_ctx:,} tokens in the free VRAM",
                        "step",
                    )

        sub_ctx, sub_fits = compute_subagent_context(chosen_ctx, slots, self.config.main_first)
        clients.write_key_file(self.config.key_file_path, self.config.api_key)

        engine_version = provision.llama_server_version(server_bin)
        with self._lock:
            if self._stale():
                return
            self.facts["engine_version"] = engine_version
        device_id = resolve_ggml_device(server_bin, card, backend)
        cmd, env = build_command(
            self.config,
            server_bin,
            preset_name,
            chosen_ctx,
            chosen_k,
            chosen_v,
            backend=backend,
            gpu_index=gpu_idx,
            device_id=device_id,
            resolved=resolved,
            free_mib=free_mib_val,
            second_gpu_index=int(second["index"]) if (use_second and second) else None,
        )

        with self._lock:
            if self._stale():
                return  # stopped while the checks ran
            self.preflight = checks
            self.context = chosen_ctx
            self.kv_k = chosen_k
            self.kv_v = chosen_v
            self.slots = slots
            self.subagent_context = sub_ctx
            self.subagent_fits = sub_fits
            self.fit_info = fit_result
            self.last_command = cmd
            self.facts["kv_tokens"] = chosen_ctx
            self.facts["kv_type"] = f"{chosen_k}/{chosen_v}"
            self.facts["profile"] = tuning["profile"]
            self.facts["reasoning"] = tuning["reasoning"]
            self.facts["spec_type"] = resolved["spec_type"]
            self.state = "starting"
        self._enter_phase(1)

        gpu_note = f", GPU #{gpu_idx} ({card['name']})" if (card and gpu_idx is not None) else (f", {card['name']}" if card else "")
        if use_second and second:
            gpu_note += f" + GPU #{second['index']} ({second['name']})"
        slot_note = f", {slots} unified slots" if slots > 1 else ""
        sub_note = f", subagents up to {sub_ctx:,} ({SUBAGENT_MODEL_ID})" if sub_ctx else ""
        spec_note = f", {resolved['spec_type']}" + (f" ({resolved['drafter_path'].name})" if resolved["drafter_path"] else "")
        self.log.add(
            f"=== Starting llama-server ({resolved['title']}, {backend}{gpu_note}, ctx {chosen_ctx:,}, "
            f"KV {chosen_k}/{chosen_v}, profile {tuning['profile']}{spec_note}{slot_note}{sub_note})",
            "step",
        )
        self.log.add("--- Command: " + " ".join(cmd), "info")

        max_attempts = 2 if (backend == "cuda" and os.name == "nt") else 1
        code = 0
        output_lines = 0
        proc: subprocess.Popen | None = None
        for attempt in range(max_attempts):
            output_lines = 0
            try:
                # Checked and spawned under one lock. stop() takes the same lock: it either comes first, and no
                # process is started, or it finds this process and ends it. A newer start cannot get in between.
                with self._lock:
                    if self._stale():
                        return
                    proc = subprocess.Popen(
                        cmd,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT,
                        text=True,
                        encoding="utf-8",
                        errors="replace",
                        env=env,
                        creationflags=NO_WINDOW,
                    )
                    self._process = proc
                    self._worker.proc = proc
            except OSError as exc:
                self._fail("Could not launch llama-server", str(exc))
                return
            self._reset_slot()

            assert proc.stdout is not None
            for raw in proc.stdout:
                line = raw.rstrip()
                if not line:
                    continue
                output_lines += 1
                if _POLL_NOISE.search(line):
                    continue
                self.log.add(line)
                if cancel.is_set():
                    continue  # stopped: the rest of its output is logged, nothing more
                self._parse_slot_line(line)
                self._parse_sleep_line(line)
                m_off = _OFFLOAD_RE.search(line)
                if m_off and int(m_off.group(1)) < int(m_off.group(2)):
                    cpu_layers = int(m_off.group(2)) - int(m_off.group(1))
                    self._warn(
                        f"{cpu_layers} of {m_off.group(2)} layers run on the CPU because the VRAM is full. "
                        "Lower the context or pick a smaller quantization for full speed."
                    )
                m_ctx = _FACT_CTX.search(line)
                if m_ctx:
                    with self._lock:
                        self.facts["kv_tokens"] = int(m_ctx.group(1))
                for idx, (_, _, pattern, _) in enumerate(PHASES):
                    if pattern and pattern.search(line):
                        self._enter_phase(idx)
                if _READY_RE.search(line):
                    self.mark_ready()
                self._note_hints(line)

            code = proc.wait()
            with self._lock:
                still_starting = self.state == "starting" and not self._stale()
            if (
                attempt + 1 < max_attempts
                and still_starting
                and (code & 0xFFFFFFFF) == 0xC0000005
                and output_lines == 0
            ):
                self.log.add(
                    "WARNING: llama-server hit a transient CUDA init error (0xC0000005), retrying once in 2 s ...",
                    "warn",
                )
                time.sleep(2.0)
                continue
            break

        self._worker.proc = None
        recovery = engine_recovery(self.config, backend, server_bin)
        # One lock section: whether this start still owns the state is decided where the state is written.
        with self._lock:
            if self._process is proc:
                self._process = None
            if self._start_cancel is not cancel:
                return  # a newer start owns the state by now
            self._slot = self._idle_slot()
            was_running = self.state in ("starting", "ready")
            self.sleeping = False
            self.sleep_since = 0.0
            if was_running and code != 0:
                # What llama-server itself said went wrong, else what its exit code means. Warnings of the plan
                # (a fitted context, a second card) are no reason for a crash and are not shown as one.
                hint = getattr(self._worker, "hint", None)
                if hint == LIBRARY_HINT:
                    hint = f"{hint} {recovery}"
                detail = hint or describe_exit_code(code, backend, output_lines, recovery=recovery)
                raw_tail = "\n".join(self.log.errors(5))
                if not raw_tail and output_lines == 0:
                    raw_tail = f"No stdout/stderr was emitted before exit (code {code}, 0x{code & 0xFFFFFFFF:08X})."
                self.state = "failed"
                self.error = {"title": "The server stopped with an error", "detail": detail, "raw": raw_tail, "forceable": False}
            elif self.state not in ("failed", "blocked"):
                self.state = "stopped"
                self.message = "Stopped"
        self.log.add(f"=== llama-server exited (code {code})", "step")

    def stop(self) -> None:
        with self._lock:
            proc = self._process
            if self.external:
                self.external = False
                self.state = "stopped"
                self.message = "Detached from external server"
                return
            # The start that is running is over: its worker changes nothing from here on. It spawns under this
            # lock, so either no process exists yet and none will be started, or `proc` is its process.
            stopped_start = self._start_cancel
            stopped_start.set()
            if proc is None or proc.poll() is not None:
                self.state = "stopped"
                self.message = "Stopped"
                return
            self.state = "stopping"
        self.log.add("--- Stopping llama-server ...", "step")
        try:
            proc.terminate()
            proc.wait(timeout=8)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)
        except OSError:
            pass
        with self._lock:
            # While this stop waited for the process, the worker may have finished and a newer start may have
            # been accepted. That start owns the state; this stop is done.
            if self._start_cancel is stopped_start and self.state == "stopping":
                self.state = "stopped"
                self.message = "Stopped"

    def shutdown(self) -> None:
        self.stop()
