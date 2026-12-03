"""GPU discovery, relevance ranking and live monitoring for NVIDIA (nvidia-smi) and AMD/Intel (WDDM / amdgpu sysfs).

At startup, Gemma Station lists all physical GPUs (NVIDIA, AMD, Intel) and picks the relevant GPU:
- Uses the user's selection (--gpu / dashboard selector) when set.
- Otherwise filters out virtual adapters and integrated GPUs, prefers discrete GPUs with >= 7.5 GiB VRAM
  that currently fit Gemma 4, and ranks them by VRAM tier
  (e.g. RTX 5090 32 GB -> CUDA / Artemis v1.2 or 31B, RTX 3080 Ti 12 GB -> CUDA / Gemma 4 12B UD-Q4_K_XL).
- Keeps the largest suitable GPU as primary even if busy and offers any free secondary GPU as an option.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import threading
import time
from pathlib import Path

from .config import (
    MIN_SUPPORTED_GPU_MIB,
    fit_context,
    recommended_preset,
    resolve_backend,
)
from .gguf_meta import LocalLibrary

NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)

_VIRTUAL_RE = re.compile(
    r"basic display|virtual|parsec|remote display|citrix|vmware|iddsample|spacedesk|usb\s+display|luminon",
    re.I,
)
_INTEGRATED_RE = re.compile(
    r"radeon\(tm\)\s+graphics|amd\s+radeon\s+graphics$|vega\s+[3689]\b|vega\s+1[01]\b|"
    r"uhd\s+graphics|hd\s+graphics|iris\s+(xe|plus|pro)|intel\(r\)\s+graphics|microsoft\s+basic",
    re.I,
)
_DISCRETE_RE = re.compile(
    r"nvidia|geforce|rtx|gtx|quadro|tesla|titan|a100|h100|h200|l40|b200|"
    r"radeon\s+(rx|pro|vii|instinct|vega\s+(56|64)|fury|r9|hd\s+[789])|"
    r"intel\(r\)\s+arc\s+[ab]\d|arc\s+[ab]\d",
    re.I,
)

_AMD_PCI_IDS = {
    "0x73bf": "AMD Radeon RX 6800 XT",
    "0x73df": "AMD Radeon RX 6700 XT",
    "0x73ff": "AMD Radeon RX 6600 XT",
    "0x744c": "AMD Radeon RX 7900 XT/XTX",
    "0x747e": "AMD Radeon RX 7800 XT",
    "0x7550": "AMD Radeon RX 9070 XT",
}

_WIN_GPU_QUERY = r"""
$ErrorActionPreference = 'SilentlyContinue'
$adapters = @()
$regBase = 'HKLM:\SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}'
$regItems = Get-ChildItem -Path $regBase | Where-Object { $_.PSChildName -match '^\d{4}$' }
$regByDesc = @{}
foreach ($item in $regItems) {
  $p = Get-ItemProperty -Path $item.PSPath
  $desc = $p.DriverDesc
  $qw = $p.'HardwareInformation.qwMemorySize'
  if ($desc -and $qw) {
    $bytes = if ($qw -is [byte[]]) { [BitConverter]::ToUInt64($qw, 0) } else { [uint64]$qw }
    if ($bytes -gt 0) { $regByDesc[$desc] = [math]::Round($bytes / 1MB) }
  }
}

$memCounters = @(Get-CimInstance -ClassName Win32_PerfFormattedData_GPUPerformanceCounters_GPUAdapterMemory)
$engCounters = @(Get-CimInstance -ClassName Win32_PerfFormattedData_GPUPerformanceCounters_GPUEngine)

$memByLuid = @{}
foreach ($m in $memCounters) {
  if ($m.Name -match '(luid_0x[0-9a-fA-F]+_0x[0-9a-fA-F]+)') {
    $luid = $Matches[1].ToLower()
    $used = [math]::Round(($m.DedicatedUsage) / 1MB)
    $shared = [math]::Round(($m.SharedUsage) / 1MB)
    if (-not $memByLuid.ContainsKey($luid) -or $used -gt $memByLuid[$luid].used) {
      $memByLuid[$luid] = @{ used = $used; shared = $shared }
    }
  }
}

$utilByLuid = @{}
foreach ($e in $engCounters) {
  if ($e.Name -match '(luid_0x[0-9a-fA-F]+_0x[0-9a-fA-F]+)' -and $e.Name -match 'engtype_(3D|Compute|Copy)') {
    $luid = $Matches[1].ToLower()
    $v = [double]$e.UtilizationPercentage
    if (-not $utilByLuid.ContainsKey($luid) -or $v -gt $utilByLuid[$luid]) {
      $utilByLuid[$luid] = $v
    }
  }
}

$controllers = @(Get-CimInstance -ClassName Win32_VideoController | Where-Object { $_.Name -notmatch 'Virtual|Basic Display|Parsec|Remote Display|Citrix|VMware|IddSample' })
$luids = @($memByLuid.Keys | Sort-Object { -$memByLuid[$_].used })
$idx = 0
foreach ($vc in $controllers) {
  $total = if ($regByDesc.ContainsKey($vc.Name)) { $regByDesc[$vc.Name] } elseif ($vc.AdapterRAM) { [math]::Round([uint64]$vc.AdapterRAM / 1MB) } else { 0 }
  $adapters += [pscustomobject]@{
    index = $idx
    name = $vc.Name
    mem_total = $total
    driver = $vc.DriverVersion
  }
  $idx++
}

$counterRows = foreach ($k in $luids) {
  [pscustomobject]@{
    luid = $k
    mem_used = $memByLuid[$k].used
    mem_shared = $memByLuid[$k].shared
    util = if ($utilByLuid.ContainsKey($k)) { [math]::Round($utilByLuid[$k], 1) } else { 0.0 }
  }
}

[pscustomobject]@{
  adapters = @($adapters)
  counters = @($counterRows)
} | ConvertTo-Json -Depth 4 -Compress
"""

_PROCESS_QUERY = r"""
$ErrorActionPreference = 'SilentlyContinue'
$rows = Get-CimInstance -ClassName Win32_PerfFormattedData_GPUPerformanceCounters_GPUProcessMemory |
  Where-Object { $_.DedicatedUsage -gt 150MB } | Sort-Object DedicatedUsage -Descending | Select-Object -First 8
$out = foreach ($row in $rows) {
  $id = if ($row.Name -match 'pid_(\d+)_') { [int]$Matches[1] } else { 0 }
  $proc = if ($id) { Get-Process -Id $id -ErrorAction SilentlyContinue } else { $null }
  [pscustomobject]@{ pid = $id; name = $(if ($proc) { $proc.ProcessName } else { 'unknown' }); mib = [math]::Round($row.DedicatedUsage / 1MB) }
}
ConvertTo-Json -Compress -InputObject @($out)
"""

_NV_FIELDS = (
    "index", "name", "utilization.gpu", "memory.used", "memory.total",
    "memory.free", "power.draw", "power.limit", "temperature.gpu", "fan.speed",
)


def _number(text) -> float | None:
    try:
        return float(text)
    except (ValueError, TypeError):
        return None


def parse_nvidia_line(line: str) -> dict | None:
    parts = [part.strip() for part in line.split(",")]
    if len(parts) != len(_NV_FIELDS):
        return None
    index = _number(parts[0])
    if index is None:
        return None
    return {
        "index": int(index),
        "name": parts[1],
        "vendor": "nvidia",
        "util": _number(parts[2]),
        "mem_used": _number(parts[3]),
        "mem_total": _number(parts[4]),
        "mem_free": _number(parts[5]),
        "power": _number(parts[6]),
        "power_limit": _number(parts[7]),
        "temp": _number(parts[8]),
        "fan": _number(parts[9]),
        "source": "nvidia-smi",
    }


def _query_nvidia(timeout: float = 5.0) -> list[dict]:
    try:
        result = subprocess.run(
            ["nvidia-smi", f"--query-gpu={','.join(_NV_FIELDS)}", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=timeout, creationflags=NO_WINDOW,
        )
    except OSError:
        return []
    if result.returncode != 0:
        return []
    return [row for row in (parse_nvidia_line(line) for line in result.stdout.splitlines()) if row]


def _guess_vendor(name: str) -> str:
    low = name.lower()
    if "nvidia" in low or "geforce" in low or "rtx" in low or "gtx" in low or "quadro" in low:
        return "nvidia"
    if "amd" in low or "radeon" in low:
        return "amd"
    if "intel" in low or "arc" in low:
        return "intel"
    return "unknown"


def is_virtual(row: dict) -> bool:
    return bool(_VIRTUAL_RE.search(row.get("name") or ""))


def is_discrete(row: dict) -> bool:
    name = (row.get("name") or "").strip()
    if not name or is_virtual(row):
        return False
    if _INTEGRATED_RE.search(name):
        return False
    if row.get("vendor") == "nvidia":
        return True
    if _DISCRETE_RE.search(name):
        return True
    return (row.get("mem_total") or 0) >= MIN_SUPPORTED_GPU_MIB and row.get("vendor") != "unknown"


def second_card(rows: list[dict], primary: dict | None, min_free_mib: float = 4096) -> dict | None:
    """The NVIDIA card with the most free memory besides `primary`, to spread a model over two cards."""
    if not primary or primary.get("vendor") != "nvidia":
        return None
    others = [
        row for row in rows
        if row.get("vendor") == "nvidia"
        and row.get("index") != primary.get("index")
        and (row.get("mem_free") or 0) >= min_free_mib
    ]
    return max(others, key=lambda row: row.get("mem_free") or 0, default=None)


def gpu_key(row: dict) -> str:
    """Names one card across two readings."""
    return f"{row.get('index')}|{row.get('name')}"


def free_without_model(rows: list[dict], free_before: dict[str, float]) -> list[dict]:
    """The readings as they were before the model was loaded: what a restart has to work with."""
    return [
        dict(row, mem_free=max(float(row.get("mem_free") or 0.0), free_before.get(gpu_key(row), 0.0)))
        if row.get("mem_free") is not None else row
        for row in rows
    ]


def short_name(card: dict | None) -> str:
    if not card or not card.get("name"):
        return "GPU"
    return (
        card["name"]
        .replace("NVIDIA GeForce ", "")
        .replace("AMD Radeon ", "Radeon ")
        .strip()
    )


def parse_windows_payload(payload: dict) -> list[dict]:
    """Merge 64-bit registry adapter VRAM sizes with live WDDM performance counters."""
    adapters = payload.get("adapters") or []
    counters = payload.get("counters") or []
    if isinstance(adapters, dict):
        adapters = [adapters]
    if isinstance(counters, dict):
        counters = [counters]

    used_counters = list(counters)
    rows: list[dict] = []
    for idx, adapter in enumerate(adapters):
        if not isinstance(adapter, dict) or not adapter.get("name"):
            continue
        name = str(adapter["name"])
        if _VIRTUAL_RE.search(name):
            continue
        mem_total = _number(adapter.get("mem_total")) or 0.0
        chosen = None
        for c in used_counters:
            used = _number(c.get("mem_used")) or 0.0
            if mem_total <= 0 or used <= mem_total * 1.05:
                chosen = c
                break
        if chosen is not None:
            used_counters.remove(chosen)
        mem_used = _number(chosen.get("mem_used")) if chosen else None
        mem_free = max(0.0, mem_total - mem_used) if (mem_total > 0 and mem_used is not None) else None
        rows.append({
            "index": int(adapter.get("index", idx)),
            "name": name,
            "vendor": _guess_vendor(name),
            "util": _number(chosen.get("util")) if chosen else None,
            "mem_used": mem_used,
            "mem_total": mem_total if mem_total > 0 else None,
            "mem_free": mem_free,
            "mem_shared": _number(chosen.get("mem_shared")) if chosen else None,
            "power": None,
            "power_limit": None,
            "temp": None,
            "fan": None,
            "driver": adapter.get("driver"),
            "source": "windows-wddm",
        })
    return rows


def _query_windows(timeout: float = 12.0) -> list[dict]:
    result = subprocess.run(
        ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", _WIN_GPU_QUERY],
        capture_output=True, text=True, timeout=timeout, creationflags=NO_WINDOW,
    )
    if result.returncode != 0:
        raise RuntimeError(result.stderr.strip() or f"powershell exit {result.returncode}")
    text = result.stdout.strip()
    if not text:
        return []
    return parse_windows_payload(json.loads(text))


def _read_text(path: Path) -> str | None:
    try:
        return path.read_text(encoding="utf-8").strip()
    except OSError:
        return None


def query_linux_sysfs(drm_root: Path = Path("/sys/class/drm")) -> list[dict]:
    """Read AMD GPUs directly from amdgpu sysfs (no rocm-smi required)."""
    if not drm_root.is_dir():
        return []
    rows: list[dict] = []
    for card in sorted(drm_root.glob("card[0-9]*")):
        if "-" in card.name:
            continue
        dev = card / "device"
        vram_total_s = _read_text(dev / "mem_info_vram_total")
        vram_used_s = _read_text(dev / "mem_info_vram_used")
        if vram_total_s is None or vram_used_s is None:
            continue
        vendor_id = (_read_text(dev / "vendor") or "").lower()
        product = _read_text(dev / "product_name")
        if not product:
            device_id = (_read_text(dev / "device") or "").lower()
            product = _AMD_PCI_IDS.get(device_id) or f"AMD GPU ({device_id or card.name})"
            if vendor_id != "0x1002":
                product = f"GPU {card.name} ({vendor_id}:{device_id})"
        mem_total = round(int(vram_total_s) / (1024 * 1024), 1)
        mem_used = round(int(vram_used_s) / (1024 * 1024), 1)
        util = _number(_read_text(dev / "gpu_busy_percent"))
        temp = power = power_limit = None
        hwmon_dir = dev / "hwmon"
        if hwmon_dir.is_dir():
            for hm in sorted(hwmon_dir.glob("hwmon*")):
                t_raw = _read_text(hm / "temp1_input")
                if t_raw and temp is None:
                    temp = round(int(t_raw) / 1000.0, 1)
                p_raw = _read_text(hm / "power1_average") or _read_text(hm / "power1_input")
                if p_raw and power is None:
                    power = round(int(p_raw) / 1_000_000.0, 1)
                pl_raw = _read_text(hm / "power1_cap")
                if pl_raw and power_limit is None:
                    power_limit = round(int(pl_raw) / 1_000_000.0, 1)
        idx = int(card.name.replace("card", "")) if card.name.replace("card", "").isdigit() else len(rows)
        rows.append({
            "index": idx,
            "name": product,
            "vendor": "amd" if vendor_id == "0x1002" else _guess_vendor(product),
            "util": util,
            "mem_used": mem_used,
            "mem_total": mem_total,
            "mem_free": round(max(0.0, mem_total - mem_used), 1),
            "power": power,
            "power_limit": power_limit,
            "temp": temp,
            "fan": None,
            "source": "amdgpu-sysfs",
        })
    return rows


def _merge_windows_rows(nv_rows: list[dict], win_rows: list[dict]) -> list[dict]:
    """Combine nvidia-smi rows with non-NVIDIA Windows WDDM adapters without duplicates."""
    merged: list[dict] = list(nv_rows)
    nv_names = {r["name"].lower() for r in nv_rows}
    next_idx = max((r["index"] for r in nv_rows), default=-1) + 1
    for row in win_rows:
        if row["name"].lower() in nv_names:
            continue
        if row.get("vendor") == "nvidia" and nv_rows:
            continue
        item = dict(row)
        item["index"] = next_idx
        next_idx += 1
        merged.append(item)
    return merged


def query_once(match: str = "", timeout: float = 12.0, include_all: bool = False) -> list[dict]:
    """Query available GPUs across NVIDIA and AMD/Intel."""
    if os.name == "nt":
        nv_rows = _query_nvidia(timeout=min(timeout, 5.0))
        if not include_all and match and any(match.lower() in r["name"].lower() for r in nv_rows):
            return nv_rows
        if not include_all and nv_rows and not match:
            return nv_rows
        try:
            win_rows = _query_windows(timeout=timeout)
        except Exception:
            win_rows = []
        return _merge_windows_rows(nv_rows, win_rows)

    nv_rows = _query_nvidia(timeout=min(timeout, 5.0))
    sysfs_rows = query_linux_sysfs()
    return nv_rows + sysfs_rows


def _best_fitting_preset_now(mem_free: float | None, preferred: str, vision: bool = False) -> str | None:
    """Return the highest-tier Gemma 4 preset that fits in current free VRAM right now, or None."""
    if mem_free is None:
        return preferred
    fallbacks = (
        "artemis-v1.2-q5ks-32g",
        "gemma4-31b-q4xl-32g",
        "gemma4-31b-qat-24g",
        "gemma4-26b-a4b-q4xl-24g",
        "gemma4-12b-q8-16g",
        "gemma4-12b-q4xl-12g",
        "gemma4-e4b-q8-12g",
    )
    order = [preferred] + [p for p in fallbacks if p != preferred]
    for candidate in order:
        if fit_context(mem_free, candidate, vision=vision) is not None:
            return candidate
    return None


def annotate_gpus(
    rows: list[dict],
    requested_backend: str = "auto",
    vision: bool = False,
    library: LocalLibrary | None = None,
) -> list[dict]:
    """Annotate every detected GPU with discreteness, VRAM eligibility, backend, preset, and live fit."""
    out: list[dict] = []
    for raw in rows:
        if is_virtual(raw):
            continue
        row = dict(raw)
        mem_total = row.get("mem_total") or 0.0
        mem_free = row.get("mem_free")
        disc = is_discrete(row)
        supported = mem_total >= MIN_SUPPORTED_GPU_MIB
        backend = resolve_backend(requested_backend, row)
        rec_preset = recommended_preset(mem_total if mem_total > 0 else None, card=row, library=library)
        free_preset = _best_fitting_preset_now(mem_free, rec_preset, vision=vision) if supported else None
        fits_now = bool(supported and free_preset is not None)
        if not disc:
            role = "integrated"
        elif not supported:
            role = "too_small"
        elif fits_now:
            role = "eligible"
        else:
            role = "busy"
        row.update({
            "short_name": short_name(row),
            "discrete": disc,
            "supported": supported,
            "backend": backend,
            "recommended_preset": rec_preset,
            "free_fit_preset": free_preset,
            "fits_now": fits_now,
            "role": role,
            "selected": False,
        })
        out.append(row)
    return out


def select_relevant_gpu(
    rows: list[dict],
    match: str = "",
    requested_backend: str = "auto",
    vision: bool = False,
    library: LocalLibrary | None = None,
) -> dict:
    """Determine which detected GPU is relevant for Gemma 4 at startup."""
    annotated = annotate_gpus(rows, requested_backend=requested_backend, vision=vision, library=library)
    if not annotated:
        fallback_backend = "vulkan" if requested_backend == "auto" else requested_backend
        return {
            "card": None,
            "all_gpus": [],
            "auto": not bool(match),
            "backend": fallback_backend,
            "recommended_preset": "gemma4-31b-q4xl-32g",
            "alternate_free_gpu": None,
            "reason": f"No GPU detected (filter: '{match}')" if match else "No GPU detected",
        }

    chosen: dict | None = None
    auto = True
    reason = ""
    alt_free: dict | None = None

    if match:
        low = match.lower()
        for row in annotated:
            if low in row["name"].lower() or low == str(row["index"]):
                chosen = row
                auto = False
                gib = (row.get("mem_total") or 0) / 1024.0
                reason = f"Pinned by user: {row['short_name']} ({gib:.1f} GiB, {row['backend']})"
                break

    if chosen is None:
        capable_free = [r for r in annotated if r["discrete"] and r["supported"] and r["fits_now"]]
        capable_all = [r for r in annotated if r["discrete"] and r["supported"]]
        discrete_all = [r for r in annotated if r["discrete"]]

        def rank_key(r: dict) -> tuple:
            return (r.get("mem_total") or 0.0, r.get("mem_free") or 0.0)

        if capable_all:
            chosen = max(capable_all, key=rank_key)
            total_gib = (chosen.get("mem_total") or 0) / 1024.0
            free_gib = (chosen.get("mem_free") or 0) / 1024.0
            preset_pick = chosen["recommended_preset"]
            other_free = [r for r in capable_free if r is not chosen]
            alt_free = max(other_free, key=rank_key) if other_free else None

            if chosen["fits_now"]:
                skipped = []
                for r in annotated:
                    if r is chosen:
                        continue
                    if not r["discrete"]:
                        tag = "integrated"
                    elif r["supported"]:
                        tag = "smaller"
                    else:
                        tag = f"{(r.get('mem_total') or 0) / 1024.0:.0f} GiB"
                    skipped.append(f"{r['short_name']} ({tag})")
                skip_text = f"; skipped {', '.join(skipped)}" if skipped else ""
                reason = (
                    f"Auto-selected {chosen['short_name']} ({total_gib:.1f} GiB, {chosen['backend']}, "
                    f"{free_gib:.1f} GiB free -> {preset_pick}){skip_text}"
                )
            elif alt_free is not None:
                alt_free_gib = (alt_free.get("mem_free") or 0) / 1024.0
                reason = (
                    f"Primary GPU {chosen['short_name']} ({total_gib:.1f} GiB, {chosen['backend']}) "
                    f"currently has {free_gib:.1f} GiB free; free VRAM to run on it or switch to "
                    f"{alt_free['short_name']} ({alt_free_gib:.1f} GiB free)"
                )
            else:
                reason = (
                    f"Selected primary GPU {chosen['short_name']} ({total_gib:.1f} GiB, {chosen['backend']}), "
                    f"currently {free_gib:.1f} GiB VRAM free"
                )
        else:
            pool = discrete_all if discrete_all else annotated
            chosen = max(pool, key=rank_key)
            total_gib = (chosen.get("mem_total") or 0) / 1024.0
            reason = (
                f"Detected {chosen['short_name']} ({total_gib:.1f} GiB, {chosen['backend']}) -- "
                f"below the ~7.5 GiB VRAM minimum for full GPU offload"
            )

    chosen["selected"] = True
    chosen["role"] = "primary"
    chosen_preset = chosen["recommended_preset"]
    return {
        "card": chosen,
        "all_gpus": annotated,
        "auto": auto,
        "backend": chosen["backend"],
        "recommended_preset": chosen_preset,
        "alternate_free_gpu": (
            {"name": alt_free["name"], "short_name": alt_free["short_name"], "mem_free": alt_free.get("mem_free")}
            if alt_free is not None
            else None
        ),
        "reason": reason,
    }


def pick(rows: list[dict], match: str = "") -> dict | None:
    return select_relevant_gpu(rows, match=match)["card"]


def gpu_processes(timeout: float = 15.0, max_mib: float = 0.0) -> list[dict]:
    """Dedicated GPU VRAM per Windows process (all adapters)."""
    if os.name != "nt":
        return []
    try:
        result = subprocess.run(
            ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", _PROCESS_QUERY],
            capture_output=True, text=True, timeout=timeout, creationflags=NO_WINDOW,
        )
        rows = json.loads(result.stdout.strip() or "[]")
    except (OSError, subprocess.TimeoutExpired, ValueError):
        return []
    if isinstance(rows, dict):
        rows = [rows]
    best: dict[int, dict] = {}
    for row in rows:
        if not isinstance(row, dict) or not row.get("mib") or row.get("name") in ("dwm", "csrss"):
            continue
        if max_mib and row["mib"] > max_mib:
            continue
        if row["pid"] not in best or row["mib"] > best[row["pid"]]["mib"]:
            best[row["pid"]] = row
    return sorted(best.values(), key=lambda r: -r["mib"])


class GpuMonitor:
    """Startup GPU discovery plus lightweight background poller for the relevant GPU."""

    def __init__(
        self,
        match: str = "",
        interval: float = 1.5,
        requested_backend: str = "auto",
        vision: bool = False,
        library_provider=None,
    ) -> None:
        self.match = match
        self.interval = interval
        self.requested_backend = requested_backend
        self.vision = vision
        self._library_provider = library_provider
        self.latest: dict | None = None
        self.all_gpus: list[dict] = []
        self.selection: dict | None = None
        self.error: str | None = None
        self._active_name: str = ""
        self._poll_count = 0
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="gpu-monitor", daemon=True)

    def _lib(self) -> LocalLibrary | None:
        return self._library_provider() if self._library_provider else None

    def discover_now(self, timeout: float = 8.0) -> dict:
        """Synchronously discover all GPUs and select the relevant one."""
        try:
            rows = query_once(self.match, timeout=timeout, include_all=True)
            sel = select_relevant_gpu(
                rows,
                match=self.match,
                requested_backend=self.requested_backend,
                vision=self.vision,
                library=self._lib(),
            )
            card = sel["card"]
            if card is not None:
                card["t"] = round(time.time(), 3)
            with self._lock:
                self.all_gpus = sel["all_gpus"]
                self.selection = sel
                self.latest = card
                self._active_name = card["name"] if card else ""
                self.error = None if card is not None else sel["reason"]
            return sel
        except Exception as exc:
            with self._lock:
                self.error = f"GPU query failed: {exc}"
            return select_relevant_gpu(
                [],
                match=self.match,
                requested_backend=self.requested_backend,
                vision=self.vision,
                library=self._lib(),
            )

    def set_match(self, match: str) -> dict:
        with self._lock:
            self.match = match
            self._active_name = ""
        return self.discover_now()

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()

    def _run(self) -> None:
        while not self._stop.is_set():
            started = time.time()
            try:
                with self._lock:
                    cur = self.latest
                    match = self.match
                    active_name = self._active_name
                if not active_name:
                    self.discover_now(timeout=8.0)
                else:
                    full_scan = (self._poll_count % 20 == 0) or (cur is None) or (cur.get("vendor") != "nvidia")
                    rows = query_once(match or active_name, timeout=8.0, include_all=full_scan)
                    if not full_scan and self.all_gpus:
                        nv_by_idx = {r["index"]: r for r in rows if r.get("vendor") == "nvidia"}
                        rows = [nv_by_idx.get(g["index"], g) if g.get("vendor") == "nvidia" else g for g in self.all_gpus]
                    annotated = annotate_gpus(
                        rows,
                        requested_backend=self.requested_backend,
                        vision=self.vision,
                        library=self._lib(),
                    )
                    card = next((r for r in annotated if r["name"].lower() == active_name.lower()), None)
                    if card is None and annotated:
                        card = select_relevant_gpu(
                            rows,
                            match=match,
                            requested_backend=self.requested_backend,
                            vision=self.vision,
                            library=self._lib(),
                        )["card"]
                    if card is not None:
                        card["selected"] = True
                        card["role"] = "primary"
                        card["t"] = round(time.time(), 3)
                        with self._lock:
                            self.all_gpus = annotated
                            self.latest = card
                            self._active_name = card["name"]
                            self.error = None
                    else:
                        with self._lock:
                            self.error = f"GPU '{active_name}' not found"
            except Exception as exc:
                with self._lock:
                    self.error = f"GPU query failed: {exc}"
            self._poll_count += 1
            wait = max(0.2, self.interval - (time.time() - started))
            self._stop.wait(wait)
