"""Idempotent downloader, local GGUF resolver, and provisioner for llama.cpp b12910 and Gemma 4 models.

Standard library only:
- Resumable HTTP Range downloads with byte-size verification and provenance logging
- Reuse of existing local GGUF files in the configured scan_dirs (e.g. D:\\models), used in place
- Reuse of Inkling Station's patched llama.cpp b12910 NVFP4-KV CUDA 13.5 binary when present
- Curated Gemma 4 presets and any local Gemma 4 GGUF (`local:<slug>-<hash>`)
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import stat
import subprocess
import tarfile
import threading
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path
from typing import Callable

from . import __version__
from .config import (
    ARTIFACTS,
    LLAMA_CPP_LINUX_CUDA_ASSET,
    LLAMA_CPP_LINUX_CUDART_ASSET,
    LLAMA_CPP_LINUX_VULKAN_ASSET,
    ENGINE_SHA256,
    LLAMA_CPP_TAG,
    LLAMA_CPP_WIN_CUDA_ASSET,
    LLAMA_CPP_WIN_CUDA_NVFP4_ASSET,
    LLAMA_CPP_WIN_CUDA_NVFP4_COMMIT,
    LLAMA_CPP_WIN_CUDA_NVFP4_URL,
    LLAMA_CPP_WIN_CUDART_ASSET,
    LLAMA_CPP_WIN_VULKAN_ASSET,
    PRESETS,
    Config,
    _pretty_local_title,
    artifact_filenames,
    auto_spec_for,
    data_dir,
    geometry_for_preset,
    required_artifacts,
)
from . import gguf_meta
from .gguf_meta import LocalLibrary, inspect_gguf, local_model_id

USER_AGENT = f"gemma-station/{__version__}"
CHUNK_SIZE = 1024 * 1024  # 1 MiB


class DownloadCancelled(Exception):
    """Raised when the user cancels setup mid-download."""


def hf_resolve_url(repo: str, rev: str, remote_path: str) -> str:
    return f"https://huggingface.co/{repo}/resolve/{rev}/{remote_path}?download=true"


def llama_release_assets(backend: str, tag: str = LLAMA_CPP_TAG, *, prefer_nvfp4_kv: bool = True) -> list[tuple[str, str]]:
    """Return [(url, asset_name), ...] for the selected backend and OS."""
    base = f"https://github.com/ggml-org/llama.cpp/releases/download/{tag}"
    if backend == "cuda":
        if os.name == "nt" and prefer_nvfp4_kv and tag == LLAMA_CPP_TAG:
            return [(LLAMA_CPP_WIN_CUDA_NVFP4_URL, LLAMA_CPP_WIN_CUDA_NVFP4_ASSET)]
        assets = (
            [LLAMA_CPP_WIN_CUDA_ASSET, LLAMA_CPP_WIN_CUDART_ASSET]
            if os.name == "nt"
            else [LLAMA_CPP_LINUX_CUDA_ASSET, LLAMA_CPP_LINUX_CUDART_ASSET]
        )
    else:
        assets = [LLAMA_CPP_WIN_VULKAN_ASSET if os.name == "nt" else LLAMA_CPP_LINUX_VULKAN_ASSET]
    return [(f"{base}/{name}", name) for name in assets]


def backend_bin_dir(config: Config, backend: str) -> Path:
    if backend == "rocm":
        return config.resolved_bin_dir() / "rocm-gfx1030"
    return config.resolved_bin_dir() / f"{LLAMA_CPP_TAG}-{backend}"


def _sibling_station_bin_dirs(backend: str) -> list[Path]:
    """Check sibling InklingStation / QwenStation bin folders to avoid re-downloading the identical b12910 binary."""
    sub = "rocm-gfx1030" if backend == "rocm" else f"{LLAMA_CPP_TAG}-{backend}"
    if os.name == "nt":
        base = Path(os.environ.get("LOCALAPPDATA") or str(Path.home()))
        return [base / "InklingStation" / "bin" / sub]
    base = Path(os.environ.get("XDG_DATA_HOME") or str(Path.home() / ".local" / "share"))
    return [base / "inkling-station" / "bin" / sub]


def _cuda_runtime_present(server_path: Path) -> bool:
    """Verify bundled cudart/cublas libraries sit alongside llama-server for CUDA builds."""
    folder = server_path.parent
    patterns = ("cudart64_*.dll", "cublas64_*.dll") if os.name == "nt" else ("libcudart.so*", "libcublas.so*")
    return any(list(folder.glob(pat)) for pat in patterns)


_version_cache: dict[tuple[str, int, int], str] = {}


def llama_server_version(server: Path) -> str:
    """The version line of `llama-server --version`, cached per file; '' when it cannot be read."""
    try:
        info = server.stat()
    except OSError:
        return ""
    key = (str(server), info.st_size, info.st_mtime_ns)
    if key not in _version_cache:
        text = ""
        try:
            result = subprocess.run(
                [str(server), "--version"], capture_output=True, text=True, timeout=15,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            for line in ((result.stderr or "") + "\n" + (result.stdout or "")).splitlines():
                if line.lower().startswith("version:"):
                    text = line.split(":", 1)[1].strip()
                    break
        except (OSError, subprocess.SubprocessError):
            text = ""
        _version_cache[key] = text
    return _version_cache[key]


def is_pinned_engine(server: Path, backend: str) -> bool:
    """True when a sibling station's engine is the build this station was tested with.

    Only the Windows CUDA bundle is a custom build, so only it is checked. A sibling folder with the
    same name can hold a different build (a newer release, or a local dev build that only runs on
    some GPUs); Gemma Station then downloads its own copy instead of borrowing that one.
    """
    if backend != "cuda" or os.name != "nt":
        return True
    return LLAMA_CPP_WIN_CUDA_NVFP4_COMMIT in llama_server_version(server)


def find_llama_server(config: Config, backend: str = "vulkan") -> Path | None:
    """Locate llama-server: 1) explicit path, 2) GemmaStation/bin, 3) matching sibling InklingStation/bin, 4) PATH."""
    exe = "llama-server.exe" if os.name == "nt" else "llama-server"
    if config.llama_server_bin:
        p = Path(config.llama_server_bin)
        return p if p.is_file() else None

    own = backend_bin_dir(config, backend)
    for folder in [own, *_sibling_station_bin_dirs(backend)]:
        if not folder.is_dir():
            continue
        for candidate in [folder / exe, *folder.rglob(exe)]:
            if candidate.is_file():
                if backend == "cuda" and not _cuda_runtime_present(candidate):
                    continue
                if folder != own and not is_pinned_engine(candidate, backend):
                    continue
                return candidate

    on_path = shutil.which(exe)
    return Path(on_path) if on_path else None


def find_local_meta(preset_id: str, library: LocalLibrary | None) -> dict | None:
    """Return inspected GGUF metadata for a `local:<slug>-<hash>` preset ID."""
    if not library or not preset_id.startswith("local:"):
        return None
    for meta in library.targets:
        if local_model_id(meta["path"]) == preset_id:
            return meta
    return None


# Width of the model's hidden state -> the published MTP heads for it (regular, QAT).
_MTP_HEAD_BY_WIDTH: dict[int, tuple[str, str]] = {
    5376: ("mtp_31b_q8", "mtp_31b_qat_q8"),
    2816: ("mtp_26b_q8", "mtp_26b_qat_q8"),
    3840: ("mtp_12b_q8", "mtp_12b_qat_q8"),
    2560: ("mtp_e4b_q8", "mtp_e4b_qat_q8"),
}


def suggested_drafter_key(embedding_length: int, qat: bool = False) -> str | None:
    """The catalog MTP head that fits a local model of this width, or None when there is none."""
    pair = _MTP_HEAD_BY_WIDTH.get(int(embedding_length or 0))
    if not pair:
        return None
    key = pair[1] if qat else pair[0]
    return key if key in ARTIFACTS else None


def locate_artifact_path(
    config: Config,
    key: str,
    library: LocalLibrary | None = None,
) -> Path | None:
    """Locate a curated artifact in models_dir or any scanned local directory (exact byte match)."""
    art = ARTIFACTS[key]
    local_in_models = config.resolved_models_dir() / art["local"]
    if local_in_models.is_file() and local_in_models.stat().st_size == art["bytes"]:
        return local_in_models
    if library is not None:
        for name in artifact_filenames(art):
            hit = library.find_file_match(name, art["bytes"])
            if hit is not None:
                return hit
    return None


def needed_artifacts(config: Config, preset_name: str, resolved: dict) -> list[str]:
    """Catalog files this start loads, by the drafter choice `resolve_model_paths` made for it."""
    preset = PRESETS.get(preset_name)
    keys = [preset["target"]] if preset else []
    drafter_key = resolved.get("drafter_key")
    if config.spec_enabled and drafter_key in ARTIFACTS and "draft-" in (resolved.get("spec_type") or ""):
        keys.append(drafter_key)
    if preset and config.vision and preset.get("mmproj"):
        keys.append(preset["mmproj"])
    return keys


def preset_download_bytes(
    preset_name: str,
    vision: bool = False,
    spec_enabled: bool = True,
    drafter_override: str = "",
    spec_mode: str = "auto",
) -> int:
    return sum(
        ARTIFACTS[k]["bytes"]
        for k in required_artifacts(
            preset_name,
            vision=vision,
            spec_enabled=spec_enabled,
            drafter_override=drafter_override,
            spec_mode=spec_mode,
        )
    )


def resolve_model_paths(
    config: Config,
    preset_id: str | None = None,
    library: LocalLibrary | None = None,
) -> dict:
    """Resolve target, drafter and mmproj paths, geometry, and the effective spec_type for a curated or local model."""
    pid = preset_id or config.preset
    lib = library if library is not None else config.scan_library()
    is_local = pid not in PRESETS

    target_path: Path | None = None
    target_meta: dict | None = None
    drafter_path: Path | None = None
    drafter_meta: dict | None = None
    drafter_key: str | None = None
    mmproj_path: Path | None = None
    mmproj_meta: dict | None = None
    mmproj_key: str | None = None
    mmproj_auto = False  # the projector was paired because it lies next to the model
    drafter_warning: str | None = None
    rejected: list[str] = []  # files left out because they failed the checksum of the catalog file they claim to be

    def paired_projector(target: Path) -> dict | None:
        found = lib.find_mmproj_for(target)
        if found is None and config.vision:
            bad = lib.find_mmproj_for(target, include_rejected=True)
            if bad:
                rejected.append(
                    f"The vision projector {bad['filename']} has the name and size of a catalog file but not its "
                    "SHA-256 checksum, so it is not loaded."
                )
        return found

    if not is_local:
        preset = PRESETS[pid]
        geom = geometry_for_preset(pid)
        target_path = locate_artifact_path(config, preset["target"], lib)
        if target_path is not None:
            target_meta = inspect_gguf(target_path)
            if target_meta:
                geom = geometry_for_preset(pid, local_meta=target_meta)
        title = preset["title"]
        short = preset.get("short") or title.split(" · ")[0]
        variant = preset["variant"]
        default_spec = preset.get("spec_type", "ngram-mod")
        default_drafter_key = preset.get("drafter")
        mmproj_key = preset.get("mmproj")
        if mmproj_key:
            mmproj_path = locate_artifact_path(config, mmproj_key, lib)
            if mmproj_path:
                mmproj_meta = inspect_gguf(mmproj_path)
        if mmproj_path is None and target_path is not None:
            mm = paired_projector(target_path)
            if mm:
                mmproj_path = Path(mm["path"])
                mmproj_meta = mm
                mmproj_auto = True
    else:
        target_meta = find_local_meta(pid, lib)
        geom = geometry_for_preset(pid, local_meta=target_meta)
        if target_meta:
            target_path = Path(target_meta["path"])
            title, short = _pretty_local_title(target_meta)
            variant = title
            mm = paired_projector(target_path)
            if mm:
                mmproj_path = Path(mm["path"])
                mmproj_meta = mm
                mmproj_auto = True
        else:
            title, short, variant = pid, pid, pid
        default_spec = "ngram-mod"
        default_drafter_key = None

    # Resolve drafter (respecting spec_enabled, spec_mode, and drafter_override)
    override = (config.drafter_override or "").strip()
    spec_mode = (config.spec_mode or "auto").strip()
    effective_spec = "none"

    drafter_opportunistic = False
    drafter_hint: str | None = None
    if config.spec_enabled and spec_mode != "none":
        if override == "none" or spec_mode == "ngram-mod":
            effective_spec = "ngram-mod"
        elif override:
            if override in ARTIFACTS and ARTIFACTS[override].get("role") == "drafter":
                picked_art = ARTIFACTS[override]
                width = int(picked_art.get("width") or 0)
                if width and geom.embedding_length and width != geom.embedding_length:
                    drafter_warning = (
                        f"Drafter {Path(picked_art['local']).name} is made for a model of width {width}, "
                        f"but {short} has {geom.embedding_length}; falling back to ngram-mod."
                    )
                    base_spec = "ngram-mod"
                else:
                    drafter_key = override
                    drafter_path = locate_artifact_path(config, override, lib)
                    if drafter_path:
                        drafter_meta = inspect_gguf(drafter_path)
                    base_spec = picked_art.get("spec_type", "draft-mtp")
            else:
                p = Path(override)
                if p.is_file():
                    meta = inspect_gguf(p)
                    if meta and meta.get("role") in ("drafter_mtp", "drafter_dflash"):
                        out_dim = int(meta.get("embedding_length_out") or 0)
                        if out_dim and out_dim != geom.embedding_length:
                            drafter_warning = (
                                f"Drafter {p.name} expects embedding_length={out_dim}, "
                                f"but {short} has {geom.embedding_length}; falling back to ngram-mod."
                            )
                            base_spec = "ngram-mod"
                        else:
                            drafter_path = p
                            drafter_meta = meta
                            base_spec = meta.get("spec_type", "draft-mtp")
                    else:
                        drafter_warning = f"Drafter override '{p.name}' is not a valid Gemma 4 MTP/DFlash GGUF."
                        base_spec = "ngram-mod"
                else:
                    drafter_warning = f"Drafter override file not found: {override}"
                    base_spec = "ngram-mod"
            if drafter_path is not None:
                if spec_mode in ("draft-mtp", "ngram-mod,draft-mtp", "draft-dflash"):
                    effective_spec = spec_mode
                else:
                    effective_spec = auto_spec_for(base_spec)
            else:
                effective_spec = "ngram-mod" if drafter_key is None else auto_spec_for(base_spec)
        else:
            # Auto drafter selection
            if not is_local and default_drafter_key:
                drafter_key = default_drafter_key
                drafter_path = locate_artifact_path(config, default_drafter_key, lib)
                if drafter_path:
                    drafter_meta = inspect_gguf(drafter_path)
                effective_spec = spec_mode if spec_mode != "auto" else default_spec
            else:
                # Pair a compatible Gemma 4 MTP drafter that is already on disk
                # (same embedding_length_out; nothing extra to download).
                t_name = target_meta["filename"] if target_meta else (target_path.name if target_path else short)
                target_qat = bool(target_meta.get("qat")) if target_meta else ("qat" in t_name.lower())
                on_disk = [
                    d for d in lib.compatible_drafters(geom.embedding_length, t_name, qat=target_qat, include_rejected=True)
                    if d.get("spec_type") == "draft-mtp"
                ]
                compat = [d for d in on_disk if not known_bad(d["path"])]
                rejected.extend(
                    f"The MTP head {d['filename']} has the name and size of a catalog file but not its SHA-256 "
                    f"checksum, so it is not paired with {short}. Delete it and pick the head under "
                    "Settings -> Gemma 4 tuning -> Drafter to download a verified copy."
                    for d in on_disk if d not in compat
                )
                picked = compat[0] if compat else None
                if picked is not None:
                    drafter_path = Path(picked["path"])
                    drafter_meta = picked
                    drafter_opportunistic = True
                    base_spec = picked.get("spec_type", "draft-mtp")
                    effective_spec = (
                        spec_mode if spec_mode in ("draft-mtp", "ngram-mod,draft-mtp", "draft-dflash")
                        else auto_spec_for(base_spec)
                    )
                    if bool(picked.get("qat")) != target_qat:
                        kind = "a QAT model" if target_qat else "not a QAT model"
                        head = "the regular MTP head" if target_qat else "an MTP head made for QAT weights"
                        drafter_warning = (
                            f"{short} is {kind}, but the only matching drafter on disk is {head}. It will draft "
                            f"poorly. Pick the matching {geom.family} head under Settings -> Gemma 4 tuning."
                        )
                else:
                    effective_spec = spec_mode if spec_mode == "ngram-mod" else default_spec
                    if is_local and spec_mode == "auto":
                        drafter_hint = suggested_drafter_key(geom.embedding_length, target_qat)

        # Guard: if user picked draft-mtp/draft-dflash mode with no drafter available, fall back to ngram-mod
        if ("draft-" in effective_spec) and drafter_path is None and drafter_key is None:
            effective_spec = "ngram-mod"
            if not drafter_warning:
                drafter_warning = (
                    f"Speculative mode '{spec_mode}' requires an MTP/DFlash drafter; "
                    f"select a compatible {geom.family} drafter in Settings -> Gemma 4 tuning (using ngram-mod for now)."
                )

    resolved = {
        "preset_id": pid,
        "is_local": is_local,
        "title": title,
        "short": short,
        "variant": variant,
        "geometry": geom,
        "target_path": target_path,
        "target_meta": target_meta,
        "drafter_path": drafter_path,
        "drafter_meta": drafter_meta,
        "drafter_key": drafter_key,
        "drafter_opportunistic": drafter_opportunistic,
        "spec_type": effective_spec,
        "mmproj_path": mmproj_path,
        "mmproj_meta": mmproj_meta,
        "mmproj_key": mmproj_key,
        "mmproj_auto": mmproj_auto,
        "rejected": rejected,
        "drafter_warning": drafter_warning,
        "drafter_hint": drafter_hint,
    }
    # Files of this start that still have to be compared with a pinned checksum. The start does that; until
    # then a plan made from these files can change. (Names only; nothing is hashed here.)
    resolved["unchecked"] = [path.name for path in unchecked_files(config, pid, resolved, lib)]
    return resolved


def _loaded_roles(config: Config, resolved: dict) -> dict[str, bool]:
    """Which of the resolved files a start loads."""
    return {
        "target": True,
        "drafter": bool(config.spec_enabled and "draft-" in (resolved.get("spec_type") or "")),
        "mmproj": bool(config.vision),
    }


def unchecked_files(config: Config, preset_name: str, resolved: dict, library: LocalLibrary | None = None) -> list[Path]:
    """Files a start loads that have a pinned checksum to match and no remembered result yet. Hashes nothing."""
    pending: list[Path] = []
    seen: set[str] = set()

    def look(path: Path | None, key: str | None) -> None:
        expected = ARTIFACTS[key].get("sha256") if key else None
        if path is None or str(path.resolve()).lower() in seen:
            return
        seen.add(str(path.resolve()).lower())
        if expected and checksum_state(path, expected) is None:
            pending.append(path)

    for key in needed_artifacts(config, preset_name, resolved):
        look(locate_artifact_path(config, key, library), key)
    loads = _loaded_roles(config, resolved)
    for role in ("target", "drafter", "mmproj"):
        raw = resolved.get(f"{role}_path") if loads[role] else None
        if raw is not None:
            look(Path(raw), claimed_artifact(raw))
    return pending


def check_installation(
    config: Config,
    preset_name: str | None = None,
    backend: str = "vulkan",
    library: LocalLibrary | None = None,
) -> dict:
    """Check engine binary and model files (reusing scanned local GGUFs automatically)."""
    pid = preset_name or config.preset
    lib = library if library is not None else config.scan_library()
    server = find_llama_server(config, backend=backend)
    models_dir = config.resolved_models_dir()

    if pid not in PRESETS:
        resolved = resolve_model_paths(config, pid, library=lib)
        tp = resolved["target_path"]
        exists = tp is not None and tp.is_file()
        files = []
        missing: list[str] = []
        if tp is not None and exists:
            sz = tp.stat().st_size
            files.append({
                "key": pid,
                "role": "target",
                "path": str(tp),
                "expected_bytes": sz,
                "actual_bytes": sz,
                "ok": True,
            })
        else:
            missing.append(pid)
            files.append({
                "key": pid,
                "role": "target",
                "path": str(tp) if tp else "",
                "expected_bytes": 0,
                "actual_bytes": 0,
                "ok": False,
            })
        for key in needed_artifacts(config, pid, resolved):
            if locate_artifact_path(config, key, lib) is None:
                missing.append(key)
                files.append({
                    "key": key,
                    "role": "drafter",
                    "path": str(models_dir / ARTIFACTS[key]["local"]),
                    "expected_bytes": ARTIFACTS[key]["bytes"],
                    "actual_bytes": 0,
                    "ok": False,
                })
        if resolved["drafter_path"] is not None and resolved["drafter_path"].is_file():
            dsz = resolved["drafter_path"].stat().st_size
            files.append({
                "key": resolved["drafter_key"] or "local_drafter",
                "role": "drafter",
                "path": str(resolved["drafter_path"]),
                "expected_bytes": dsz,
                "actual_bytes": dsz,
                "ok": True,
            })
        return {
            "preset": pid,
            "is_local": True,
            "backend": backend,
            "llama_server": str(server) if server else None,
            "llama_server_ok": server is not None,
            "models": files,
            "missing_models": missing,
            "ready": (server is not None) and not missing,
        }

    files = []
    missing_models: list[str] = []
    req_keys = needed_artifacts(config, pid, resolve_model_paths(config, pid, library=lib))
    for key in req_keys:
        art = ARTIFACTS[key]
        found = locate_artifact_path(config, key, lib)
        actual = found.stat().st_size if found is not None else 0
        ok = found is not None and actual == art["bytes"]
        if not ok:
            missing_models.append(key)
        files.append({
            "key": key,
            "role": art["role"],
            "path": str(found) if found is not None else str(models_dir / art["local"]),
            "expected_bytes": art["bytes"],
            "actual_bytes": actual,
            "ok": ok,
        })
    return {
        "preset": pid,
        "is_local": False,
        "backend": backend,
        "llama_server": str(server) if server else None,
        "llama_server_ok": server is not None,
        "models": files,
        "missing_models": missing_models,
        "ready": (server is not None) and not missing_models,
    }


def _stream_to_part(
    url: str,
    part: Path,
    existing: int,
    expected_bytes: int | None,
    progress: Callable[[str], None] | None,
    on_bytes: Callable[[int, int], None] | None,
    cancel_event: threading.Event | None,
    name: str,
) -> None:
    """Fetch `url` into the part file, continuing after the `existing` bytes it already holds."""
    headers = {"User-Agent": USER_AGENT}
    if existing > 0:
        headers["Range"] = f"bytes={existing}-"

    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=60) as resp:
        status = getattr(resp, "status", 200)
        if existing > 0 and status != 206:
            existing = 0
        content_len = resp.headers.get("Content-Length")
        total = (existing + int(content_len)) if content_len and content_len.isdigit() else (expected_bytes or 0)
        mode = "ab" if existing > 0 else "wb"
        written = existing
        t0 = time.monotonic()
        last_report = 0.0
        if on_bytes and total:
            on_bytes(written, total)
        with part.open(mode) as out:
            while True:
                if cancel_event and cancel_event.is_set():
                    raise DownloadCancelled("Setup cancelled by user.")
                chunk = resp.read(CHUNK_SIZE)
                if not chunk:
                    break
                out.write(chunk)
                written += len(chunk)
                now = time.monotonic()
                if now - last_report >= 0.4 or (total and written >= total):
                    last_report = now
                    if on_bytes and total:
                        on_bytes(written, total)
                    if progress:
                        elapsed = max(0.1, now - t0)
                        mbps = (written - existing) / elapsed / (1024 * 1024)
                        if total:
                            pct = written / total * 100
                            progress(f"Downloading {name}: {pct:5.1f}% ({written / 1e9:.2f}/{total / 1e9:.2f} GB · {mbps:.1f} MB/s)")
                        else:
                            progress(f"Downloading {name}: {written / 1e6:.1f} MB ({mbps:.1f} MB/s)")


def download_file(
    url: str,
    dest: Path,
    expected_bytes: int | None = None,
    progress: Callable[[str], None] | None = None,
    on_bytes: Callable[[int, int], None] | None = None,
    cancel_event: threading.Event | None = None,
    label: str | None = None,
    expected_sha256: str | None = None,
    reuse: bool = True,
) -> Path:
    """Download a file resumably, check its size and SHA-256, and move it into place.

    A file that is at `dest` when the download is complete is never replaced (`TargetExists`).
    With `reuse`, a file already at `dest` with the expected size is returned as it is; callers that pin a
    checksum check such a file themselves (`_fetch_engine_archive`). Without it the file is always downloaded,
    so what this function returns is a file it has checked itself.

    A part file left by an interrupted run is continued. It can already be complete (the run was cancelled
    while the checksum was computed) or stale; then the server has nothing left to send and answers 416, or
    the checksum does not match. Both cases end in one fresh download instead of an error.
    """
    dest.parent.mkdir(parents=True, exist_ok=True)
    if reuse and dest.is_file() and (expected_bytes is None or dest.stat().st_size == expected_bytes):
        size = dest.stat().st_size
        if on_bytes:
            on_bytes(size, size)
        if progress:
            progress(f"Already present: {dest.name} ({size / 1e9:.2f} GB)")
        return dest

    part = dest.with_name(dest.name + ".part")
    name = label or dest.name
    for attempt in (1, 2):
        existing = part.stat().st_size if part.is_file() else 0
        if expected_bytes is not None and existing > expected_bytes:
            part.unlink(missing_ok=True)
            existing = 0
        resumed = existing > 0
        nothing_left = False
        if not (resumed and existing == expected_bytes):
            try:
                _stream_to_part(url, part, existing, expected_bytes, progress, on_bytes, cancel_event, name)
            except urllib.error.HTTPError as exc:
                if exc.code != 416 or not resumed:
                    raise
                exc.close()
                nothing_left = True  # the part file is as long as the file, or longer
        again = resumed and attempt == 1  # only a part file from an earlier run can be stale

        size = part.stat().st_size if part.is_file() else 0
        if expected_bytes is not None and size != expected_bytes:
            raise RuntimeError(f"{dest.name}: size mismatch ({size} instead of {expected_bytes} bytes)")
        if expected_sha256:
            if progress:
                progress(f"Verifying {name} (SHA-256)")
            actual = file_sha256(part, cancel_event)
            if actual == expected_sha256.lower():
                break
            part.unlink(missing_ok=True)
            if again:
                if progress:
                    progress(f"{name}: the partial download on disk does not match its checksum; downloading it again")
                continue
            raise RuntimeError(
                f"{dest.name}: checksum mismatch (SHA-256 {actual[:16]}... instead of {expected_sha256[:16]}...). "
                "The download was removed; start it again."
            )
        if nothing_left:
            # No checksum tells a complete part file from a wrong one, so it is fetched again.
            part.unlink(missing_ok=True)
            if again:
                continue
            raise RuntimeError(f"{dest.name}: the server refused to continue the download")
        break
    _publish(part, dest)
    if on_bytes:
        final_size = dest.stat().st_size
        on_bytes(final_size, final_size)
    return dest


class TargetExists(RuntimeError):
    """A file is at the destination of a finished download. It is not replaced; the download stays a .part file."""


def _publish(part: Path, dest: Path) -> None:
    """Move a finished download into place. A file that is already there is never replaced."""
    in_the_way = TargetExists(f"{dest} appeared while it was being downloaded. It is not replaced.")
    try:
        if os.name == "nt":
            os.rename(part, dest)  # fails when dest exists
        else:
            os.link(part, dest)  # fails when dest exists (a rename would replace it)
            os.unlink(part)
        return
    except FileExistsError:
        raise in_the_way from None
    except OSError:
        if os.name == "nt":
            raise
    # A file system without hard links (exFAT, some network shares): look, then rename.
    if dest.exists():
        raise in_the_way
    os.rename(part, dest)


def file_sha256(path: Path, cancel_event: threading.Event | None = None) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            if cancel_event and cancel_event.is_set():
                raise DownloadCancelled("Setup cancelled by user.")
            chunk = handle.read(8 * 1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


_TAR_DATA_FILTER = hasattr(tarfile, "data_filter")  # Python 3.10.12+, 3.11.4+, 3.12+


def _safe_tar_members(tf: tarfile.TarFile, target_dir: Path) -> list[tarfile.TarInfo]:
    """The members of an archive that stay inside `target_dir`: files, folders and links that point inside it.

    Python before 3.10.12 and 3.11.4 has no `filter="data"`; this is the same rule for those versions.
    """
    root = os.path.realpath(target_dir)

    def inside(path: str) -> bool:
        return os.path.commonpath([root, os.path.realpath(path)]) == root

    safe = []
    for member in tf.getmembers():
        dest = os.path.join(root, member.name)
        if os.path.isabs(member.name) or not inside(dest):
            raise RuntimeError(f"{member.name}: archive entry points outside the target folder")
        if member.issym() or member.islnk():
            base = root if member.islnk() else os.path.dirname(dest)
            if os.path.isabs(member.linkname) or not inside(os.path.join(base, member.linkname)):
                raise RuntimeError(f"{member.name}: archive link points outside the target folder")
        elif not (member.isfile() or member.isdir()):
            continue  # devices and pipes have no place in an engine archive
        member.mode &= 0o755
        safe.append(member)
    return safe


def _extract_archive(archive: Path, target_dir: Path) -> None:
    target_dir.mkdir(parents=True, exist_ok=True)
    if archive.name.endswith(".zip"):
        with zipfile.ZipFile(archive, "r") as zf:
            zf.extractall(target_dir)
    else:
        with tarfile.open(archive, "r:*") as tf:
            if _TAR_DATA_FILTER:
                tf.extractall(target_dir, filter="data")
            else:
                tf.extractall(target_dir, members=_safe_tar_members(tf, target_dir))


def _flatten_libs_next_to_server(server: Path, root: Path) -> None:
    server_dir = server.parent
    exts = (".dll",) if os.name == "nt" else (".so",)
    for item in root.rglob("*"):
        if not item.is_file() or item.parent == server_dir:
            continue
        if any(ext in item.name for ext in exts):
            dest = server_dir / item.name
            if not dest.exists():
                shutil.copy2(item, dest)


def _set_aside(folder: Path) -> Path | None:
    """Make room for a new folder without deleting anything: what is there gets another name.

    Returns the new name, or None when there was nothing to keep.
    """
    if not folder.exists() and not folder.is_symlink():
        return None
    if folder.is_dir() and not folder.is_symlink() and not any(folder.iterdir()):
        folder.rmdir()
        return None
    for number in range(1, 1000):
        kept = folder.with_name(folder.name + (".old" if number == 1 else f".old-{number}"))
        if not kept.exists() and not kept.is_symlink():
            os.rename(folder, kept)
            return kept
    raise RuntimeError(f"{folder} is in the way and could not be renamed")


def asset_names(assets: list[tuple[str, str]]) -> str:
    return ", ".join(name for _url, name in assets)


def _fetch_engine_archive(url: str, archive: Path, asset: str, progress, on_bytes, cancel_event) -> None:
    """Download one engine archive. It is unpacked only when its SHA-256 matches the pinned one."""
    expected = ENGINE_SHA256.get(asset)
    if expected and archive.is_file() and file_sha256(archive, cancel_event) != expected:
        archive.unlink()  # a leftover from an interrupted or older setup
    download_file(
        url, archive, progress=progress, on_bytes=on_bytes, cancel_event=cancel_event, label=asset,
        expected_sha256=expected,
    )


def install_llama_cpp(
    config: Config,
    backend: str = "vulkan",
    progress: Callable[[str], None] | None = None,
    on_bytes: Callable[[int, int], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> Path:
    """Download and extract the pinned llama.cpp release (CUDA 13.5 + NVFP4 KV, or Vulkan)."""
    existing = find_llama_server(config, backend=backend)
    if existing is not None:
        if progress:
            progress(f"llama-server ({backend}) already present: {existing}")
        return existing
    if backend == "rocm":
        raise RuntimeError("The ROCm build is not downloaded automatically. Point --llama-bin to your ROCm llama-server.")

    assets = llama_release_assets(backend, LLAMA_CPP_TAG)
    bin_dir = config.resolved_bin_dir()
    target_dir = backend_bin_dir(config, backend)
    # Everything is unpacked into a folder next to the final one and moved over when it is complete, so a
    # setup that stops halfway never leaves a half engine where the next start would find it.
    staging = target_dir.with_name(target_dir.name + ".partial")
    exe = "llama-server.exe" if os.name == "nt" else "llama-server"

    def unpack(asset_list: list[tuple[str, str]]) -> None:
        shutil.rmtree(staging, ignore_errors=True)
        for url, asset in asset_list:
            archive = bin_dir / asset
            if progress:
                progress(f"=== Downloading llama.cpp {LLAMA_CPP_TAG} ({asset})")
            _fetch_engine_archive(url, archive, asset, progress, on_bytes, cancel_event)
            if progress:
                progress(f"--- Extracting {asset} to {target_dir}")
            _extract_archive(archive, staging)
            archive.unlink(missing_ok=True)

    try:
        try:
            unpack(assets)
        except DownloadCancelled:
            raise
        except Exception as exc:
            if not (backend == "cuda" and os.name == "nt" and assets and assets[0][1] == LLAMA_CPP_WIN_CUDA_NVFP4_ASSET):
                raise
            if progress:
                progress(f"WARNING: Custom NVFP4-KV CUDA 13.5 bundle unavailable ({exc}); falling back to stock llama.cpp {LLAMA_CPP_TAG} CUDA 13.5.")
            unpack(llama_release_assets(backend, LLAMA_CPP_TAG, prefer_nvfp4_kv=False))

        found = [p for p in [staging / exe, *staging.rglob(exe)] if p.is_file()]
        if not found:
            raise RuntimeError(f"llama-server not found inside {asset_names(assets)} after extraction")
        staged_server = found[0]
        if backend == "cuda":
            _flatten_libs_next_to_server(staged_server, staging)
        if os.name != "nt":
            staged_server.chmod(staged_server.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
        relative = staged_server.relative_to(staging)
        kept = _set_aside(target_dir)  # a leftover without a usable llama-server
        if kept is not None and progress:
            progress(
                f"--- {target_dir.name} held no usable llama-server. Its content was kept as {kept.name}; "
                "delete that folder if you do not need it."
            )
        os.replace(staging, target_dir)
    finally:
        shutil.rmtree(staging, ignore_errors=True)

    server = target_dir / relative
    if progress:
        progress(f"llama-server ({backend}) ready: {server}")
    return server


_verified_lock = threading.Lock()


def _verified_store() -> Path:
    return data_dir() / "verified-files.json"


def _file_stamp(path: Path, sha256: str) -> dict:
    info = path.stat()
    return {"bytes": info.st_size, "mtime_ns": info.st_mtime_ns, "sha256": sha256.lower()}


_CHECKED: dict[str, dict] = {}  # results of this run, for the case that the store cannot be written
_STORE_READ: dict[str, tuple[tuple[int, int], dict]] = {}  # store path -> (its mtime and size, its content)


def _stored_checks() -> dict:
    """The content of the store. The file is parsed again only after it has changed."""
    store = _verified_store()
    try:
        info = store.stat()
        stamp = (info.st_mtime_ns, info.st_size)
        seen = _STORE_READ.get(str(store))
        if seen is None or seen[0] != stamp:
            data = json.loads(store.read_text(encoding="utf-8"))
            seen = (stamp, data if isinstance(data, dict) else {})
            _STORE_READ[str(store)] = seen
        return seen[1]
    except (OSError, ValueError):
        return {}


def checksum_state(path: Path, sha256: str) -> bool | None:
    """What an earlier check of this very file (same path, size and modification time) against this checksum
    found: True, False, or None when it was not checked yet."""
    try:
        name = str(path.resolve())
        stamp = _file_stamp(path, sha256)
        seen = _CHECKED.get(name)
        if not isinstance(seen, dict) or {k: seen.get(k) for k in stamp} != stamp:
            seen = _stored_checks().get(name)
        if not isinstance(seen, dict) or {k: seen.get(k) for k in stamp} != stamp:
            return None
        return seen.get("ok", True) is True
    except (OSError, ValueError, AttributeError):
        return None


def is_verified(path: Path, sha256: str) -> bool:
    return checksum_state(path, sha256) is True


def remember_checksum(path: Path, sha256: str, ok: bool = True) -> None:
    """Remember the result of a check. Writing it down is best effort: without the store the file is hashed
    again in the next run."""
    with _verified_lock:
        name = str(path.resolve())
        entry = dict(_file_stamp(path, sha256), ok=bool(ok))
        _CHECKED[name] = entry
        store = _verified_store()
        try:
            data = json.loads(store.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            data = {}
        if not isinstance(data, dict):
            data = {}
        data[name] = entry
        try:
            store.parent.mkdir(parents=True, exist_ok=True)
            temp = store.with_name(store.name + ".tmp")
            temp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            os.replace(temp, store)
            info = store.stat()
            _STORE_READ[str(store)] = ((info.st_mtime_ns, info.st_size), data)
        except OSError:
            pass


def mark_verified(path: Path, sha256: str) -> None:
    remember_checksum(path, sha256, True)


def claimed_artifact(path: Path | str | None) -> str | None:
    """The catalog file a file on disk claims to be: one with the same name and the same size, else None."""
    if path is None:
        return None
    try:
        name, size = Path(path).name.lower(), Path(path).stat().st_size
    except OSError:
        return None
    for key, art in ARTIFACTS.items():
        if int(art["bytes"]) == size and any(Path(n).name.lower() == name for n in artifact_filenames(art)):
            return key
    return None


def matches_catalog(
    path: Path,
    key: str,
    progress: Callable[[str], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> bool:
    """Whether the file has the pinned SHA-256 of the catalog file `key`. Hashes it once and remembers the
    result for that file until its size or modification time changes."""
    art = ARTIFACTS[key]
    expected = art.get("sha256")
    if not expected:
        return True
    state = checksum_state(path, expected)
    if state is None:
        if progress:
            progress(f"Verifying {path.name} (SHA-256, once per file; {art['bytes'] / 1e9:.1f} GB)")
        state = file_sha256(path, cancel_event) == expected.lower()
        remember_checksum(path, expected, state)
    return state


def known_bad(path: Path | str) -> bool:
    """True for a file that claims to be a catalog file and was found not to match its checksum. No hashing."""
    key = claimed_artifact(path)
    expected = ARTIFACTS[key].get("sha256") if key else None
    return bool(expected) and checksum_state(Path(path), expected) is False


# The library leaves such files out wherever it pairs a head or a projector with a model: in the start, in the
# settings preview and on the model cards.
gguf_meta.rejected_file = lambda path: known_bad(path)


def verify_artifacts(
    config: Config,
    keys: list[str],
    library: LocalLibrary | None = None,
    progress: Callable[[str], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> list[str]:
    """Check the catalog files on disk against their pinned SHA-256. Returns one sentence per file that fails.

    A download is checked when it arrives. A file that was already on disk (an earlier version put it there,
    or it sits in a scanned folder) is found by name and size alone, so it is hashed here before its first
    start. A file that fails is the user's file: it is never loaded and never deleted.
    """
    problems: list[str] = []
    for key in keys:
        art = ARTIFACTS[key]
        path = locate_artifact_path(config, key, library)
        if path is None or matches_catalog(path, key, progress, cancel_event):
            continue
        problems.append(
            f"{path} has the name and size of the catalog file {Path(art['local']).name} but not its SHA-256 "
            "checksum, so Gemma Station does not load it. Move or delete that file and start again; "
            "a verified copy is then downloaded."
        )
    return problems


def verify_own_files(
    config: Config,
    resolved: dict,
    catalog_paths: list[Path],
    progress: Callable[[str], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> list[tuple[str, Path]]:
    """Check the files a start loads that were not picked from the catalog but claim to be catalog files.

    A local model, the MTP head paired with it and its projector are the user's own files and have no pinned
    checksum. One with the name and size of a catalog file is checked against that file's checksum all the
    same. Returns (role, path) for each that does not match; the caller decides what that means.
    """
    seen = {str(Path(p).resolve()).lower() for p in catalog_paths if p is not None}
    loads = _loaded_roles(config, resolved)
    failed: list[tuple[str, Path]] = []
    for role in ("target", "drafter", "mmproj"):
        raw = resolved.get(f"{role}_path") if loads[role] else None
        if raw is None or str(Path(raw).resolve()).lower() in seen:
            continue
        path = Path(raw)
        key = claimed_artifact(path)
        if key and not matches_catalog(path, key, progress, cancel_event):
            failed.append((role, path))
    return failed


def _record_provenance(models_dir: Path, key: str, art: dict, url: str) -> None:
    prov_path = models_dir / "download-provenance.json"
    data: dict = {}
    if prov_path.is_file():
        try:
            data = json.loads(prov_path.read_text(encoding="utf-8"))
        except ValueError:
            data = {}
    data[art["local"]] = {
        "key": key,
        "repo": art["repo"],
        "revision": art["rev"],
        "remote_path": art["remote"],
        "url": url,
        "bytes": art["bytes"],
        "downloaded_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    prov_path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def download_artifact(
    config: Config,
    key: str,
    progress: Callable[[str], None] | None = None,
    on_bytes: Callable[[int, int], None] | None = None,
    cancel_event: threading.Event | None = None,
    library: LocalLibrary | None = None,
) -> Path:
    art = ARTIFACTS[key]
    existing = locate_artifact_path(config, key, library)
    if existing is not None:
        size = existing.stat().st_size
        if on_bytes:
            on_bytes(size, size)
        if progress:
            progress(f"Reusing local file: {existing} ({size / 1e9:.2f} GB)")
        return existing
    models_dir = config.resolved_models_dir()
    models_dir.mkdir(parents=True, exist_ok=True)
    url = hf_resolve_url(art["repo"], art["rev"], art["remote"])
    dest = models_dir / art["local"]

    def in_the_way() -> RuntimeError:
        size = dest.stat().st_size if dest.is_file() else 0
        what = (
            f"another size ({size:,} instead of {art['bytes']:,} bytes)" if size != art["bytes"]
            else "not its SHA-256 checksum"
        )
        return RuntimeError(
            f"{dest} is in the way: it has the name of the catalog file but {what}, so it is another file and "
            "is not replaced. Move or rename it, then start again."
        )

    if dest.exists():
        # Another file with this name (the catalog file was not found above, so its size differs). Gemma
        # Station moves a download into place only when it is complete, so this one is not its own.
        raise in_the_way()
    if progress:
        progress(f"=== Downloading {art['role']}: {art['local']} ({art['bytes'] / 1e9:.2f} GB)")
    try:
        download_file(
            url,
            dest,
            expected_bytes=art["bytes"],
            progress=progress,
            on_bytes=on_bytes,
            cancel_event=cancel_event,
            label=art["local"],
            expected_sha256=art.get("sha256"),
            reuse=False,
        )
    except TargetExists:
        # A file took the place while the download ran (copied in by hand, a second download). It is used only
        # when it is the catalog file; that is decided by hashing it, never by its name and size.
        same = dest.is_file() and dest.stat().st_size == art["bytes"] and matches_catalog(dest, key, progress, cancel_event)
        if not same:
            raise in_the_way() from None
        dest.with_name(dest.name + ".part").unlink(missing_ok=True)  # our copy of the same file
        return dest
    if art.get("sha256"):
        mark_verified(dest, art["sha256"])  # checked while it arrived
    _record_provenance(models_dir, key, art, url)
    return dest


def provision_preset(
    config: Config,
    preset_name: str | None = None,
    backend: str = "vulkan",
    progress: Callable[[str], None] | None = None,
    cancel_event: threading.Event | None = None,
    library: LocalLibrary | None = None,
) -> dict:
    """Install llama.cpp (matching backend) plus any missing GGUF files for the selected preset."""
    pid = preset_name or config.preset
    lib = library if library is not None else config.scan_library()
    install_llama_cpp(config, backend=backend, progress=progress, cancel_event=cancel_event)
    keys = needed_artifacts(config, pid, resolve_model_paths(config, pid, library=lib))
    for key in keys:
        download_artifact(config, key, progress=progress, cancel_event=cancel_event, library=lib)
    problems = verify_artifacts(config, keys, library=lib, progress=progress, cancel_event=cancel_event)
    if problems:
        raise RuntimeError(" ".join(problems))
    return check_installation(config, pid, backend=backend, library=lib)
