"""GitHub Releases updater for Gemma Station (Windows and Linux).

Checks the GemmaStation releases with the Python standard library only, verifies every download
against its matching .sha256 release asset, and starts the downloaded .exe or .AppImage
after the old process exits.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Callable

from . import __version__, installer
from .config import Config, data_dir

LOG = logging.getLogger("gemma-station")
REPO = "mfgAkilae/GemmaStation"
RELEASES_API = f"https://api.github.com/repos/{REPO}/releases?per_page=20"
USER_AGENT = f"GemmaStation/{__version__}"
CHECK_INTERVAL_SECONDS = 6 * 3600
STARTUP_CHECK_DELAY_SECONDS = 8.0
_CHUNK_BYTES = 256 * 1024
_VERSION_RE = re.compile(r"^v?(\d+)\.(\d+)\.(\d+)(?:-([A-Za-z0-9]+)\.(\d+))?$")
_SHA256_RE = re.compile(r"\b([0-9a-fA-F]{64})\b")
_ALLOWED_HOSTS = {
    "github.com",
    "api.github.com",
    "objects.githubusercontent.com",
    "release-assets.githubusercontent.com",
    "github-releases.githubusercontent.com",
}
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
DETACHED_PROCESS = getattr(subprocess, "DETACHED_PROCESS", 0)


def parse_version(text: str) -> tuple[int, int, int, int, int] | None:
    """Parse 0.2.0 or 0.2.0-rc.1 into a sortable tuple where final > prerelease."""
    m = _VERSION_RE.match((text or "").strip())
    if not m:
        return None
    major, minor, patch = int(m.group(1)), int(m.group(2)), int(m.group(3))
    if m.group(4) is not None:
        return (major, minor, patch, 0, int(m.group(5)))
    return (major, minor, patch, 1, 0)


def is_newer(candidate: str, current: str = __version__) -> bool:
    cand = parse_version(candidate)
    cur = parse_version(current)
    if cand is None or cur is None:
        return False
    return cand > cur


def _validate_url(url: str) -> str:
    parsed = urllib.parse.urlsplit(url)
    host = (parsed.hostname or "").lower()
    if parsed.scheme != "https" or not host:
        raise ValueError(f"Refusing non-HTTPS update URL: {url}")
    if host not in _ALLOWED_HOSTS and not host.endswith(".githubusercontent.com"):
        raise ValueError(f"Refusing untrusted update host: {host}")
    return url


def parse_sha256_file(text: str, filename: str = "") -> str:
    fallback = ""
    base = Path(filename).name.lower() if filename else ""
    for line in (text or "").splitlines():
        m = _SHA256_RE.search(line)
        if not m:
            continue
        digest = m.group(1).lower()
        if not fallback:
            fallback = digest
        if base and base in line.lower():
            return digest
    return fallback


def expected_asset_name(version: str, platform_name: str | None = None) -> str:
    plat = platform_name or ("windows" if os.name == "nt" else "linux")
    clean = version.lstrip("v")
    if plat == "windows":
        return f"Gemma-Station-Setup-{clean}.exe"
    return f"Gemma-Station-{clean}-x86_64.AppImage"


def _first_summary_line(body: str) -> str:
    for raw in (body or "").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        line = re.sub(r"[*_`]+", "", line).strip("- ").strip()
        if line:
            return line[:160]
    return ""


def pick_release(
    releases: list[dict],
    current_version: str = __version__,
    platform_name: str | None = None,
) -> dict | None:
    plat = platform_name or ("windows" if os.name == "nt" else "linux")
    best: tuple[tuple[int, int, int, int, int], dict] | None = None
    for rel in releases:
        if not isinstance(rel, dict) or rel.get("draft"):
            continue
        tag = str(rel.get("tag_name") or "").strip()
        parsed = parse_version(tag)
        if parsed is None or not is_newer(tag, current_version):
            continue
        version = tag.lstrip("v")
        wanted = expected_asset_name(version, plat)
        wanted_sha = wanted + ".sha256"
        assets = {str(a.get("name") or ""): a for a in (rel.get("assets") or []) if isinstance(a, dict)}
        binary = assets.get(wanted)
        sha = assets.get(wanted_sha)
        if not binary or not sha:
            continue
        asset_url = str(binary.get("browser_download_url") or "")
        sha_url = str(sha.get("browser_download_url") or "")
        try:
            _validate_url(asset_url)
            _validate_url(sha_url)
        except ValueError:
            continue
        info = {
            "version": version,
            "tag": tag,
            "title": str(rel.get("name") or tag).strip(),
            "url": str(rel.get("html_url") or f"https://github.com/{REPO}/releases/tag/{tag}"),
            "published_at": str(rel.get("published_at") or ""),
            "asset_name": wanted,
            "asset_url": asset_url,
            "asset_size": int(binary.get("size") or 0),
            "sha256_url": sha_url,
            "summary": _first_summary_line(str(rel.get("body") or "")),
        }
        if best is None or parsed > best[0]:
            best = (parsed, info)
    return best[1] if best is not None else None


def can_self_update() -> bool:
    if os.name == "nt":
        return bool(getattr(sys, "frozen", False))
    return installer.installed_app_root() is not None


def updates_dir() -> Path:
    path = data_dir() / "updates"
    path.mkdir(parents=True, exist_ok=True)
    return path


def cleanup_old_updates(folder: Path | None = None) -> None:
    root = folder or (data_dir() / "updates")
    if not root.is_dir():
        return
    try:
        running = Path(sys.executable).resolve()
    except OSError:
        running = None
    for item in root.iterdir():
        if not item.is_file():
            continue
        try:
            if running is not None and item.resolve() == running:
                continue
            item.unlink(missing_ok=True)
        except OSError:
            continue


def _http_open(url: str, headers: dict[str, str] | None = None, timeout: int = 30):
    _validate_url(url)
    hdrs = {"User-Agent": USER_AGENT, **(headers or {})}
    req = urllib.request.Request(url, headers=hdrs)
    return urllib.request.urlopen(req, timeout=timeout)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


_WIN_HANDOFF_PS = r"""
$oldPid = [int]$env:GS_OLD_PID
$newExe = $env:GS_NEW_EXE
$portable = $env:GS_PORTABLE_EXE
$argsJson = $env:GS_ARGS_JSON
$argList = @()
if ($argsJson) {
  $parsed = $argsJson | ConvertFrom-Json
  if ($parsed -is [System.Array]) { $argList = @($parsed) } elseif ($parsed) { $argList = @([string]$parsed) }
}
try { Wait-Process -Id $oldPid -Timeout 25 -ErrorAction SilentlyContinue } catch {}
Start-Sleep -Milliseconds 400
$target = $newExe
if ($portable) {
  for ($i = 0; $i -lt 25; $i++) {
    try {
      Move-Item -LiteralPath $newExe -Destination $portable -Force
      $target = $portable
      break
    } catch {
      Start-Sleep -Milliseconds 250
    }
  }
}
if ($argList.Count -gt 0) {
  Start-Process -FilePath $target -ArgumentList $argList
} else {
  Start-Process -FilePath $target
}
"""

_LINUX_HANDOFF_SH = """
i=0
while kill -0 "$GS_OLD_PID" 2>/dev/null && [ "$i" -lt 125 ]; do
  sleep 0.2
  i=$((i + 1))
done
sleep 0.2
exec "$GS_NEW_APP" "$@"
"""


def spawn_handoff(
    staged_path: Path,
    old_pid: int,
    relaunch_args: list[str] | None = None,
    portable_target: Path | None = None,
) -> None:
    args = list(relaunch_args or [])
    if os.name == "nt":
        env = {
            **os.environ,
            "GS_OLD_PID": str(old_pid),
            "GS_NEW_EXE": str(staged_path),
            "GS_PORTABLE_EXE": str(portable_target) if portable_target else "",
            "GS_ARGS_JSON": json.dumps(args) if args else "",
        }
        subprocess.Popen(
            ["powershell.exe", "-NoProfile", "-NonInteractive", "-WindowStyle", "Hidden", "-Command", _WIN_HANDOFF_PS],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=NO_WINDOW | DETACHED_PROCESS,
            env=env,
        )
        return

    staged_path.chmod(0o755)
    env = {**os.environ, "GS_OLD_PID": str(old_pid), "GS_NEW_APP": str(staged_path)}
    for var in installer.IMAGE_VARIABLES:
        env.pop(var, None)
    if not os.path.exists("/dev/fuse") or not os.access("/dev/fuse", os.R_OK | os.W_OK):
        env["APPIMAGE_EXTRACT_AND_RUN"] = "1"
    subprocess.Popen(
        ["/bin/sh", "-c", _LINUX_HANDOFF_SH, "gemma-station-update", *args],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
        env=env,
    )


class Updater:
    """Thread-safe release checker and verified 1-click self-updater."""

    def __init__(
        self,
        config: Config,
        log,
        current_version: str = __version__,
        api_url: str = RELEASES_API,
        allow_self_update: bool | None = None,
    ) -> None:
        self.config = config
        self.log = log
        self.current_version = current_version
        self.api_url = api_url
        self.allow_self_update = can_self_update() if allow_self_update is None else allow_self_update
        self.status = "idle"
        self.release: dict | None = None
        self.dismissed_version = ""
        self.progress: list[int] | None = None
        self.checked_at: float | None = None
        self.error = ""
        self._cancelled = False
        self._lock = threading.Lock()
        self._mock_release: dict | None = None

    def snapshot(self) -> dict:
        with self._lock:
            rel = dict(self.release) if self.release else None
            return {
                "current": self.current_version,
                "status": self.status,
                "available": rel,
                "dismissed": bool(rel and self.dismissed_version == rel["version"]),
                "can_self_update": self.allow_self_update,
                "progress": list(self.progress) if self.progress else None,
                "checked_at": self.checked_at,
                "error": self.error,
                "enabled": self.config.check_updates,
            }

    def dismiss(self) -> None:
        with self._lock:
            if self.release:
                self.dismissed_version = self.release["version"]
            if self.status == "error":
                self.status = "available" if self.release else "idle"
                self.error = ""

    def cancel(self) -> None:
        with self._lock:
            if self.status in ("downloading", "verifying"):
                self._cancelled = True

    def _is_cancelled(self) -> bool:
        with self._lock:
            return self._cancelled

    def check_async(self, manual: bool = False) -> bool:
        with self._lock:
            if self.status in ("checking", "downloading", "verifying", "restarting"):
                return False
            self.status = "checking"
            if manual:
                self.error = ""
                self.dismissed_version = ""
        threading.Thread(target=self.check_sync, kwargs={"manual": manual}, name="update-check", daemon=True).start()
        return True

    def check_sync(self, manual: bool = False) -> dict:
        try:
            if self.config.mock:
                rel = dict(self._mock_release) if self._mock_release else None
            else:
                with _http_open(self.api_url, {"Accept": "application/vnd.github+json"}, timeout=20) as resp:
                    payload = json.loads(resp.read().decode("utf-8", "replace"))
                if not isinstance(payload, list):
                    raise ValueError("Unexpected GitHub releases response")
                rel = pick_release(payload, current_version=self.current_version)
            with self._lock:
                self.checked_at = round(time.time(), 1)
                self.error = ""
                if rel is not None:
                    self.release = rel
                    self.status = "available"
                else:
                    self.release = None
                    self.status = "up_to_date"
            if rel is not None:
                self.log.add(f"--- Update available: Gemma Station {rel['version']} ({rel['url']})", "step")
        except Exception as exc:
            LOG.info("update check failed: %s", exc)
            with self._lock:
                self.checked_at = round(time.time(), 1)
                if manual:
                    self.error = f"Could not check GitHub for updates: {exc}"
                    self.status = "error"
                else:
                    self.status = "available" if self.release else "idle"
        return self.snapshot()

    def start_install(self, on_ready: Callable[[Path], None]) -> dict:
        with self._lock:
            if self.status in ("downloading", "verifying", "restarting"):
                return {"ok": False, "error": "An update is already in progress."}
            if not self.release:
                return {"ok": False, "error": "No update is available yet. Check for updates first."}
            if not self.allow_self_update and not self.config.mock:
                return {"ok": False, "error": "Self-update is only available in packaged releases. Download from GitHub."}
            rel = dict(self.release)
            self.status = "downloading"
            self.error = ""
            self.progress = [0, int(rel.get("asset_size") or 0)]
            self._cancelled = False
        threading.Thread(target=self._run_install, args=(rel, on_ready), name="update-install", daemon=True).start()
        return {"ok": True, "version": rel["version"]}

    def _run_install(self, rel: dict, on_ready: Callable[[Path], None]) -> None:
        try:
            self.log.add(f"--- Downloading update Gemma Station {rel['version']} ({rel['asset_name']})...", "step")
            if self.config.mock:
                total = int(rel.get("asset_size") or 36_000_000)
                for frac in (0.35, 0.75, 1.0):
                    if self._is_cancelled():
                        raise InterruptedError("Update cancelled")
                    with self._lock:
                        self.progress = [int(total * frac), total]
                    time.sleep(0.15)
                with self._lock:
                    self.status = "restarting"
                on_ready(updates_dir() / rel["asset_name"])
                return

            with _http_open(rel["sha256_url"], timeout=30) as resp:
                sha_text = resp.read().decode("utf-8", "replace")
            expected_sha = parse_sha256_file(sha_text, rel["asset_name"])
            if not expected_sha:
                raise RuntimeError(f"Release checksum file {rel['asset_name']}.sha256 did not contain a valid SHA-256.")

            dest = updates_dir() / rel["asset_name"]
            if dest.is_file() and _sha256_file(dest) == expected_sha:
                size = dest.stat().st_size
                with self._lock:
                    self.progress = [size, size]
            else:
                part = dest.with_name(dest.name + ".part")
                part.unlink(missing_ok=True)
                with _http_open(rel["asset_url"], timeout=120) as resp, part.open("wb") as out:
                    total = int(resp.headers.get("Content-Length") or rel.get("asset_size") or 0)
                    done = 0
                    last = 0.0
                    while True:
                        if self._is_cancelled():
                            raise InterruptedError("Update cancelled")
                        chunk = resp.read(_CHUNK_BYTES)
                        if not chunk:
                            break
                        out.write(chunk)
                        done += len(chunk)
                        now = time.monotonic()
                        if now - last >= 0.25 or (total and done >= total):
                            last = now
                            with self._lock:
                                self.progress = [done, max(total, done)]
                with self._lock:
                    self.status = "verifying"
                actual_sha = _sha256_file(part)
                if actual_sha != expected_sha:
                    part.unlink(missing_ok=True)
                    raise RuntimeError(
                        f"SHA-256 verification failed for {rel['asset_name']}: "
                        f"expected {expected_sha[:12]}, got {actual_sha[:12]}"
                    )
                os.replace(part, dest)

            self.log.add(f"--- Update {rel['version']} verified (SHA-256 OK). Restarting...", "step")
            with self._lock:
                self.status = "restarting"
            on_ready(dest)
        except InterruptedError:
            self.log.add("Update download cancelled.", "warn")
            with self._lock:
                self.status = "available"
                self.progress = None
                self.error = ""
        except Exception as exc:
            self.log.add(f"Update failed: {exc}", "error")
            with self._lock:
                self.status = "error"
                self.progress = None
                self.error = str(exc)
