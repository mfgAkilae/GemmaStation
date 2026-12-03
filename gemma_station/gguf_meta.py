"""Pure-Python GGUF v3 header inspector and local Gemma 4 model library scanner.

Reads only the GGUF metadata header (no tensor data) and caches results by
(resolved_path, size, mtime_ns). Extracts the Gemma 4 attention and KV geometry:
- Full-attention layers vs Sliding-Window Attention (SWA) layers and shared KV layers
- KV head counts and head dims (512 global / 256 SWA) for the VRAM estimate
- Companion `gemma4-assistant` MTP drafters, `dflash` drafters, and `clip` vision mmproj files
- Embedded chat template inspection (enable_thinking and the 2026-07-09 tool-calling fix)
"""

from __future__ import annotations

import hashlib
import os
import re
import struct
import threading
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Callable

_GGUF_MAGIC = b"GGUF"
_SCALAR_FMT: dict[int, tuple[str, int]] = {
    0: ("<B", 1),   # UINT8
    1: ("<b", 1),   # INT8
    2: ("<H", 2),   # UINT16
    3: ("<h", 2),   # INT16
    4: ("<I", 4),   # UINT32
    5: ("<i", 4),   # INT32
    6: ("<f", 4),   # FLOAT32
    7: ("<?", 1),   # BOOL
    10: ("<Q", 8),  # UINT64
    11: ("<q", 8),  # INT64
    12: ("<d", 8),  # FLOAT64
}

_WANTED_KEYS: frozenset[str] = frozenset({
    "general.architecture",
    "general.type",
    "general.name",
    "general.basename",
    "general.version",
    "general.finetune",
    "general.size_label",
    "general.file_type",
    "general.source.url",
    "general.url",
    "general.sampling.temp",
    "general.sampling.top_p",
    "general.sampling.top_k",
    "gemma4.block_count",
    "gemma4.context_length",
    "gemma4.embedding_length",
    "gemma4.feed_forward_length",
    "gemma4.expert_count",
    "gemma4.expert_used_count",
    "gemma4.attention.head_count",
    "gemma4.attention.head_count_kv",
    "gemma4.attention.key_length",
    "gemma4.attention.value_length",
    "gemma4.attention.key_length_swa",
    "gemma4.attention.value_length_swa",
    "gemma4.attention.sliding_window",
    "gemma4.attention.sliding_window_pattern",
    "gemma4.attention.shared_kv_layers",
    "gemma4.embedding_length_per_layer_input",
    "gemma4-assistant.block_count",
    "gemma4-assistant.embedding_length",
    "gemma4-assistant.embedding_length_out",
    "gemma4-assistant.nextn_predict_layers",
    "gemma4-assistant.attention.shared_kv_layers",
    "dflash.block_count",
    "dflash.embedding_length",
    "dflash.embedding_length_out",
    "dflash.target_layer_ids",
    "dflash.mask_token_id",
    "clip.projector_type",
    "clip.has_vision_encoder",
    "clip.has_audio_encoder",
    "tokenizer.chat_template",
})

_FILE_TYPE_MAP: dict[int, str] = {
    0: "F32",
    1: "F16",
    2: "Q4_0",
    3: "Q4_1",
    7: "Q8_0",
    8: "Q5_0",
    9: "Q5_1",
    10: "Q2_K",
    11: "Q3_K_S",
    12: "Q3_K_M",
    13: "Q3_K_L",
    14: "Q4_K_S",
    15: "Q4_K_M",
    16: "Q5_K_S",
    17: "Q5_K_M",
    18: "Q6_K",
    19: "IQ2_XXS",
    20: "IQ2_XS",
    21: "Q2_K_S",
    22: "IQ3_XS",
    23: "IQ3_XXS",
    24: "IQ1_S",
    25: "IQ4_NL",
    26: "IQ3_S",
    27: "IQ3_M",
    28: "IQ2_S",
    29: "IQ2_M",
    30: "IQ4_XS",
    31: "IQ1_M",
    32: "BF16",
    36: "TQ1_0",
    37: "TQ2_0",
    38: "MXFP4",
}

_QUANT_RE = re.compile(
    r"(?:^|[._-])((?:UD-|i1-|AD-|QAT[-_])?(?:NVFP4|MXFP4|BF16|F16|F32|Q[2-8]_[01K](?:_[SML]|_XL)?|IQ[1-4]_(?:XXS|XS|NL|S|M)))(?:$|[._-])",
    re.I,
)

_SKIP_DIR_NAMES = frozenset({
    ".cache", ".hf-cache", "hub", ".git", ".locks", "xet", "__pycache__", "node_modules", ".venv",
})

_CACHE_LOCK = threading.Lock()
_META_CACHE: dict[tuple[str, int, int], dict | None] = {}


@dataclass(frozen=True)
class Gemma4Geometry:
    """Attention and KV geometry of a Gemma 4 checkpoint (used for the VRAM estimate)."""

    family: str                   # e.g. "31B Dense", "37B Dense", "26B-A4B MoE", "12B Dense", "E4B", "E2B"
    embedding_length: int         # e.g. 5376 (31B/37B), 2816 (26B-A4B), 3840 (12B), 2560 (E4B), 1536 (E2B)
    block_count: int
    context_length: int
    n_full_kv_layers: int         # Unique (non-shared) full-attention layers that allocate KV cache
    n_swa_kv_layers: int          # Unique (non-shared) SWA layers that allocate KV cache
    full_kv_heads: int            # KV heads per global layer (e.g. 4 for 31B, 2 for 26B-A4B, 1 for 12B)
    swa_kv_heads: int             # KV heads per SWA layer (e.g. 16 for 31B, 8 for 26B-A4B/12B)
    head_dim_full: int            # 512 on Gemma 4 global layers
    head_dim_swa: int             # 256 on Gemma 4 SWA layers
    sliding_window: int           # 1024 (12B/26B/31B/37B) or 512 (E2B/E4B)
    shared_kv_layers: int = 0
    expert_count: int = 0
    expert_used_count: int = 0
    cpu_only_bytes: int = 0       # Weights llama.cpp keeps in host RAM (E2B/E4B per-layer token embeddings)

    @property
    def is_moe(self) -> bool:
        return self.expert_count > 0

    @property
    def has_per_layer_embeddings(self) -> bool:
        return self.family.startswith("E")

    def to_dict(self) -> dict:
        return {
            "family": self.family,
            "embedding_length": self.embedding_length,
            "block_count": self.block_count,
            "context_length": self.context_length,
            "n_full_kv_layers": self.n_full_kv_layers,
            "n_swa_kv_layers": self.n_swa_kv_layers,
            "full_kv_heads": self.full_kv_heads,
            "swa_kv_heads": self.swa_kv_heads,
            "head_dim_full": self.head_dim_full,
            "head_dim_swa": self.head_dim_swa,
            "sliding_window": self.sliding_window,
            "shared_kv_layers": self.shared_kv_layers,
            "expert_count": self.expert_count,
            "expert_used_count": self.expert_used_count,
            "cpu_only_bytes": self.cpu_only_bytes,
            "is_moe": self.is_moe,
        }


GEMMA4_VOCAB = 262_144
PER_LAYER_EMBEDDING_DIM = 256


def per_layer_embedding_bytes(block_count: int, bits_per_weight: float) -> int:
    """Size of the E2B/E4B per-layer token embedding table (vocab x 256 x layers) at a given quantization."""
    return int(GEMMA4_VOCAB * PER_LAYER_EMBEDDING_DIM * block_count * bits_per_weight / 8)


# Pre-verified geometries for all official Gemma 4 model families (used before download for curated presets).
KNOWN_GEOMETRIES: dict[str, Gemma4Geometry] = {
    "31b": Gemma4Geometry(
        family="31B Dense",
        embedding_length=5376,
        block_count=60,
        context_length=262_144,
        n_full_kv_layers=10,
        n_swa_kv_layers=50,
        full_kv_heads=4,
        swa_kv_heads=16,
        head_dim_full=512,
        head_dim_swa=256,
        sliding_window=1024,
    ),
    "37b": Gemma4Geometry(
        family="37B Dense",
        embedding_length=5376,
        block_count=72,
        context_length=262_144,
        n_full_kv_layers=12,
        n_swa_kv_layers=60,
        full_kv_heads=4,
        swa_kv_heads=16,
        head_dim_full=512,
        head_dim_swa=256,
        sliding_window=1024,
    ),
    "26b-a4b": Gemma4Geometry(
        family="26B-A4B MoE",
        embedding_length=2816,
        block_count=30,
        context_length=262_144,
        n_full_kv_layers=5,
        n_swa_kv_layers=25,
        full_kv_heads=2,
        swa_kv_heads=8,
        head_dim_full=512,
        head_dim_swa=256,
        sliding_window=1024,
        expert_count=128,
        expert_used_count=8,
    ),
    "12b": Gemma4Geometry(
        family="12B Dense",
        embedding_length=3840,
        block_count=48,
        context_length=262_144,
        n_full_kv_layers=8,
        n_swa_kv_layers=40,
        full_kv_heads=1,
        swa_kv_heads=8,
        head_dim_full=512,
        head_dim_swa=256,
        sliding_window=1024,
    ),
    "e4b": Gemma4Geometry(
        family="E4B (7.5B)",
        embedding_length=2560,
        block_count=42,
        context_length=131_072,
        n_full_kv_layers=4,
        n_swa_kv_layers=20,
        full_kv_heads=2,
        swa_kv_heads=2,
        head_dim_full=512,
        head_dim_swa=256,
        sliding_window=512,
        shared_kv_layers=18,
        cpu_only_bytes=per_layer_embedding_bytes(42, 8.5),
    ),
    "e2b": Gemma4Geometry(
        family="E2B (4.6B)",
        embedding_length=1536,
        block_count=35,
        context_length=131_072,
        n_full_kv_layers=3,
        n_swa_kv_layers=12,
        full_kv_heads=1,
        swa_kv_heads=1,
        head_dim_full=512,
        head_dim_swa=256,
        sliding_window=512,
        shared_kv_layers=20,
        cpu_only_bytes=per_layer_embedding_bytes(35, 8.5),
    ),
}


def detect_quant_from_name(filename: str, file_type: int | None = None) -> str:
    """Extract human-readable quantization badge from GGUF filename or general.file_type."""
    stem = Path(filename).stem
    m = _QUANT_RE.search(stem)
    if m:
        return m.group(1).upper().replace("_Q", "-Q")
    if file_type is not None and file_type in _FILE_TYPE_MAP:
        return _FILE_TYPE_MAP[file_type]
    return "GGUF"


def _read_exact(handle, n: int) -> bytes:
    buf = handle.read(n)
    if len(buf) != n:
        raise EOFError("Truncated GGUF header")
    return buf


def _read_gguf_string(handle) -> str:
    (length,) = struct.unpack("<Q", _read_exact(handle, 8))
    if length > 4 * 1024 * 1024:
        raise ValueError(f"Suspicious GGUF string length: {length}")
    return _read_exact(handle, length).decode("utf-8", "replace")


def _skip_gguf_value(handle, vtype: int) -> None:
    if vtype in _SCALAR_FMT:
        handle.seek(_SCALAR_FMT[vtype][1], os.SEEK_CUR)
    elif vtype == 8:
        (length,) = struct.unpack("<Q", _read_exact(handle, 8))
        handle.seek(length, os.SEEK_CUR)
    elif vtype == 9:
        et, n = struct.unpack("<IQ", _read_exact(handle, 12))
        if et in _SCALAR_FMT:
            handle.seek(_SCALAR_FMT[et][1] * n, os.SEEK_CUR)
        elif et == 8:
            for _ in range(n):
                (length,) = struct.unpack("<Q", _read_exact(handle, 8))
                handle.seek(length, os.SEEK_CUR)
        else:
            for _ in range(n):
                _skip_gguf_value(handle, et)
    else:
        raise ValueError(f"Unknown GGUF value type: {vtype}")


def _read_gguf_value(handle, vtype: int):
    if vtype in _SCALAR_FMT:
        fmt, size = _SCALAR_FMT[vtype]
        return struct.unpack(fmt, _read_exact(handle, size))[0]
    if vtype == 8:
        return _read_gguf_string(handle)
    if vtype == 9:
        et, n = struct.unpack("<IQ", _read_exact(handle, 12))
        if n > 2048:
            if et in _SCALAR_FMT:
                handle.seek(_SCALAR_FMT[et][1] * n, os.SEEK_CUR)
            elif et == 8:
                for _ in range(n):
                    (length,) = struct.unpack("<Q", _read_exact(handle, 8))
                    handle.seek(length, os.SEEK_CUR)
            else:
                for _ in range(n):
                    _skip_gguf_value(handle, et)
            return None
        return [_read_gguf_value(handle, et) for _ in range(n)]
    raise ValueError(f"Unknown GGUF value type: {vtype}")


def _classify_family(block_count: int, embedding_length: int, expert_count: int, size_label: str) -> str:
    if expert_count and expert_count > 0:
        return f"26B-A4B MoE" if block_count == 30 else f"{size_label or 'MoE'} MoE"
    if block_count == 60:
        return "31B Dense"
    if block_count == 72:
        return "37B Dense"
    if block_count == 48:
        return "12B Dense"
    if block_count == 42:
        return "E4B (7.5B)"
    if block_count == 35:
        return "E2B (4.6B)"
    if size_label:
        return f"{size_label} Dense"
    if embedding_length >= 5000:
        return "31B+ Dense"
    return "Gemma 4"


def geometry_from_meta(meta: dict) -> Gemma4Geometry:
    """Build a Gemma4Geometry from the parsed GGUF metadata dictionary."""
    block_count = int(meta.get("gemma4.block_count") or 60)
    embd = int(meta.get("gemma4.embedding_length") or 5376)
    ctx_len = int(meta.get("gemma4.context_length") or 262_144)
    shared = int(meta.get("gemma4.attention.shared_kv_layers") or 0)
    kv_from_start = max(2, block_count - shared)
    expert_count = int(meta.get("gemma4.expert_count") or 0)
    expert_used = int(meta.get("gemma4.expert_used_count") or 0)
    swa_window = int(meta.get("gemma4.attention.sliding_window") or 1024)
    head_dim_full = int(meta.get("gemma4.attention.key_length") or 512)
    head_dim_swa = int(meta.get("gemma4.attention.key_length_swa") or 256)

    swp = meta.get("gemma4.attention.sliding_window_pattern")
    kvh = meta.get("gemma4.attention.head_count_kv")

    if isinstance(swp, list) and len(swp) >= kv_from_start:
        active_swp = swp[:kv_from_start]
        n_swa = sum(1 for flag in active_swp if flag)
        n_full = sum(1 for flag in active_swp if not flag)
    else:
        n_full = max(1, kv_from_start // 6)
        n_swa = max(0, kv_from_start - n_full)

    if isinstance(kvh, list) and isinstance(swp, list) and len(kvh) == len(swp):
        full_vals = [int(kvh[i]) for i in range(min(kv_from_start, len(swp))) if not swp[i]]
        swa_vals = [int(kvh[i]) for i in range(min(kv_from_start, len(swp))) if swp[i]]
        full_kv_heads = max(full_vals) if full_vals else 4
        swa_kv_heads = max(swa_vals) if swa_vals else 16
    elif isinstance(kvh, int) and kvh > 0:
        full_kv_heads = kvh
        swa_kv_heads = kvh
    else:
        full_kv_heads = 4
        swa_kv_heads = 16

    family = _classify_family(block_count, embd, expert_count, str(meta.get("general.size_label") or ""))
    return Gemma4Geometry(
        family=family,
        embedding_length=embd,
        block_count=block_count,
        context_length=ctx_len,
        n_full_kv_layers=n_full,
        n_swa_kv_layers=n_swa,
        full_kv_heads=full_kv_heads,
        swa_kv_heads=swa_kv_heads,
        head_dim_full=head_dim_full,
        head_dim_swa=head_dim_swa,
        sliding_window=swa_window,
        shared_kv_layers=shared,
        expert_count=expert_count,
        expert_used_count=expert_used,
    )


_RELEVANT_ARCHS = frozenset({"gemma4", "gemma4-assistant", "dflash", "clip"})
_SIG_CHAT_TEMPLATE = struct.pack("<Q", len(b"tokenizer.chat_template")) + b"tokenizer.chat_template" + struct.pack("<I", 8)
_SIG_FILE_TYPE = struct.pack("<Q", len(b"general.file_type")) + b"general.file_type" + struct.pack("<I", 4)


def _scan_post_vocab_keys(handle, kv: dict, max_bytes: int = 28 * 1024 * 1024) -> None:
    """Skip the large tokenizer string arrays (262K vocab + 515K merges) with a C-level scan
    to extract tokenizer.chat_template and general.file_type without parsing every string."""
    need_tpl = "tokenizer.chat_template" not in kv
    need_ft = "general.file_type" not in kv
    if not (need_tpl or need_ft):
        return
    chunk_size = 4 * 1024 * 1024
    overlap = 64
    read_total = 0
    tail = b""
    while read_total < max_bytes and (need_tpl or need_ft):
        data = handle.read(min(chunk_size, max_bytes - read_total))
        if not data:
            break
        read_total += len(data)
        buf = tail + data
        if need_tpl:
            idx = buf.find(_SIG_CHAT_TEMPLATE)
            if idx != -1:
                pos = idx + len(_SIG_CHAT_TEMPLATE)
                if pos + 8 > len(buf):
                    extra = handle.read(64 * 1024)
                    read_total += len(extra)
                    buf += extra
                if pos + 8 <= len(buf):
                    (slen,) = struct.unpack_from("<Q", buf, pos)
                    if slen < 1_000_000:
                        missing = (pos + 8 + slen) - len(buf)
                        if missing > 0:
                            extra = handle.read(missing + 4096)
                            read_total += len(extra)
                            buf += extra
                        if pos + 8 + slen <= len(buf):
                            kv["tokenizer.chat_template"] = buf[pos + 8 : pos + 8 + slen].decode("utf-8", "replace")
                            need_tpl = False
        if need_ft:
            fidx = buf.find(_SIG_FILE_TYPE)
            if fidx != -1:
                pos = fidx + len(_SIG_FILE_TYPE)
                if pos + 4 > len(buf):
                    extra = handle.read(4096)
                    read_total += len(extra)
                    buf += extra
                if pos + 4 <= len(buf):
                    (ft,) = struct.unpack_from("<I", buf, pos)
                    if ft < 100:
                        kv["general.file_type"] = ft
                        need_ft = False
        tail = buf[-overlap:] if len(buf) > overlap else buf


_CPU_ONLY_TENSOR_PREFIXES = ("per_layer_token_embd",)


def cpu_only_tensor_bytes(path: Path | str) -> int:
    """Bytes of tensors that llama.cpp keeps in host RAM even with every layer on the GPU.

    Gemma 4 E2B/E4B carry a per-layer token embedding table of 2-3 GiB. It is only indexed, so it
    stays on the CPU: on b12910 the CUDA model buffer is the file size minus this table (measured).
    Reads the whole metadata and tensor index (about 0.2 s); returns 0 when the file cannot be read.
    """
    p = Path(path)
    try:
        size = p.stat().st_size
        with p.open("rb") as f:
            if f.read(4) != _GGUF_MAGIC:
                return 0
            _version, n_tensors, n_kv = struct.unpack("<IQQ", _read_exact(f, 20))
            if n_kv > 100_000 or n_tensors > 1_000_000:
                return 0
            alignment = 32
            for _ in range(n_kv):
                key = _read_gguf_string(f)
                (vtype,) = struct.unpack("<I", _read_exact(f, 4))
                if key == "general.alignment":
                    alignment = int(_read_gguf_value(f, vtype) or 32)
                else:
                    _skip_gguf_value(f, vtype)
            tensors: list[tuple[int, str]] = []
            for _ in range(n_tensors):
                name = _read_gguf_string(f)
                (n_dims,) = struct.unpack("<I", _read_exact(f, 4))
                f.seek(8 * n_dims, os.SEEK_CUR)
                _ttype, offset = struct.unpack("<IQ", _read_exact(f, 12))
                tensors.append((offset, name))
            data_start = (f.tell() + alignment - 1) // alignment * alignment
    except (OSError, EOFError, ValueError, struct.error):
        return 0
    tensors.sort()
    data_len = max(0, size - data_start)
    total = 0
    for i, (offset, name) in enumerate(tensors):
        if name.startswith(_CPU_ONLY_TENSOR_PREFIXES):
            end = tensors[i + 1][0] if i + 1 < len(tensors) else data_len
            total += max(0, end - offset)
    return total


# The published MTP heads for the QAT checkpoints (unsloth/gemma-4-*-it-qat-GGUF). Their metadata does
# not mention QAT and their file names equal the regular heads', so size and folder name are the markers.
_QAT_DRAFTER_BYTES: frozenset[int] = frozenset({
    514_705_920, 954_862_080, 279_955_968,   # 31B Q8_0, BF16/F16, Q4_0
    461_785_600,                             # 26B-A4B Q8_0
    465_127_936,                             # 12B Q8_0
    98_671_936,                              # E4B Q8_0
})
_QAT_RE = re.compile(r"(?<![a-z])qat(?![a-z])", re.I)


def looks_qat(path: Path, kv: dict, size: int) -> bool:
    """Whether a GGUF is a quantization-aware-trained checkpoint or the MTP head made for one."""
    meta_text = " ".join(str(kv.get(k) or "") for k in ("general.name", "general.finetune", "general.basename"))
    path_text = " ".join(path.parts[-3:])
    return bool(_QAT_RE.search(meta_text) or _QAT_RE.search(path_text) or size in _QAT_DRAFTER_BYTES)


def inspect_gguf(path: Path | str) -> dict | None:
    """Inspect a GGUF v3 file header without reading weights. Returns metadata dict or None."""
    p = Path(path)
    try:
        st = p.stat()
    except OSError:
        return None
    if not p.is_file() or st.st_size < 32:
        return None
    resolved = str(p.resolve())
    cache_key = (resolved, st.st_size, st.st_mtime_ns)
    with _CACHE_LOCK:
        if cache_key in _META_CACHE:
            cached = _META_CACHE[cache_key]
            return dict(cached) if cached is not None else None

    result: dict | None = None
    try:
        with p.open("rb") as f:
            if f.read(4) != _GGUF_MAGIC:
                return None
            version, n_tensors, n_kv = struct.unpack("<IQQ", _read_exact(f, 20))
            if version < 2 or version > 4 or n_kv > 100_000:
                return None
            kv: dict = {}
            hit_huge_str_array = False
            for _ in range(n_kv):
                key = _read_gguf_string(f)
                (vtype,) = struct.unpack("<I", _read_exact(f, 4))
                if key in _WANTED_KEYS:
                    kv[key] = _read_gguf_value(f, vtype)
                    # Early bailout: non-Gemma-4 models (Qwen, Llama, DeepSeek, etc.) don't need
                    # their multi-MB tokenizer vocab parsed or skipped during Gemma 4 discovery.
                    if key == "general.architecture" and str(kv[key] or "") not in _RELEVANT_ARCHS:
                        break
                elif vtype == 9:
                    et, n = struct.unpack("<IQ", _read_exact(f, 12))
                    if et in _SCALAR_FMT:
                        f.seek(_SCALAR_FMT[et][1] * n, os.SEEK_CUR)
                    elif et == 8 and n >= 4096:
                        hit_huge_str_array = True
                        break
                    elif et == 8:
                        for _ in range(n):
                            (length,) = struct.unpack("<Q", _read_exact(f, 8))
                            f.seek(length, os.SEEK_CUR)
                    else:
                        for _ in range(n):
                            _skip_gguf_value(f, et)
                else:
                    _skip_gguf_value(f, vtype)
            if hit_huge_str_array:
                _scan_post_vocab_keys(f, kv)
        arch = str(kv.get("general.architecture") or "")
        tmpl = str(kv.get("tokenizer.chat_template") or "")
        quant = detect_quant_from_name(p.name, kv.get("general.file_type"))

        role = "other"
        if arch == "gemma4":
            role = "target"
        elif arch == "gemma4-assistant":
            role = "drafter_mtp"
        elif arch == "dflash":
            role = "drafter_dflash"
        elif arch == "clip" or kv.get("clip.projector_type"):
            role = "mmproj"

        info: dict = {
            "path": resolved,
            "filename": p.name,
            "folder": str(p.parent),
            "bytes": st.st_size,
            "mtime": st.st_mtime,
            "version": version,
            "n_tensors": n_tensors,
            "architecture": arch,
            "role": role,
            "name": str(kv.get("general.name") or p.stem),
            "basename": str(kv.get("general.basename") or ""),
            "size_label": str(kv.get("general.size_label") or ""),
            "quant": quant,
            "qat": looks_qat(p, kv, st.st_size),
            "source_url": str(kv.get("general.source.url") or kv.get("general.url") or ""),
            "sampling": {
                "temp": kv.get("general.sampling.temp"),
                "top_p": kv.get("general.sampling.top_p"),
                "top_k": kv.get("general.sampling.top_k"),
            },
            "has_enable_thinking": "enable_thinking" in tmpl,
            "has_developer_role": "developer" in tmpl,
            "has_canonical_tool_fix": (
                "Published: 2026-07-09" in tmpl
                or "prev_message_type == 'tool_response' and enable_thinking" in tmpl
            ),
            "chat_template_len": len(tmpl),
        }

        if role == "target":
            geom = geometry_from_meta(kv)
            if geom.has_per_layer_embeddings:
                geom = replace(geom, cpu_only_bytes=cpu_only_tensor_bytes(p))
            info["geometry"] = geom.to_dict()
            info["family"] = geom.family
            info["embedding_length"] = geom.embedding_length
            info["context_length"] = geom.context_length
        elif role == "drafter_mtp":
            info["embedding_length_out"] = int(kv.get("gemma4-assistant.embedding_length_out") or 0)
            info["embedding_length"] = int(kv.get("gemma4-assistant.embedding_length") or 0)
            info["nextn_predict_layers"] = int(kv.get("gemma4-assistant.nextn_predict_layers") or 4)
            info["shared_kv_layers"] = int(kv.get("gemma4-assistant.attention.shared_kv_layers") or 4)
            info["spec_type"] = "draft-mtp"
        elif role == "drafter_dflash":
            info["embedding_length_out"] = int(
                kv.get("dflash.embedding_length_out") or kv.get("dflash.embedding_length") or 0
            )
            info["spec_type"] = "draft-dflash"
        elif role == "mmproj":
            info["projector_type"] = str(kv.get("clip.projector_type") or "")
            info["has_vision"] = bool(kv.get("clip.has_vision_encoder", True))
            info["has_audio"] = bool(kv.get("clip.has_audio_encoder", False))

        result = info
    except (OSError, EOFError, ValueError, struct.error):
        result = None

    with _CACHE_LOCK:
        _META_CACHE[cache_key] = dict(result) if result is not None else None
    return result


def local_model_id(path: Path | str) -> str:
    """Stable URL-safe preset ID for an auto-discovered or custom local Gemma 4 GGUF."""
    resolved = str(Path(path).resolve())
    slug = re.sub(r"[^a-z0-9]+", "-", Path(resolved).stem.lower()).strip("-")[:42]
    digest = hashlib.sha1(resolved.lower().encode("utf-8")).hexdigest()[:6]
    return f"local:{slug}-{digest}"


def _walk_gguf_files(root: Path, max_depth: int = 4) -> list[Path]:
    """Iteratively find *.gguf files up to max_depth, skipping HF cache / git directories."""
    if not root.is_dir():
        return []
    found: list[Path] = []
    root_parts = len(root.parts)
    for dirpath, dirnames, filenames in os.walk(root):
        cur = Path(dirpath)
        depth = len(cur.parts) - root_parts
        dirnames[:] = sorted(
            d for d in dirnames
            if d not in _SKIP_DIR_NAMES and not d.startswith(".") and depth < max_depth
        )
        for fn in sorted(filenames):
            if fn.lower().endswith(".gguf"):
                found.append(cur / fn)
    return found


_GENERIC_NAME_TOKENS: frozenset[str] = frozenset({
    "gemma", "gguf", "imatrix", "bf16", "dflash",
})


# Says whether a file is known not to be what its name and size claim: it failed the pinned checksum of the
# catalog file. Such a file is never paired with a model on its own. This module knows neither the catalog nor
# the checksum store, so provision.py sets the function when it is imported.
rejected_file: Callable[[str], bool] = lambda _path: False


@dataclass
class LocalLibrary:
    """Scanned index of local Gemma 4 target models, MTP/DFlash drafters, and mmproj files."""

    targets: list[dict] = field(default_factory=list)
    drafters: list[dict] = field(default_factory=list)
    mmprojs: list[dict] = field(default_factory=list)
    by_filename: dict[str, list[dict]] = field(default_factory=dict)
    scanned_dirs: list[str] = field(default_factory=list)

    def find_file_match(self, local_name: str, expected_bytes: int | None = None) -> Path | None:
        """Locate an already-downloaded file across all scanned directories by filename (and optional exact byte size)."""
        candidates = self.by_filename.get(local_name.lower(), [])
        if expected_bytes is not None:
            for item in candidates:
                if item["bytes"] == expected_bytes:
                    return Path(item["path"])
        if candidates and expected_bytes is None:
            return Path(candidates[0]["path"])
        return None

    def find_mmproj_for(self, target_path: Path | str, include_rejected: bool = False) -> dict | None:
        """Pick the best vision mmproj sitting in the same folder as target_path."""
        folder = str(Path(target_path).resolve().parent).lower()
        same_dir = [
            m for m in self.mmprojs
            if m["folder"].lower() == folder and (include_rejected or not rejected_file(m["path"]))
        ]
        if not same_dir:
            return None
        # Prefer BF16/F16 over F32/Q8_0 for balanced quality and VRAM
        def rank(m: dict) -> tuple[int, int]:
            low = m["filename"].lower()
            if "bf16" in low or "f16" in low:
                return (0, m["bytes"])
            if "q8" in low:
                return (1, m["bytes"])
            return (2, m["bytes"])
        same_dir.sort(key=rank)
        return same_dir[0]

    def compatible_drafters(
        self, embedding_length: int, target_name: str = "", qat: bool | None = None, include_rejected: bool = False,
    ) -> list[dict]:
        """Local MTP / DFlash drafters whose output width matches the target, best match first.

        `qat` says whether the target is a quantization-aware-trained checkpoint. A QAT model needs the
        head made for it: with the regular head only 15-26 % of the drafted tokens are accepted.
        A head that failed the checksum of the catalog file it claims to be is left out.
        """
        if not embedding_length:
            return []
        matches = [
            d for d in self.drafters
            if d.get("embedding_length_out") == embedding_length
            and (include_rejected or not rejected_file(d["path"]))
        ]
        # Name tokens that identify a fine-tune ("artemis"); sizes, quantization and version tokens say nothing.
        target_tokens = {
            t for t in re.findall(r"[a-z0-9]+", target_name.lower())
            if len(t) >= 4 and not t.isdigit() and t not in _GENERIC_NAME_TOKENS
        }

        def score(d: dict) -> tuple[int, int, int, int]:
            fn_low = d["filename"].lower()
            overlap = len(target_tokens & set(re.findall(r"[a-z0-9]+", fn_low)))
            qat_mismatch = 0 if qat is None else int(bool(d.get("qat")) != bool(qat))
            # A head trained for the fine-tune first, then the right QAT flavour, then Q8_0 (measured faster than BF16).
            q_rank = 0 if "q8" in fn_low else 1 if ("bf16" in fn_low or "f16" in fn_low) else 2
            mtp_rank = 0 if d["role"] == "drafter_mtp" else 1
            return (-overlap, qat_mismatch, mtp_rank, q_rank)

        matches.sort(key=score)
        return matches


def scan_local_library(
    scan_dirs: list[Path | str],
    extra_files: list[Path | str] | None = None,
) -> LocalLibrary:
    """Scan directories and explicit local GGUF files to build the local Gemma 4 library index."""
    lib = LocalLibrary()
    seen_paths: set[str] = set()
    files: list[Path] = []

    for raw_dir in scan_dirs:
        if not raw_dir:
            continue
        folder = Path(raw_dir)
        if not folder.is_dir():
            continue
        resolved_dir = str(folder.resolve())
        if resolved_dir not in lib.scanned_dirs:
            lib.scanned_dirs.append(resolved_dir)
        files.extend(_walk_gguf_files(folder))

    for raw_file in (extra_files or []):
        if not raw_file:
            continue
        p = Path(raw_file)
        if p.is_file():
            files.append(p)

    all_mmprojs: list[dict] = []
    for p in files:
        try:
            key = str(p.resolve()).lower()
        except OSError:
            continue
        if key in seen_paths:
            continue
        seen_paths.add(key)
        meta = inspect_gguf(p)
        if not meta:
            continue
        lib.by_filename.setdefault(meta["filename"].lower(), []).append(meta)
        role = meta["role"]
        if role == "target":
            lib.targets.append(meta)
        elif role in ("drafter_mtp", "drafter_dflash"):
            lib.drafters.append(meta)
        elif role == "mmproj":
            all_mmprojs.append(meta)

    target_folders = {t["folder"].lower() for t in lib.targets}
    for m in all_mmprojs:
        ptype = (m.get("projector_type") or "").lower()
        if "gemma4" in ptype or m["folder"].lower() in target_folders:
            lib.mmprojs.append(m)

    return lib
