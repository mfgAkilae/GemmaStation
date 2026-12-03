"""Settings, Gemma 4 GPU-tailored catalog, tuning profiles, exact KV/VRAM fit math, and local GGUF integration."""

from __future__ import annotations

import ipaddress
import json
import os
import re
import shutil
import string
import sys
from dataclasses import dataclass, field
from pathlib import Path

from . import installer
from .gguf_meta import (
    KNOWN_GEOMETRIES,
    Gemma4Geometry,
    LocalLibrary,
    inspect_gguf,
    local_model_id,
    scan_local_library,
)

MODEL_ID = "gemma-4"
SUBAGENT_MODEL_ID = MODEL_ID + "-subagent"
MODEL_TITLE = "Gemma 4"
MODEL_SUBTITLE = "Tuned Gemma 4 Suite (31B / 26B-A4B MoE / 12B / E4B) · llama.cpp CUDA / Vulkan / ROCm"
CONFIG_NAME = "gemma-station.json"
OUTPUT_LIMIT = 32768
NATIVE_MAX_CONTEXT = 262_144
MIN_SUBAGENT_CONTEXT = 32768
CONTEXT_CHOICES: tuple[int, ...] = (
    0, 16384, 32768, 65536, 98304, 131072, 196608, NATIVE_MAX_CONTEXT,
)
KV_CACHE_CHOICES: tuple[str, ...] = (
    "auto",
    "nvfp4/nvfp4",
    "f8_e4m3/nvfp4",
    "q8_0/nvfp4",
    "f8_e4m3/f8_e4m3",
    "q8_0/q4_0",
    "q4_0/q4_0",
    "iq4_nl/iq4_nl",
    "q8_0/q8_0",
    "f16/f16",
)
KV_BYTES_PER_ELEMENT: dict[str, float] = {
    "f16": 2.0,
    "bf16": 2.0,
    "q8_0": 34.0 / 32.0,      # 1.0625 B/elem
    "f8_e4m3": 1.0,           # 1.0000 B/elem
    "q5_1": 24.0 / 32.0,      # 0.7500 B/elem
    "q5_0": 22.0 / 32.0,      # 0.6875 B/elem
    "q4_1": 20.0 / 32.0,      # 0.6250 B/elem
    "q4_0": 18.0 / 32.0,      # 0.5625 B/elem
    "iq4_nl": 18.0 / 32.0,    # 0.5625 B/elem
    "nvfp4": 36.0 / 64.0,     # 0.5625 B/elem (4 UE4M3 subblock scales + 32 packed FP4 bytes per 64 elems)
}

DRAFT_SAMPLING_MODES: tuple[str, ...] = ("probabilistic", "greedy")
REASONING_MODES: tuple[str, ...] = ("auto", "on", "off")
TEMPLATE_MODES: tuple[str, ...] = ("embedded", "canonical")
SPEC_MODES: tuple[str, ...] = ("auto", "draft-mtp", "ngram-mod,draft-mtp", "draft-dflash", "ngram-mod", "none")
# Auto puts ngram-mod in front of an MTP head: text that repeats the prompt (edits, quotes) is drafted
# from the prompt, everything else by the head. Measured in docs/BENCHMARKS.md.
AUTO_MTP_SPEC = "ngram-mod,draft-mtp"

MAX_SLOTS = 4
MAX_DRAFT_TOKENS = 16
DEFAULT_MTP_DRAFT_TOKENS = 4      # best for prose and thinking; the Coding profile drafts 6 (docs/BENCHMARKS.md)
DEFAULT_DFLASH_DRAFT_TOKENS = 7
DEFAULT_NGRAM_DRAFT_TOKENS = 12
MAX_RAM_CACHE_GIB = 128
MAX_IDLE_UNLOAD_MINUTES = 1440
AGENT_IDS: tuple[str, ...] = ("t3code", "opencode", "pi", "deepseek", "copilot")
LOCAL_HOST = "127.0.0.1"
ANY_HOST = "0.0.0.0"
KEY_FILE = "api-key"
API_KEY_PATTERN = re.compile(r"[A-Za-z0-9._~+/=-]{8,128}")

LLAMA_CPP_TAG = "b12910"
LLAMA_CPP_WIN_VULKAN_ASSET = f"llama-{LLAMA_CPP_TAG}-bin-win-vulkan-x64.zip"
LLAMA_CPP_LINUX_VULKAN_ASSET = f"llama-{LLAMA_CPP_TAG}-bin-ubuntu-vulkan-x64.tar.gz"
LLAMA_CPP_WIN_CUDA_ASSET = f"llama-{LLAMA_CPP_TAG}-bin-win-cuda-13.5-x64.zip"
LLAMA_CPP_WIN_CUDART_ASSET = "cudart-llama-bin-win-cuda-13.5-x64.zip"
LLAMA_CPP_WIN_CUDA_NVFP4_ASSET = f"llama-{LLAMA_CPP_TAG}-nvfp4kv-bin-win-cuda-13.5-x64.zip"
LLAMA_CPP_WIN_CUDA_NVFP4_URL = (
    f"https://github.com/mfgAkilae/InklingStation/releases/download/v0.11.0/{LLAMA_CPP_WIN_CUDA_NVFP4_ASSET}"
)
# `llama-server --version` of that bundle; a sibling station's engine is reused only when it reports this commit.
LLAMA_CPP_WIN_CUDA_NVFP4_COMMIT = "6d0716c"
LLAMA_CPP_LINUX_CUDA_ASSET = f"llama-{LLAMA_CPP_TAG}-bin-ubuntu-cuda-13.5-x64.tar.gz"
LLAMA_CPP_LINUX_CUDART_ASSET = f"cudart-llama-{LLAMA_CPP_TAG}-bin-ubuntu-cuda-13.5-x64.tar.gz"
# SHA-256 of every engine archive of this tag. A download that does not match is deleted and never unpacked.
ENGINE_SHA256: dict[str, str] = {
    LLAMA_CPP_WIN_CUDA_NVFP4_ASSET: "18448c9a5834bc64510d4ea73bbfb8888866af9fc8ec22d4bac234d7f79336af",
    LLAMA_CPP_WIN_CUDA_ASSET: "73667a1ad09379a3fa082b2c235503749dba5e110ce388ff93ab5a91f73f1287",
    LLAMA_CPP_WIN_CUDART_ASSET: "c2bf4cc202bfbaaa7a0b75f5082457c3811326947bb216059b72839d844e9cba",
    LLAMA_CPP_WIN_VULKAN_ASSET: "7d4a55a05605d63001516353adf475eebadf104f92ce6d23114098571c4f1b5d",
    LLAMA_CPP_LINUX_CUDA_ASSET: "f67aa169424e7ee5854b924913143719e3ae426c5a8d6539c3ca147c389581b1",
    LLAMA_CPP_LINUX_CUDART_ASSET: "ed9c8a2c4c5ac0c0e663ed66cf1bbd833d5b9a85dac5bfa0c48b77fa55a3995b",
    LLAMA_CPP_LINUX_VULKAN_ASSET: "52752e015a556d14692e4c941b133c41b038468030c2eafcc03be55fcf665e5d",
}

# ---- Verified Hugging Face repositories & pinned revisions (verified 2026-12-02) ----
UNSLOTH_31B_REPO = "unsloth/gemma-4-31B-it-GGUF"
UNSLOTH_31B_REV = "c1ac76e99d5513b141e8adde7288b85c3f9c32ec"
GOOGLE_31B_QAT_REPO = "google/gemma-4-31B-it-qat-q4_0-gguf"
GOOGLE_31B_QAT_REV = "59dde24573e7e61570dba08b18a2e1fe246955ed"
UNSLOTH_31B_QAT_REPO = "unsloth/gemma-4-31B-it-qat-GGUF"
UNSLOTH_31B_QAT_REV = "43cc1aeb31adf47ec06a854507ce552cd9862e6f"
UNSLOTH_26B_QAT_REPO = "unsloth/gemma-4-26B-A4B-it-qat-GGUF"
UNSLOTH_26B_QAT_REV = "7b92b5b28818151e8669af2e45e88d6086f490dd"
UNSLOTH_12B_QAT_REPO = "unsloth/gemma-4-12B-it-qat-GGUF"
UNSLOTH_12B_QAT_REV = "980b060c40a8539ac159e0501a3e0f66a6365af3"
UNSLOTH_E4B_QAT_REPO = "unsloth/gemma-4-E4B-it-qat-GGUF"
UNSLOTH_E4B_QAT_REV = "8c5a9e4fd5482e2be20fe0bf013b4c262a8f4265"
GGML_31B_REPO = "ggml-org/gemma-4-31B-it-GGUF"
GGML_31B_REV = "f39d380138390ea246513ff0f087352f3cfc3a1b"

UNSLOTH_26B_REPO = "unsloth/gemma-4-26B-A4B-it-GGUF"
UNSLOTH_26B_REV = "c099eb48e663fd284577b04978a94ffccb261841"
UNSLOTH_12B_REPO = "unsloth/gemma-4-12B-it-GGUF"
UNSLOTH_12B_REV = "fc034cfff751157913579611efad8462ac1be606"
UNSLOTH_E4B_REPO = "unsloth/gemma-4-E4B-it-GGUF"
UNSLOTH_E4B_REV = "bfc15c382204943c3a8fff0c750b94ae2364d7a3"

ARTEMIS_REPO = "bartowski/TheDrummer_Artemis-31B-v1.2-GGUF"
ARTEMIS_REV = "72c9a54c1b6080093616d4d510a46b20c76b8a24"
ARTEMIS_MTP_REPO = "TheDrummer/Artemis-31B-v1.2-MTP"
ARTEMIS_MTP_REV = "66a75947cce6848045d7b15597057185cd649f2e"

SPRINKLE_REPO = "mradermacher/Sprinkle-Vanilla-Gemma-4-31B-GGUF"
SPRINKLE_REV = "2aaf9a9d475ddd5e541235b8b4bdcd527f50c7ee"

HERETIC_31B_REPO = "llmfan46/gemma-4-31B-it-uncensored-heretic-GGUF"
HERETIC_31B_REV = "c9533c240de74bac2004700c2cade04a858549d8"
HERETIC_26B_REPO = "llmfan46/gemma-4-26B-A4B-it-uncensored-heretic-GGUF"
HERETIC_26B_REV = "6deba0b524e5629767f04d15faa2f4fcfa05b8b9"

_BLACKWELL_RE = re.compile(r"rtx\s*50\d\d|rtx\s*pro\s*[456]000\s*blackwell|blackwell|\bb[12]00\b|\bgb200\b", re.I)

# ---- Gemma 4 Tuning Profiles (Sampling + Reasoning + Template) ----
TUNING_PROFILES: dict[str, dict] = {
    "auto": {
        "label": "Auto (per model)",
        "short": "Auto",
        "description": "Uses the profile that fits the model: Creative for prose fine-tunes, Coding for the official instruct models.",
    },
    "gemma4-balanced": {
        "label": "Google defaults",
        "short": "Official",
        "description": "Google's recommended sampling for Gemma 4: temperature 1.0, top_p 0.95, top_k 64, thinking on.",
        "temp": 1.0,
        "top_p": 0.95,
        "top_k": 64,
        "min_p": 0.0,
        "repeat_penalty": 1.0,
        "presence_penalty": 0.0,
        "dry_multiplier": 0.0,
        "reasoning": "on",
        "reasoning_budget": -1,
        "chat_template_mode": "embedded",
    },
    "gemma4-coding": {
        "label": "Coding and agents",
        "short": "Coding",
        "description": "For coding agents and tool calling: Google's sampling with min_p 0.01, thinking on, the 2026-07-09 chat template and 6 draft tokens per round.",
        "temp": 1.0,
        "top_p": 0.95,
        "top_k": 64,
        "min_p": 0.01,
        "repeat_penalty": 1.0,
        "presence_penalty": 0.0,
        "dry_multiplier": 0.0,
        "reasoning": "on",
        "reasoning_budget": -1,
        "chat_template_mode": "canonical",
        "mtp_draft_tokens": 6,
    },
    "gemma4-creative": {
        "label": "Creative writing",
        "short": "Creative",
        "description": "For prose and role-play fine-tunes: temperature 1.0, top_p 0.95, top_k 64, min_p 0.05, no repetition penalties.",
        "temp": 1.0,
        "top_p": 0.95,
        "top_k": 64,
        "min_p": 0.05,
        "repeat_penalty": 1.0,
        "presence_penalty": 0.0,
        "dry_multiplier": 0.0,
        "reasoning": "on",
        "reasoning_budget": -1,
        "chat_template_mode": "embedded",
    },
    "gemma4-fast": {
        "label": "Direct answers (thinking off)",
        "short": "Direct",
        "description": "Answers without the thinking phase: temperature 0.8, top_p 0.95, top_k 64, min_p 0.05.",
        "temp": 0.8,
        "top_p": 0.95,
        "top_k": 64,
        "min_p": 0.05,
        "repeat_penalty": 1.0,
        "presence_penalty": 0.0,
        "dry_multiplier": 0.0,
        "reasoning": "off",
        "reasoning_budget": 0,
        "chat_template_mode": "embedded",
    },
    "custom": {
        "label": "Custom",
        "short": "Custom",
        "description": "Uses the sampling values and the thinking budget you set below.",
    },
}
VALID_TUNING_PROFILES: tuple[str, ...] = tuple(TUNING_PROFILES.keys())

# ---- Byte-exact artifact catalog ----
ARTIFACTS: dict[str, dict] = {
    # ---- Official Gemma 4 31B Dense ----
    "target_31b_q4_k_xl": {
        "repo": UNSLOTH_31B_REPO,
        "rev": UNSLOTH_31B_REV,
        "remote": "gemma-4-31B-it-UD-Q4_K_XL.gguf",
        "local": "gemma-4-31B-it-UD-Q4_K_XL.gguf",
        "bytes": 18_822_970_304,
        "sha256": "9e92cb6236044c6a9870af406029c74a76e0571c157a6f95df724dcc8c7a1575",
        "role": "target",
        "geom": "31b",
    },
    "target_31b_q5_k_xl": {
        "repo": UNSLOTH_31B_REPO,
        "rev": UNSLOTH_31B_REV,
        "remote": "gemma-4-31B-it-UD-Q5_K_XL.gguf",
        "local": "gemma-4-31B-it-UD-Q5_K_XL.gguf",
        "bytes": 21_890_429_888,
        "sha256": "abd37a1692ed4a6e7387a886cce871a8d4205359ce098de43f144146cf6455a3",
        "role": "target",
        "geom": "31b",
    },
    "target_31b_q6_k": {
        "repo": UNSLOTH_31B_REPO,
        "rev": UNSLOTH_31B_REV,
        "remote": "gemma-4-31B-it-Q6_K.gguf",
        "local": "gemma-4-31B-it-Q6_K.gguf",
        "bytes": 25_201_486_784,
        "sha256": "4660692bca96f1d9d19c550641088789c8c0c25bb07965a1e2798e3cb16885fb",
        "role": "target",
        "geom": "31b",
    },
    "target_31b_qat_q4_0": {
        "repo": GOOGLE_31B_QAT_REPO,
        "rev": GOOGLE_31B_QAT_REV,
        "remote": "gemma-4-31B_q4_0-it.gguf",
        "local": "gemma-4-31B_q4_0-it.gguf",
        "bytes": 17_651_001_568,
        "sha256": "179cfb99212709597eae5929112cfca677e1bbf566178b479ae1da0c4772874b",
        "role": "target",
        "geom": "31b",
    },
    # ---- Official Gemma 4 26B-A4B MoE ----
    "target_26b_q6_k_xl": {
        "repo": UNSLOTH_26B_REPO,
        "rev": UNSLOTH_26B_REV,
        "remote": "gemma-4-26B-A4B-it-UD-Q6_K_XL.gguf",
        "local": "gemma-4-26B-A4B-it-UD-Q6_K_XL.gguf",
        "bytes": 23_295_391_456,
        "sha256": "b01ee10a1423c17f9c4384f1fc569726b8782c5403557ff138ceb9468ca49d6b",
        "role": "target",
        "geom": "26b-a4b",
    },
    "target_26b_q4_k_xl": {
        "repo": UNSLOTH_26B_REPO,
        "rev": UNSLOTH_26B_REV,
        "remote": "gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf",
        "local": "gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf",
        "bytes": 17_010_980_576,
        "sha256": "ef728c8e0c337fd1067b947af006e38a9ef2419e56feced4fd29b4bf0636e30c",
        "role": "target",
        "geom": "26b-a4b",
    },
    "target_26b_iq3_xxs": {
        "repo": UNSLOTH_26B_REPO,
        "rev": UNSLOTH_26B_REV,
        "remote": "gemma-4-26B-A4B-it-UD-IQ3_XXS.gguf",
        "local": "gemma-4-26B-A4B-it-UD-IQ3_XXS.gguf",
        "bytes": 11_416_548_832,
        "sha256": "3b7aec683e176e1d957d007e0fb590611d82aec4db358d99b7f9714b6bc7bfc2",
        "role": "target",
        "geom": "26b-a4b",
    },
    # ---- Official Gemma 4 12B & E4B ----
    "target_12b_q8_0": {
        "repo": UNSLOTH_12B_REPO,
        "rev": UNSLOTH_12B_REV,
        "remote": "gemma-4-12b-it-Q8_0.gguf",
        "local": "gemma-4-12b-it-Q8_0.gguf",
        "bytes": 12_669_647_680,
        "sha256": "f20e7ff1be28c283eeeb18fc895733791c56a5851d5cd3fe9691b7f7d12afa72",
        "role": "target",
        "geom": "12b",
    },
    "target_12b_q4_k_xl": {
        "repo": UNSLOTH_12B_REPO,
        "rev": UNSLOTH_12B_REV,
        "remote": "gemma-4-12b-it-UD-Q4_K_XL.gguf",
        "local": "gemma-4-12b-it-UD-Q4_K_XL.gguf",
        "bytes": 7_366_423_360,
        "sha256": "90fd944d227e9d9b68e7e2c7d5b57b79d4c66ed521b0919fbbd932cf834f6f8e",
        "role": "target",
        "geom": "12b",
    },
    "target_e4b_q8_0": {
        "repo": UNSLOTH_E4B_REPO,
        "rev": UNSLOTH_E4B_REV,
        "remote": "gemma-4-E4B-it-Q8_0.gguf",
        "local": "gemma-4-E4B-it-Q8_0.gguf",
        "bytes": 8_192_953_472,
        "sha256": "f8854aa4480df62585a279e7ca0a881554fc18a41c59c4f62642d16a2ae47012",
        "role": "target",
        "geom": "e4b",
    },
    # ---- Featured Community Fine-Tunes: Artemis 31B v1.2 & Sprinkle Vanilla 31B ----
    "target_artemis_v12_q5_k_s": {
        "repo": ARTEMIS_REPO,
        "rev": ARTEMIS_REV,
        "remote": "TheDrummer_Artemis-31B-v1.2-Q5_K_S.gguf",
        "local": "TheDrummer_Artemis-31B-v1.2-Q5_K_S.gguf",
        "bytes": 21_988_401_600,
        "sha256": "48abd2b301b8d6d7feac7d47ba8afeb0a859132bcea6f7a5734ef860dea59ce2",
        "role": "target",
        "geom": "31b",
    },
    "target_artemis_v12_q4_k_m": {
        "repo": ARTEMIS_REPO,
        "rev": ARTEMIS_REV,
        "remote": "TheDrummer_Artemis-31B-v1.2-Q4_K_M.gguf",
        "local": "TheDrummer_Artemis-31B-v1.2-Q4_K_M.gguf",
        "bytes": 19_517_721_024,
        "sha256": "fb47af4c9b7262e99378b9e1808bdcc15dd124790019b9bd36c0ce1774d36a1f",
        "role": "target",
        "geom": "31b",
    },
    "target_sprinkle_q6_k": {
        "repo": SPRINKLE_REPO,
        "rev": SPRINKLE_REV,
        "remote": "Sprinkle-Vanilla-Gemma-4-31B.Q6_K.gguf",
        "local": "Sprinkle-Vanilla-Gemma-4-31B.Q6_K.gguf",
        "bytes": 25_201_484_672,
        "sha256": "217cda0a664add6d23fc8677f8bbc5e9769cab51645ef9a1ab99b2137d962fd2",
        "role": "target",
        "geom": "31b",
    },
    "target_sprinkle_iq4_xs": {
        "repo": SPRINKLE_REPO,
        "rev": SPRINKLE_REV,
        "remote": "Sprinkle-Vanilla-Gemma-4-31B.IQ4_XS.gguf",
        "local": "Sprinkle-Vanilla-Gemma-4-31B.IQ4_XS.gguf",
        "bytes": 16_862_233_472,
        "sha256": "5e2249c8a8d3cfa16080a8b620c1280d753db991bd71a44fd38478974dbd1b5e",
        "role": "target",
        "geom": "31b",
    },
    # ---- Uncensored / Heretic Community Checkpoints ----
    "target_heretic_31b_q5_k_m": {
        "repo": HERETIC_31B_REPO,
        "rev": HERETIC_31B_REV,
        "remote": "gemma-4-31B-it-uncensored-heretic-Q5_K_M.gguf",
        "local": "gemma-4-31B-it-uncensored-heretic-Q5_K_M.gguf",
        "bytes": 21_845_570_688,
        "sha256": "c46aa8fe6a55e0d86fd50b1ec13d8412bcd8990468505f0c3e1b4c2c188430f8",
        "role": "target",
        "geom": "31b",
    },
    "target_heretic_31b_q4_k_m": {
        "repo": HERETIC_31B_REPO,
        "rev": HERETIC_31B_REV,
        "remote": "gemma-4-31B-it-uncensored-heretic-Q4_K_M.gguf",
        "local": "gemma-4-31B-it-uncensored-heretic-Q4_K_M.gguf",
        "bytes": 18_687_063_168,
        "sha256": "7c65a35e7c4e53cba6c5e02cc9eeb850eb4251f4d9ad120c2caa6de23c5a6395",
        "role": "target",
        "geom": "31b",
    },
    "target_heretic_26b_q6_k": {
        "repo": HERETIC_26B_REPO,
        "rev": HERETIC_26B_REV,
        "remote": "gemma-4-26B-A4B-it-uncensored-heretic-Q6_K.gguf",
        "local": "gemma-4-26B-A4B-it-uncensored-heretic-Q6_K.gguf",
        "bytes": 22_638_398_464,
        "sha256": "7e1a5c13e6c9cfe6498bc989b25b7302209084f7637809eec17f1366a0f8e3a5",
        "role": "target",
        "geom": "26b-a4b",
    },
    # ---- MTP & DFlash Speculative Drafters ----
    "mtp_artemis_v12_q8": {
        "repo": ARTEMIS_MTP_REPO,
        "rev": ARTEMIS_MTP_REV,
        "remote": "mtp-Artemis-31B-v1.2-Q8_0.gguf",
        "local": "mtp-Artemis-31B-v1.2-Q8_0.gguf",
        "bytes": 514_686_880,
        "sha256": "c4dfda5f28b1214fe8ab7d177ce7ce9097ad7df836e551f730cb8c06f03f335a",
        "role": "drafter",
        "width": 5376,
        "spec_type": "draft-mtp",
    },
    "mtp_31b_q8": {
        "repo": UNSLOTH_31B_REPO,
        "rev": UNSLOTH_31B_REV,
        "remote": "MTP/mtp-gemma-4-31B-it-Q8_0.gguf",
        "local": "mtp-gemma-4-31B-it-Q8_0.gguf",
        "bytes": 514_687_104,
        "sha256": "5ae8b0117bed601e8924c6305bd5b0585de361d51f0e77091bcb4252cf1f27de",
        "role": "drafter",
        "width": 5376,
        "spec_type": "draft-mtp",
    },
    "dflash_31b_q8": {
        "repo": GGML_31B_REPO,
        "rev": GGML_31B_REV,
        "remote": "dflash-gemma-4-31B-it-Q8_0.gguf",
        "local": "dflash-gemma-4-31B-it-Q8_0.gguf",
        "bytes": 1_647_944_864,
        "sha256": "c0786f1df56ddcdfa3be1b5b9ef85fe2a84e4728f0fc764c82e84fd73f9dd777",
        "role": "drafter",
        "width": 5376,
        "spec_type": "draft-dflash",
    },
    "mtp_26b_q8": {
        "repo": UNSLOTH_26B_REPO,
        "rev": UNSLOTH_26B_REV,
        "remote": "MTP/mtp-gemma-4-26B-A4B-it-Q8_0.gguf",
        "local": "mtp-gemma-4-26B-A4B-it-Q8_0.gguf",
        "bytes": 461_766_816,
        "sha256": "6326fb9f5e487aa8dcdd313a091e3c67724cb2a666ec3b7d2895b5b26d93ed1b",
        "role": "drafter",
        "width": 2816,
        "spec_type": "draft-mtp",
    },
    "mtp_12b_q8": {
        "repo": UNSLOTH_12B_REPO,
        "rev": UNSLOTH_12B_REV,
        "remote": "MTP/mtp-gemma-4-12b-it-Q8_0.gguf",
        "local": "mtp-gemma-4-12b-it-Q8_0.gguf",
        "bytes": 465_109_248,
        "sha256": "145db9094bc0f85f1701e255a2ed216dcc9800fc8bc8631ad00905b456bd451b",
        "role": "drafter",
        "width": 3840,
        "spec_type": "draft-mtp",
    },
    "mtp_e4b_q8": {
        "repo": UNSLOTH_E4B_REPO,
        "rev": UNSLOTH_E4B_REV,
        "remote": "MTP/mtp-gemma-4-E4B-it-Q8_0.gguf",
        "local": "mtp-gemma-4-E4B-it-Q8_0.gguf",
        "bytes": 98_653_248,
        "sha256": "b6a723115efa510d3b3215db1e26790dae84cd08c2134a764f3d194f1f0c3376",
        "role": "drafter",
        "width": 2560,
        "spec_type": "draft-mtp",
    },
    # MTP heads for the quantization-aware-trained (QAT) checkpoints. A QAT model needs its own head:
    # the regular one reaches 15-26 % draft acceptance on it. The repositories use the same file names
    # as the regular heads, so the station stores them under a "-qat-" name.
    "mtp_31b_qat_q8": {
        "repo": UNSLOTH_31B_QAT_REPO,
        "rev": UNSLOTH_31B_QAT_REV,
        "remote": "MTP/mtp-gemma-4-31B-it-Q8_0.gguf",
        "local": "mtp-gemma-4-31B-it-qat-Q8_0.gguf",
        "bytes": 514_705_920,
        "sha256": "e6e88dea4fcf79a0a71cd7732e61632355126dbbda9b72a08d6301fa06fbaf22",
        "role": "drafter",
        "width": 5376,
        "spec_type": "draft-mtp",
        "qat": True,
    },
    "mtp_26b_qat_q8": {
        "repo": UNSLOTH_26B_QAT_REPO,
        "rev": UNSLOTH_26B_QAT_REV,
        "remote": "MTP/mtp-gemma-4-26B-A4B-it-Q8_0.gguf",
        "local": "mtp-gemma-4-26B-A4B-it-qat-Q8_0.gguf",
        "bytes": 461_785_600,
        "sha256": "75f58e20c32281d1adc086c0569d53f147e8d81a7b8493cf4a73a028415f67af",
        "role": "drafter",
        "width": 2816,
        "spec_type": "draft-mtp",
        "qat": True,
    },
    "mtp_12b_qat_q8": {
        "repo": UNSLOTH_12B_QAT_REPO,
        "rev": UNSLOTH_12B_QAT_REV,
        "remote": "MTP/mtp-gemma-4-12B-it-Q8_0.gguf",
        "local": "mtp-gemma-4-12B-it-qat-Q8_0.gguf",
        "bytes": 465_127_936,
        "sha256": "f58dff98ecf17079c364b1205954ba85763a00ad076c5595040db0a828eaec1b",
        "role": "drafter",
        "width": 3840,
        "spec_type": "draft-mtp",
        "qat": True,
    },
    "mtp_e4b_qat_q8": {
        "repo": UNSLOTH_E4B_QAT_REPO,
        "rev": UNSLOTH_E4B_QAT_REV,
        "remote": "MTP/mtp-gemma-4-E4B-it-Q8_0.gguf",
        "local": "mtp-gemma-4-E4B-it-qat-Q8_0.gguf",
        "bytes": 98_671_936,
        "sha256": "c566f6885963c83a0d868f9656287ed5d4f12a2b8f0c86a20524f89a96169ed2",
        "role": "drafter",
        "width": 2560,
        "spec_type": "draft-mtp",
        "qat": True,
    },
    # ---- Multimodal Vision Projectors (mmproj) ----
    "mmproj_artemis_v12_f16": {
        "repo": ARTEMIS_REPO,
        "rev": ARTEMIS_REV,
        "remote": "mmproj-TheDrummer_Artemis-31B-v1.2-f16.gguf",
        "local": "mmproj-TheDrummer_Artemis-31B-v1.2-f16.gguf",
        "bytes": 1_198_956_832,
        "sha256": "83e25a30c1d377fcb40cedd0c3dc0a3a6dba48ca3d09b2136ea2d86727b14792",
        "role": "mmproj",
    },
    "mmproj_sprinkle_f16": {
        "repo": SPRINKLE_REPO,
        "rev": SPRINKLE_REV,
        "remote": "Sprinkle-Vanilla-Gemma-4-31B.mmproj-f16.gguf",
        "local": "Sprinkle-Vanilla-Gemma-4-31B.mmproj-f16.gguf",
        "bytes": 1_198_956_832,
        "sha256": "8c735df43d3eeae987054d3fd6f005a1c7b4f4302b655a72a9030844b9deafde",
        "role": "mmproj",
    },
    "mmproj_31b_bf16": {
        "repo": UNSLOTH_31B_REPO,
        "rev": UNSLOTH_31B_REV,
        "remote": "mmproj-BF16.gguf",
        "local": "mmproj-gemma-4-31B-it-BF16.gguf",
        "bytes": 1_200_726_496,
        "sha256": "7a4601b12ec680f706a7e0c7e1f78f579b1db64d485a9e352ee87d4b9daa45e4",
        "role": "mmproj",
    },
    "mmproj_26b_bf16": {
        "repo": UNSLOTH_26B_REPO,
        "rev": UNSLOTH_26B_REV,
        "remote": "mmproj-BF16.gguf",
        "local": "mmproj-gemma-4-26B-A4B-it-BF16.gguf",
        "bytes": 1_194_828_256,
        "sha256": "41926ed5f1403cf5add23b0684992805ea6f97253096132e769e65646b8cef9d",
        "role": "mmproj",
    },
    "mmproj_12b_bf16": {
        "repo": UNSLOTH_12B_REPO,
        "rev": UNSLOTH_12B_REV,
        "remote": "mmproj-BF16.gguf",
        "local": "mmproj-gemma-4-12b-it-BF16.gguf",
        "bytes": 175_115_840,
        "sha256": "2e269f906eb15169ee9ce880ea649bd6d42d4964c21f8ede10d0d0efc738bcbb",
        "role": "mmproj",
    },
    "mmproj_e4b_bf16": {
        "repo": UNSLOTH_E4B_REPO,
        "rev": UNSLOTH_E4B_REV,
        "remote": "mmproj-BF16.gguf",
        "local": "mmproj-gemma-4-E4B-it-BF16.gguf",
        "bytes": 991_552_320,
        "sha256": "ee01cba03fd9c71ea2ea722225d24a84f72e7197714367e550ef705ef8851bc6",
        "role": "mmproj",
    },
}

# VRAM model, calibrated against what llama.cpp b12910 allocates (docs/VRAM.md has the measurements).
RUNTIME_BASE_GIB = 0.21           # compute graph and scratch buffers that do not grow with context
RUNTIME_CARD_FRACTION = 0.0141    # CUDA context, as a share of the card's memory (0.17 GiB on 12 GB, 0.45 on 32 GB)
RUNTIME_CARD_DEFAULT_GIB = 32.0   # card size assumed when the card is unknown
RUNTIME_UBATCH_GIB = 0.035        # per 1,024 of embedding width, for every 512 ubatch rows beyond the first 512
DRAFTER_MTP_GIB = 0.07            # MTP head: buffers on top of its file that do not grow with context
DRAFTER_DFLASH_GIB = 1.33         # DFlash drafter: compute buffers on top of its file
DFLASH_BYTES_PER_TOKEN = 5120     # DFlash keeps its own F16 KV cache for the whole context
EXTRA_SLOT_RUNTIME_GIB = 0.07     # per extra slot, beyond its sliding-window cache (counted exactly)
MIN_COMFORT_CONTEXT = 32768       # below this, Auto gives up the drafter to get more context
SPLIT_FIT_TARGET_MIB = 768        # free memory llama.cpp keeps on each card when it spreads the layers
SPLIT_BASE_GIB = 0.37             # second set of compute buffers plus the fixed part of a second CUDA context
SPLIT_BYTES_PER_TOKEN = 6144      # per-token buffers exist once per card, and each copy is this much larger
SPLIT_LAYER_MARGIN_GIB = 0.5      # layers are placed whole, so up to one layer of room stays unused
MIN_SECOND_GPU_FREE_MIB = 4096    # a second card with less free memory is not worth a second CUDA context
VISION_RUNTIME_GIB = 0.16         # vision encoder scratch on top of the mmproj file
MASK_BYTES_PER_UBATCH_ROW = 2     # F16 attention mask: n_ubatch x n_ctx
LINEAR_SAFETY = 1.02              # margin on everything that grows with context
OS_HEADROOM_WIN_GIB = 0.60        # keeps Windows from paging VRAM into shared memory
OS_HEADROOM_LINUX_GIB = 0.35
MIN_FIT_CONTEXT = 8192
FIT_STEP = 8192

# ---- Curated Gemma 4 Presets (Official + Featured Fine-Tunes + Uncensored) ----
PRESETS: dict[str, dict] = {
    # ---- Fine-tunes ----
    "artemis-v1.2-q5ks-32g": {
        "category": "finetune",
        "tone": "accent",
        "short": "Artemis v1.2 Q5_K_S",
        "title": "Artemis 31B v1.2 · Q5_K_S",
        "quant_badge": "ARTEMIS Q5",
        "label": "[32 GB] Artemis 31B v1.2 Q5_K_S",
        "tier": "32gb",
        "geom": "31b",
        "target": "target_artemis_v12_q5_k_s",
        "drafter": "mtp_artemis_v12_q8",
        "mmproj": "mmproj_artemis_v12_f16",
        "drafter_label": "Artemis v1.2 MTP head (Q8_0)",
        "spec_type": "ngram-mod,draft-mtp",
        "context": 262144,
        "kv_k": "q8_0",
        "kv_v": "nvfp4",
        "batch_size": 2048,
        "ubatch_size": 512,
        "default_profile": "gemma4-creative",
        "variant": "Artemis 31B v1.2 Q5_K_S",
        "quality_label": "Q5_K_S with imatrix, quantized by bartowski",
        "speed_label": "",
        "tagline": (
            "TheDrummer's Artemis v1.2, a Gemma 4 31B fine-tune for creative writing, with the MTP drafter "
            "trained for it."
        ),
        "why_choose": (
            "bartowski's imatrix Q5_K_S quantization of TheDrummer/Artemis-31B-v1.2, paired with the MTP head"
            " that TheDrummer published for this fine-tune. The GGUF already contains the 2026-07-09 chat "
            "template."
        ),
        "best_for": "Creative writing, role-play and long story sessions on a 32 GB card.",
        "tradeoff": "The weights take 20.5 GiB of VRAM. On a 24 GB card use the Q4_K_M build.",
    },
    "sprinkle-vanilla-q6k-32g": {
        "category": "finetune",
        "tone": "good",
        "short": "Sprinkle Vanilla Q6_K",
        "title": "Sprinkle Vanilla 31B · Q6_K",
        "quant_badge": "SPRINKLE Q6",
        "label": "[32 GB] Sprinkle Vanilla 31B Q6_K",
        "tier": "32gb",
        "geom": "31b",
        "target": "target_sprinkle_q6_k",
        "drafter": "mtp_31b_q8",
        "mmproj": "mmproj_sprinkle_f16",
        "drafter_label": "Gemma 4 31B MTP head (Q8_0)",
        "spec_type": "ngram-mod,draft-mtp",
        "context": 163840,
        "kv_k": "q8_0",
        "kv_v": "nvfp4",
        "batch_size": 2048,
        "ubatch_size": 512,
        "default_profile": "gemma4-creative",
        "variant": "Sprinkle Vanilla 31B Q6_K",
        "quality_label": "Q6_K, quantized by mradermacher",
        "speed_label": "",
        "tagline": (
            "Sprinkle Vanilla, a Gemma 4 31B fine-tune for prose and dialogue, in Q6_K with the official MTP "
            "drafter."
        ),
        "why_choose": (
            "mradermacher's Q6_K quantization of p-e-r-e-g-r-i-n-e/Sprinkle-Vanilla-Gemma-4-31B. The "
            "fine-tune has no MTP head of its own, and the official Gemma 4 31B head drafts well for it."
        ),
        "best_for": (
            "Prose, editing and dialogue on a 32 GB card when weight precision matters more than context "
            "size."
        ),
        "tradeoff": (
            "The weights take 23.5 GiB, which leaves little VRAM for context. The IQ4_XS build is 7.8 GiB "
            "smaller."
        ),
    },
    "sprinkle-vanilla-iq4xs-24g": {
        "category": "finetune",
        "tone": "good",
        "short": "Sprinkle Vanilla IQ4_XS",
        "title": "Sprinkle Vanilla 31B · IQ4_XS",
        "quant_badge": "SPRINKLE IQ4",
        "label": "[24-32 GB] Sprinkle Vanilla 31B IQ4_XS",
        "tier": "24gb",
        "geom": "31b",
        "target": "target_sprinkle_iq4_xs",
        "drafter": "mtp_31b_q8",
        "mmproj": "mmproj_sprinkle_f16",
        "drafter_label": "Gemma 4 31B MTP head (Q8_0)",
        "spec_type": "ngram-mod,draft-mtp",
        "context": 262144,
        "kv_k": "q8_0",
        "kv_v": "nvfp4",
        "batch_size": 2048,
        "ubatch_size": 512,
        "default_profile": "gemma4-creative",
        "variant": "Sprinkle Vanilla 31B IQ4_XS",
        "quality_label": "IQ4_XS, quantized by mradermacher",
        "speed_label": "",
        "tagline": (
            "Sprinkle Vanilla in IQ4_XS with the official MTP drafter: 15.7 GiB of weights, sized for 24 GB "
            "cards."
        ),
        "why_choose": (
            "mradermacher's IQ4_XS quantization of the same fine-tune, paired with the official Gemma 4 31B "
            "MTP head. On 32 GB it leaves room for a very long context, vision or several slots."
        ),
        "best_for": "24 GB cards, or 32 GB cards that need a very long context.",
        "tradeoff": "4-bit weights are less precise than the Q6_K build.",
    },
    "artemis-v1.2-q4km-24g": {
        "category": "finetune",
        "tone": "accent",
        "short": "Artemis v1.2 Q4_K_M",
        "title": "Artemis 31B v1.2 · Q4_K_M",
        "quant_badge": "ARTEMIS Q4",
        "label": "[24-32 GB] Artemis 31B v1.2 Q4_K_M",
        "tier": "24gb",
        "geom": "31b",
        "target": "target_artemis_v12_q4_k_m",
        "drafter": "mtp_artemis_v12_q8",
        "mmproj": "mmproj_artemis_v12_f16",
        "drafter_label": "Artemis v1.2 MTP head (Q8_0)",
        "spec_type": "ngram-mod,draft-mtp",
        "context": 262144,
        "kv_k": "q8_0",
        "kv_v": "nvfp4",
        "batch_size": 2048,
        "ubatch_size": 512,
        "default_profile": "gemma4-creative",
        "variant": "Artemis 31B v1.2 Q4_K_M",
        "quality_label": "Q4_K_M with imatrix, quantized by bartowski",
        "speed_label": "",
        "tagline": "Artemis v1.2 in Q4_K_M with its MTP drafter, sized for 24 GB cards.",
        "why_choose": (
            "The same fine-tune and MTP head as the Q5_K_S build, 2.3 GiB smaller. That is the difference "
            "between fitting a 24 GB card or not; on 32 GB it leaves more room for context, vision or slots."
        ),
        "best_for": "Creative writing on a 24 GB card, or on 32 GB with a very long context.",
        "tradeoff": "4-bit weights are less precise than the Q5_K_S build.",
    },
    # ---- Official Gemma 4 ----
    "gemma4-31b-q4xl-32g": {
        "category": "official",
        "tone": "accent",
        "short": "31B UD-Q4_K_XL",
        "title": "Gemma 4 31B · UD-Q4_K_XL",
        "quant_badge": "31B Q4_K_XL",
        "label": "[32 GB] Gemma 4 31B UD-Q4_K_XL",
        "tier": "32gb",
        "geom": "31b",
        "target": "target_31b_q4_k_xl",
        "drafter": "mtp_31b_q8",
        "mmproj": "mmproj_31b_bf16",
        "drafter_label": "Gemma 4 31B MTP head (Q8_0)",
        "spec_type": "ngram-mod,draft-mtp",
        "context": 262144,
        "kv_k": "q8_0",
        "kv_v": "nvfp4",
        "batch_size": 2048,
        "ubatch_size": 512,
        "default_profile": "gemma4-coding",
        "variant": "Gemma 4 31B UD-Q4_K_XL",
        "quality_label": "Dynamic Q4_K_XL, quantized by unsloth",
        "speed_label": "",
        "tagline": "Google's Gemma 4 31B in unsloth's Dynamic Q4_K_XL with the official MTP drafter.",
        "why_choose": (
            "unsloth's Dynamic quantization picks the precision per tensor instead of using 4 bits "
            "everywhere. At 17.5 GiB the model leaves room for a very long context on a 32 GB card."
        ),
        "best_for": "Coding, agents with tool calling and general use on a 32 GB card.",
        "tradeoff": "UD-Q5_K_XL keeps more weight precision and leaves less room for context.",
    },
    "gemma4-31b-q5xl-32g": {
        "category": "official",
        "tone": "good",
        "short": "31B UD-Q5_K_XL",
        "title": "Gemma 4 31B · UD-Q5_K_XL",
        "quant_badge": "31B Q5_K_XL",
        "label": "[32 GB] Gemma 4 31B UD-Q5_K_XL",
        "tier": "32gb",
        "geom": "31b",
        "target": "target_31b_q5_k_xl",
        "drafter": "mtp_31b_q8",
        "mmproj": "mmproj_31b_bf16",
        "drafter_label": "Gemma 4 31B MTP head (Q8_0)",
        "spec_type": "ngram-mod,draft-mtp",
        "context": 262144,
        "kv_k": "q8_0",
        "kv_v": "nvfp4",
        "batch_size": 2048,
        "ubatch_size": 512,
        "default_profile": "gemma4-coding",
        "variant": "Gemma 4 31B UD-Q5_K_XL",
        "quality_label": "Dynamic Q5_K_XL, quantized by unsloth",
        "speed_label": "",
        "tagline": "Gemma 4 31B in unsloth's Dynamic Q5_K_XL with the official MTP drafter.",
        "why_choose": (
            "The 5-bit build of the official model: 20.4 GiB of weights, 2.9 GiB more than UD-Q4_K_XL."
        ),
        "best_for": "Work where weight precision matters more than context size, on a 32 GB card.",
        "tradeoff": "Less room for context than UD-Q4_K_XL.",
    },
    "gemma4-31b-qat-24g": {
        "category": "official",
        "tone": "accent",
        "short": "31B Google QAT",
        "title": "Gemma 4 31B · Google QAT Q4_0",
        "quant_badge": "31B QAT Q4",
        "label": "[24-32 GB] Gemma 4 31B Google QAT Q4_0",
        "tier": "24gb",
        "geom": "31b",
        "target": "target_31b_qat_q4_0",
        "drafter": "mtp_31b_qat_q8",
        "mmproj": "mmproj_31b_bf16",
        "drafter_label": "Gemma 4 31B QAT MTP head (Q8_0)",
        "spec_type": "ngram-mod,draft-mtp",
        "context": 262144,
        "kv_k": "q8_0",
        "kv_v": "nvfp4",
        "batch_size": 2048,
        "ubatch_size": 512,
        "default_profile": "gemma4-coding",
        "variant": "Gemma 4 31B QAT Q4_0",
        "quality_label": "Q4_0, quantization-aware trained and published by Google",
        "speed_label": "",
        "tagline": (
            "Google's quantization-aware-trained Q4_0 build of Gemma 4 31B with the matching QAT MTP drafter."
        ),
        "why_choose": (
            "Google trained this checkpoint for 4-bit weights and publishes the GGUF itself. At 16.4 GiB it "
            "is the smallest 31B build in the catalog. It needs the MTP head made for the QAT weights: the "
            "regular 31B head drafts poorly for it."
        ),
        "best_for": "24 GB cards, or 32 GB cards that want the most room for context, vision or slots.",
        "tradeoff": "Q4_0 is a plain 4-bit format; the quantization-aware training is what makes up for it.",
    },
    "gemma4-26b-a4b-q6k-32g": {
        "category": "official",
        "tone": "good",
        "short": "26B-A4B UD-Q6_K_XL",
        "title": "Gemma 4 26B-A4B · UD-Q6_K_XL",
        "quant_badge": "26B MoE Q6",
        "label": "[32 GB] Gemma 4 26B-A4B (MoE) UD-Q6_K_XL",
        "tier": "32gb",
        "geom": "26b-a4b",
        "target": "target_26b_q6_k_xl",
        "drafter": "mtp_26b_q8",
        "mmproj": "mmproj_26b_bf16",
        "drafter_label": "Gemma 4 26B-A4B MTP head (Q8_0)",
        "spec_type": "ngram-mod,draft-mtp",
        "context": 262144,
        "kv_k": "f16",
        "kv_v": "f16",
        "batch_size": 4096,
        "ubatch_size": 1024,
        "default_profile": "gemma4-coding",
        "variant": "Gemma 4 26B-A4B UD-Q6_K_XL",
        "quality_label": "Dynamic Q6_K_XL, quantized by unsloth",
        "speed_label": "",
        "tagline": (
            "Gemma 4 26B-A4B, the mixture-of-experts model, in unsloth's Dynamic Q6_K_XL with the official "
            "MTP drafter."
        ),
        "why_choose": (
            "A mixture-of-experts model: each token runs through about 4B of its 26B parameters. It has 5 "
            "global attention layers with 2 KV heads each, so a context token costs about a quarter of the KV"
            " cache that the 31B model needs."
        ),
        "best_for": "Fast agent loops, several slots and very long contexts on a 32 GB card.",
        "tradeoff": (
            "It is a different model from the dense 31B. Compare the answers for your task before you switch."
        ),
    },
    "gemma4-26b-a4b-q4xl-24g": {
        "category": "official",
        "tone": "good",
        "short": "26B-A4B UD-Q4_K_XL",
        "title": "Gemma 4 26B-A4B · UD-Q4_K_XL",
        "quant_badge": "26B MoE Q4",
        "label": "[24 GB] Gemma 4 26B-A4B (MoE) UD-Q4_K_XL",
        "tier": "24gb",
        "geom": "26b-a4b",
        "target": "target_26b_q4_k_xl",
        "drafter": "mtp_26b_q8",
        "mmproj": "mmproj_26b_bf16",
        "drafter_label": "Gemma 4 26B-A4B MTP head (Q8_0)",
        "spec_type": "ngram-mod,draft-mtp",
        "context": 262144,
        "kv_k": "f16",
        "kv_v": "f16",
        "batch_size": 2048,
        "ubatch_size": 512,
        "default_profile": "gemma4-coding",
        "variant": "Gemma 4 26B-A4B UD-Q4_K_XL",
        "quality_label": "Dynamic Q4_K_XL, quantized by unsloth",
        "speed_label": "",
        "tagline": (
            "Gemma 4 26B-A4B in unsloth's Dynamic Q4_K_XL with the official MTP drafter, sized for 24 GB "
            "cards."
        ),
        "why_choose": (
            "A mixture-of-experts model: each token runs through about 4B of its 26B parameters. It has 5 "
            "global attention layers with 2 KV heads each, so a context token costs about a quarter of the KV"
            " cache that the 31B model needs."
        ),
        "best_for": "Agent loops and long contexts on a 24 GB card.",
        "tradeoff": "4-bit weights are less precise than the UD-Q6_K_XL build.",
    },
    "gemma4-26b-a4b-iq3-16g": {
        "category": "official",
        "tone": "good",
        "short": "26B-A4B UD-IQ3_XXS",
        "title": "Gemma 4 26B-A4B · UD-IQ3_XXS",
        "quant_badge": "26B MoE IQ3",
        "label": "[16 GB] Gemma 4 26B-A4B (MoE) UD-IQ3_XXS",
        "tier": "16gb",
        "geom": "26b-a4b",
        "target": "target_26b_iq3_xxs",
        "drafter": "mtp_26b_q8",
        "mmproj": "mmproj_26b_bf16",
        "drafter_label": "Gemma 4 26B-A4B MTP head (Q8_0)",
        "spec_type": "ngram-mod,draft-mtp",
        "context": 131072,
        "kv_k": "f16",
        "kv_v": "f16",
        "batch_size": 2048,
        "ubatch_size": 512,
        "default_profile": "gemma4-coding",
        "variant": "Gemma 4 26B-A4B UD-IQ3_XXS",
        "quality_label": "Dynamic IQ3_XXS, quantized by unsloth",
        "speed_label": "",
        "tagline": (
            "Gemma 4 26B-A4B in unsloth's Dynamic IQ3_XXS with the official MTP drafter, sized for 16 GB "
            "cards."
        ),
        "why_choose": (
            "A mixture-of-experts model: each token runs through about 4B of its 26B parameters. It has 5 "
            "global attention layers with 2 KV heads each, so a context token costs about a quarter of the KV"
            " cache that the 31B model needs."
        ),
        "best_for": "16 GB cards that want the larger model and a long context.",
        "tradeoff": (
            "3-bit weights lose noticeable precision. Gemma 4 12B Q8_0 is the 16 GB alternative with 8-bit "
            "weights."
        ),
    },
    "gemma4-12b-q8-16g": {
        "category": "official",
        "tone": "accent",
        "short": "12B Q8_0",
        "title": "Gemma 4 12B · Q8_0",
        "quant_badge": "12B Q8_0",
        "label": "[16 GB] Gemma 4 12B Q8_0",
        "tier": "16gb",
        "geom": "12b",
        "target": "target_12b_q8_0",
        "drafter": "mtp_12b_q8",
        "mmproj": "mmproj_12b_bf16",
        "drafter_label": "Gemma 4 12B MTP head (Q8_0)",
        "spec_type": "ngram-mod,draft-mtp",
        "context": 131072,
        "kv_k": "f16",
        "kv_v": "f16",
        "batch_size": 2048,
        "ubatch_size": 512,
        "default_profile": "gemma4-balanced",
        "variant": "Gemma 4 12B Q8_0",
        "quality_label": "Q8_0, quantized by unsloth",
        "speed_label": "",
        "tagline": "Gemma 4 12B in Q8_0 with the official MTP drafter, for 16 GB cards.",
        "why_choose": (
            "The 12B model has one KV head per global layer, so a context token costs about a fifth of the KV"
            " cache that the 31B model needs. That leaves room for 8-bit weights and a long context in 16 GB."
        ),
        "best_for": "General use on a 16 GB card.",
        "tradeoff": "A smaller model than 26B-A4B or 31B.",
    },
    "gemma4-12b-q4xl-12g": {
        "category": "official",
        "tone": "accent",
        "short": "12B UD-Q4_K_XL",
        "title": "Gemma 4 12B · UD-Q4_K_XL",
        "quant_badge": "12B Q4_K_XL",
        "label": "[12 GB] Gemma 4 12B UD-Q4_K_XL",
        "tier": "12gb",
        "geom": "12b",
        "target": "target_12b_q4_k_xl",
        "drafter": "mtp_12b_q8",
        "mmproj": "mmproj_12b_bf16",
        "drafter_label": "Gemma 4 12B MTP head (Q8_0)",
        "spec_type": "ngram-mod,draft-mtp",
        "context": 131072,
        "kv_k": "f16",
        "kv_v": "f16",
        "batch_size": 2048,
        "ubatch_size": 512,
        "default_profile": "gemma4-balanced",
        "variant": "Gemma 4 12B UD-Q4_K_XL",
        "quality_label": "Dynamic Q4_K_XL, quantized by unsloth",
        "speed_label": "",
        "tagline": "Gemma 4 12B in unsloth's Dynamic Q4_K_XL with the official MTP drafter, for 12 GB cards.",
        "why_choose": (
            "6.9 GiB of weights plus the MTP head fit a 12 GB card with a context of 128K or more. It also "
            "runs well on a second GPU next to a larger model on the first."
        ),
        "best_for": "12 GB cards, or a second GPU.",
        "tradeoff": "A smaller model than 26B-A4B or 31B, with 4-bit weights.",
    },
    "gemma4-e4b-q8-12g": {
        "category": "official",
        "tone": "good",
        "short": "E4B Q8_0",
        "title": "Gemma 4 E4B · Q8_0",
        "quant_badge": "E4B Q8_0",
        "label": "[8-12 GB] Gemma 4 E4B Q8_0",
        "tier": "12gb",
        "geom": "e4b",
        "target": "target_e4b_q8_0",
        "drafter": "mtp_e4b_q8",
        "mmproj": "mmproj_e4b_bf16",
        "drafter_label": "Gemma 4 E4B MTP head (Q8_0)",
        "spec_type": "ngram-mod,draft-mtp",
        "context": 131072,
        "kv_k": "f16",
        "kv_v": "f16",
        "batch_size": 2048,
        "ubatch_size": 512,
        "default_profile": "gemma4-fast",
        "variant": "Gemma 4 E4B Q8_0",
        "quality_label": "Q8_0, quantized by unsloth",
        "speed_label": "",
        "tagline": "Gemma 4 E4B, the small model of the family, in Q8_0 with its MTP drafter.",
        "why_choose": (
            "About 2.8 GiB of the 7.6 GiB file is a per-layer embedding table that llama.cpp keeps in system "
            "RAM, so the model needs less VRAM than its file size suggests."
        ),
        "best_for": "8 to 12 GB cards, quick chat and tool use.",
        "tradeoff": "The smallest model in the catalog. Its context is limited to 131K.",
    },
    # ---- Abliterated ----
    "heretic-31b-q5km-32g": {
        "category": "uncensored",
        "tone": "sub",
        "short": "Heretic 31B Q5_K_M",
        "title": "Gemma 4 31B Heretic · Q5_K_M",
        "quant_badge": "HERETIC 31B Q5",
        "label": "[32 GB] Gemma 4 31B Heretic Q5_K_M",
        "tier": "32gb",
        "geom": "31b",
        "target": "target_heretic_31b_q5_k_m",
        "drafter": "mtp_31b_q8",
        "mmproj": "mmproj_31b_bf16",
        "drafter_label": "Gemma 4 31B MTP head (Q8_0)",
        "spec_type": "ngram-mod,draft-mtp",
        "context": 262144,
        "kv_k": "q8_0",
        "kv_v": "nvfp4",
        "batch_size": 2048,
        "ubatch_size": 512,
        "default_profile": "gemma4-creative",
        "variant": "Gemma 4 31B Heretic Q5_K_M",
        "quality_label": "Q5_K_M, published by llmfan46",
        "speed_label": "",
        "tagline": (
            "llmfan46's Heretic, an abliterated Gemma 4 31B that refuses less, in Q5_K_M with the official "
            "MTP drafter."
        ),
        "why_choose": (
            "Abliteration removes the refusal direction from the weights without further training, so the "
            "model stays close to the original and the official 31B MTP head still drafts for it."
        ),
        "best_for": "Work where the refusals of the original model get in the way, on a 32 GB card.",
        "tradeoff": "Abliteration can change other answers too. The official model is the reference.",
    },
    "heretic-31b-q4km-24g": {
        "category": "uncensored",
        "tone": "sub",
        "short": "Heretic 31B Q4_K_M",
        "title": "Gemma 4 31B Heretic · Q4_K_M",
        "quant_badge": "HERETIC 31B Q4",
        "label": "[24-32 GB] Gemma 4 31B Heretic Q4_K_M",
        "tier": "24gb",
        "geom": "31b",
        "target": "target_heretic_31b_q4_k_m",
        "drafter": "mtp_31b_q8",
        "mmproj": "mmproj_31b_bf16",
        "drafter_label": "Gemma 4 31B MTP head (Q8_0)",
        "spec_type": "ngram-mod,draft-mtp",
        "context": 262144,
        "kv_k": "q8_0",
        "kv_v": "nvfp4",
        "batch_size": 2048,
        "ubatch_size": 512,
        "default_profile": "gemma4-creative",
        "variant": "Gemma 4 31B Heretic Q4_K_M",
        "quality_label": "Q4_K_M, published by llmfan46",
        "speed_label": "",
        "tagline": "Heretic 31B in Q4_K_M with the official MTP drafter, sized for 24 GB cards.",
        "why_choose": "The same abliterated model as the Q5_K_M build, about 3 GiB smaller.",
        "best_for": "24 GB cards, or 32 GB cards with a very long context.",
        "tradeoff": "4-bit weights are less precise than the Q5_K_M build.",
    },
    "heretic-26b-a4b-q6k-32g": {
        "category": "uncensored",
        "tone": "sub",
        "short": "Heretic 26B-A4B Q6_K",
        "title": "Gemma 4 26B-A4B Heretic · Q6_K",
        "quant_badge": "HERETIC MoE Q6",
        "label": "[32 GB] Gemma 4 26B-A4B (MoE) Heretic Q6_K",
        "tier": "32gb",
        "geom": "26b-a4b",
        "target": "target_heretic_26b_q6_k",
        "drafter": "mtp_26b_q8",
        "mmproj": "mmproj_26b_bf16",
        "drafter_label": "Gemma 4 26B-A4B MTP head (Q8_0)",
        "spec_type": "ngram-mod,draft-mtp",
        "context": 262144,
        "kv_k": "f16",
        "kv_v": "f16",
        "batch_size": 4096,
        "ubatch_size": 1024,
        "default_profile": "gemma4-creative",
        "variant": "Gemma 4 26B-A4B Heretic Q6_K",
        "quality_label": "Q6_K, published by llmfan46",
        "speed_label": "",
        "tagline": "llmfan46's abliterated Gemma 4 26B-A4B in Q6_K with the official MTP drafter.",
        "why_choose": (
            "A mixture-of-experts model: each token runs through about 4B of its 26B parameters. It has 5 "
            "global attention layers with 2 KV heads each, so a context token costs about a quarter of the KV"
            " cache that the 31B model needs."
        ),
        "best_for": "Fast sessions with fewer refusals and long contexts on a 32 GB card.",
        "tradeoff": "A different model from the dense 31B, and abliteration can change other answers too.",
    },
}

SPEC_EXPLAINED: dict[str, str] = {
    "ngram-mod,draft-mtp": (
        "Two drafters work together. ngram-mod proposes text that already stands in the prompt, which makes edits "
        "and quotes very fast and needs no VRAM. For everything else the MTP head drafts a few tokens per round. "
        "The model checks every drafted token, so the output does not change."
    ),
    "draft-mtp": (
        "The MTP head drafts a few tokens per round and the model checks them, so the output does not change. "
        "The head needs its file size plus 0.1 to 0.7 GiB of VRAM, depending on the context."
    ),
    "draft-dflash": (
        "The DFlash drafter proposes a block of tokens per round. It is faster than MTP on code and slower on prose, "
        "and needs about 3 GiB of VRAM."
    ),
    "ngram-mod": (
        "ngram-mod proposes text that already stands in the prompt. That speeds up edits and quotes and needs no VRAM; "
        "other text decodes at the model's normal speed. An MTP drafter can be added in Settings."
    ),
    "none": "Speculative decoding is off. Every token is one forward pass of the model.",
}

VALID_BACKENDS = ("auto", "cuda", "vulkan", "rocm")
MIN_SUPPORTED_GPU_MIB = 7_500  # Gemma 4 E4B / 12B Q4 fits comfortably on 8-12+ GB GPUs


def is_blackwell(card: dict | None) -> bool:
    if not card or not card.get("name"):
        return False
    return bool(_BLACKWELL_RE.search(card["name"]))


def has_fp4(card: dict | None) -> bool:
    """True when NVFP4 is the 4-bit KV format for this card: an RTX 50 card on an engine that stores NVFP4.

    A caller that knows the engine sets `card["nvfp4"] = False` when llama-server has no NVFP4 KV cache
    (stock builds, Linux, Vulkan). The 4-bit format is then Q4_0, which has the same size.
    """
    return is_blackwell(card) and bool(card.get("nvfp4", True))


def gpu_vram_tier(mem_total_mib: float | None) -> str:
    if not mem_total_mib:
        return "32gb"
    if mem_total_mib >= 28000:
        return "32gb"
    if mem_total_mib >= 22000:
        return "24gb"
    if mem_total_mib >= 14500:
        return "16gb"
    return "12gb"


def is_local_drive(root: str) -> bool:
    if os.name != "nt":
        return True
    try:
        import ctypes
        return ctypes.windll.kernel32.GetDriveTypeW(root) == 3  # DRIVE_FIXED
    except Exception:
        return True


def default_scan_dirs() -> list[str]:
    """Auto-discover common existing local LLM libraries (read-only scan, zero file copies)."""
    candidates: list[Path] = []
    if os.name == "nt":
        for letter in string.ascii_uppercase[2:]:
            root = f"{letter}:\\"
            if not is_local_drive(root):
                continue
            for sub in ("GemmaStation\\models", "AI\\llm", "AI\\models", "LLM", "models"):
                candidates.append(Path(root + sub))
        home = Path(os.environ.get("USERPROFILE") or str(Path.home()))
        local = Path(os.environ.get("LOCALAPPDATA") or str(home / "AppData" / "Local"))
        candidates.append(local / "llama.cpp")
    else:
        home = Path.home()
        candidates.extend([home / "models", home / "AI" / "llm", home / ".cache" / "llama.cpp"])
    candidates.extend([
        home / ".lmstudio" / "models",
        home / ".cache" / "lm-studio" / "models",
        home / ".cache" / "huggingface" / "hub",
    ])
    found: list[str] = []
    seen: set[str] = set()
    for p in candidates:
        if p.is_dir():
            s = str(p.resolve())
            if s.lower() not in seen:
                seen.add(s.lower())
                found.append(s)
    return found


def suggest_models_dir(config: Config) -> str:
    """Default folder for GGUF downloads: explicit config, existing local library, or largest local drive."""
    if config.models_dir:
        return config.models_dir
    if not installer.is_packaged():
        return str(app_dir() / "models")
    if os.name != "nt":
        return str(data_dir() / "models")
    best, free = "C", -1
    for letter in string.ascii_uppercase[2:]:
        root = f"{letter}:\\"
        if not is_local_drive(root):
            continue
        try:
            usage = shutil.disk_usage(root)
        except OSError:
            continue
        if usage.free > free:
            best, free = letter, usage.free
    return f"{best}:\\GemmaStation\\models"


def recommended_preset(
    mem_total_mib: float | None,
    card: dict | None = None,
    library: LocalLibrary | None = None,
) -> str:
    """Default preset for the detected GPU. A featured preset that is already on disk wins."""
    tier = gpu_vram_tier(mem_total_mib)
    if library is not None and tier == "32gb":
        art_t = ARTIFACTS["target_artemis_v12_q5_k_s"]
        art_d = ARTIFACTS["mtp_artemis_v12_q8"]
        if (
            library.find_file_match(art_t["local"], art_t["bytes"]) is not None
            and library.find_file_match(art_d["local"], art_d["bytes"]) is not None
        ):
            return "artemis-v1.2-q5ks-32g"
    if tier == "32gb":
        return "gemma4-31b-q4xl-32g"
    if tier == "24gb":
        return "gemma4-31b-qat-24g"
    if tier == "16gb":
        return "gemma4-12b-q8-16g"
    return "gemma4-12b-q4xl-12g"


def resolve_backend(requested: str, card: dict | None) -> str:
    if requested != "auto":
        return requested
    if card:
        name = (card.get("name") or "").lower()
        source = (card.get("source") or "").lower()
        if "nvidia" in name or "geforce" in name or "rtx" in name or "quadro" in name or source == "nvidia-smi":
            return "cuda"
    return "vulkan"


def auto_spec_for(drafter_spec: str) -> str:
    """Speculative mode that Auto uses for a drafter of the given type."""
    return AUTO_MTP_SPEC if drafter_spec == "draft-mtp" else drafter_spec


def artifact_filenames(art: dict) -> tuple[str, ...]:
    """Names an artifact can have on disk: the station's own name and the name in its repository."""
    remote = Path(art["remote"]).name
    return (art["local"],) if remote == art["local"] else (art["local"], remote)


# Presets that were removed; a saved configuration that still names one loads its replacement.
PRESET_ALIASES: dict[str, str] = {
    "artemis-v1.2-q5ks-bf16mtp-32g": "artemis-v1.2-q5ks-32g",
}

CATEGORY_LABELS: dict[str, str] = {"finetune": "Fine-tune", "official": "Official", "uncensored": "Uncensored"}


# ---- Gemma 4 geometry, KV cache and VRAM fit ----

def geometry_for_preset(preset_id: str, local_meta: dict | None = None) -> Gemma4Geometry:
    """Return exact Gemma4Geometry for a curated preset or a dynamically discovered local GGUF."""
    if local_meta and isinstance(local_meta.get("geometry"), dict):
        g = local_meta["geometry"]
        return Gemma4Geometry(
            family=str(g.get("family") or "Gemma 4"),
            embedding_length=int(g.get("embedding_length") or 5376),
            block_count=int(g.get("block_count") or 60),
            context_length=int(g.get("context_length") or 262_144),
            n_full_kv_layers=int(g.get("n_full_kv_layers") or 10),
            n_swa_kv_layers=int(g.get("n_swa_kv_layers") or 50),
            full_kv_heads=int(g.get("full_kv_heads") or 4),
            swa_kv_heads=int(g.get("swa_kv_heads") or 16),
            head_dim_full=int(g.get("head_dim_full") or 512),
            head_dim_swa=int(g.get("head_dim_swa") or 256),
            sliding_window=int(g.get("sliding_window") or 1024),
            shared_kv_layers=int(g.get("shared_kv_layers") or 0),
            expert_count=int(g.get("expert_count") or 0),
            expert_used_count=int(g.get("expert_used_count") or 0),
            cpu_only_bytes=int(g.get("cpu_only_bytes") or 0),
        )
    if preset_id in PRESETS:
        key = PRESETS[preset_id].get("geom", "31b")
        return KNOWN_GEOMETRIES.get(key, KNOWN_GEOMETRIES["31b"])
    return KNOWN_GEOMETRIES["31b"]


def kv_bytes_per_token(
    geom: Gemma4Geometry,
    kv_k: str,
    kv_v: str,
    *,
    include_f16_extra: bool = True,
    ubatch_size: int = 512,
) -> int:
    """VRAM bytes one context token costs: global-layer KV, F16 scratch and attention mask.

    Gemma 4 keeps full-context KV only for its global layers. FlashAttention with head_dim 512
    dequantizes one layer of K and V to F16 at a time, and the attention mask is n_ubatch x n_ctx
    in F16; both grow with the context, so they are counted here and not in the fixed runtime.
    """
    bpe_k = KV_BYTES_PER_ELEMENT.get(kv_k, 1.0625)
    bpe_v = KV_BYTES_PER_ELEMENT.get(kv_v, 0.5625)
    elems_per_side = geom.n_full_kv_layers * geom.full_kv_heads * geom.head_dim_full
    linear_kv = int(round(elems_per_side * (bpe_k + bpe_v)))
    extra = 0
    if include_f16_extra:
        if geom.head_dim_full > 256:
            one_layer_f16 = geom.full_kv_heads * geom.head_dim_full * 2
            if kv_k != "f16":
                extra += one_layer_f16
            if kv_v != "f16":
                extra += one_layer_f16
        extra += MASK_BYTES_PER_UBATCH_ROW * max(256, int(ubatch_size))
    return linear_kv + extra


def swa_cells(geom: Gemma4Geometry, slots: int = 1, ubatch_size: int = 512) -> int:
    """Cells llama.cpp allocates per sliding-window layer: one window per slot plus one ubatch."""
    return geom.sliding_window * max(1, int(slots)) + max(256, int(ubatch_size))


def swa_fixed_gib(
    geom: Gemma4Geometry,
    kv_k: str,
    kv_v: str,
    batch_size: int = 2048,
    slots: int = 1,
    ubatch_size: int = 512,
) -> float:
    """VRAM of the sliding-window KV cache, which does not grow with the context.

    `batch_size` is accepted for older callers and not used: the allocation follows the ubatch.
    """
    bpe_k = KV_BYTES_PER_ELEMENT.get(kv_k, 1.0625)
    bpe_v = KV_BYTES_PER_ELEMENT.get(kv_v, 0.5625)
    per_cell = geom.n_swa_kv_layers * geom.swa_kv_heads * geom.head_dim_swa * (bpe_k + bpe_v)
    return swa_cells(geom, slots, ubatch_size) * per_cell / (1024 ** 3)


def estimate_kv_gib(
    geom: Gemma4Geometry,
    context: int,
    kv_k: str,
    kv_v: str,
    *,
    slots: int = 1,
    unified: bool = True,
    batch_size: int = 2048,
    ubatch_size: int = 512,
) -> float:
    """VRAM that depends on the KV choice: global KV, its scratch and mask, and the sliding-window cache."""
    bpt = kv_bytes_per_token(geom, kv_k, kv_v, ubatch_size=ubatch_size)
    mult = 1 if unified else max(1, slots)
    linear_gib = (context * mult * bpt) / (1024 ** 3)
    return linear_gib + swa_fixed_gib(geom, kv_k, kv_v, slots=slots, ubatch_size=ubatch_size)


def kv_for_card(kv_k: str, kv_v: str, card: dict | None) -> tuple[str, str]:
    """Swap NVFP4 KV for Q4_0 on GPUs without Blackwell's FP4 path and on engines without NVFP4.

    Both take 0.5625 bytes per element. NVFP4 is the fastest format on an RTX 5090; on an
    RTX 3080 Ti it decodes at about half the speed of Q4_0 (42 vs 79 tok/s, Gemma 4 12B).
    """
    if card is None or has_fp4(card):
        return kv_k, kv_v
    return ("q4_0" if kv_k == "nvfp4" else kv_k), ("q4_0" if kv_v == "nvfp4" else kv_v)


def parse_kv_cache(kv_cache: str, default_k: str, default_v: str) -> tuple[str, str]:
    if kv_cache and kv_cache != "auto" and "/" in kv_cache:
        k, v = kv_cache.split("/", 1)
        if k in KV_BYTES_PER_ELEMENT and v in KV_BYTES_PER_ELEMENT:
            return k, v
    return default_k, default_v


# The pairs Auto steps through, most precise first. FP8 is not among them: on an RTX 50 card it breaks the
# MTP drafter (docs/BENCHMARKS.md), and it saves only 6 % of KV memory against Q8_0.
KV_STEPS_FP4: tuple[tuple[str, str], ...] = (("f16", "f16"), ("q8_0", "q8_0"), ("q8_0", "nvfp4"), ("nvfp4", "nvfp4"))
KV_STEPS_STOCK: tuple[tuple[str, str], ...] = (("f16", "f16"), ("q8_0", "q8_0"), ("q8_0", "q4_0"), ("q4_0", "q4_0"))


def kv_steps(kv_k: str, kv_v: str, fp4: bool | None = None) -> list[tuple[str, str]]:
    """The smaller KV pairs below a pair, largest first.

    Auto steps down through them until the wanted context fits: context comes before KV precision.
    `fp4` picks the 4-bit format: NVFP4 on RTX 50 cards, Q4_0 elsewhere. None reads it off the pair.
    """
    def size(pair: tuple[str, str]) -> float:
        return KV_BYTES_PER_ELEMENT.get(pair[0], 2.0) + KV_BYTES_PER_ELEMENT.get(pair[1], 2.0)

    if fp4 is None:
        fp4 = "nvfp4" in (kv_k, kv_v)
    steps = KV_STEPS_FP4 if fp4 else KV_STEPS_STOCK
    return [pair for pair in steps if size(pair) < size((kv_k, kv_v))]


def breaks_mtp_drafter(kv_k: str, kv_v: str, card: dict | None) -> bool:
    """FP8 KV on a card that stores it natively (RTX 50): the MTP head then accepts 5-40 % of its drafts
    instead of 30-100 %, and decoding falls to the speed without a drafter or below it."""
    return "f8_e4m3" in (kv_k, kv_v) and is_blackwell(card)


# F16 KV bytes per context token below which a model counts as small-KV: 26B-A4B 21.5 K, 12B and E4B
# 17.4 K, against 82.9 K for the dense 31B and 99.3 K for the 37B.
SMALL_KV_F16_BYTES = 40_000


def has_small_kv(geom: Gemma4Geometry) -> bool:
    """True for the models whose KV cache is small per token (26B-A4B, 12B, E4B, E2B)."""
    return kv_bytes_per_token(geom, "f16", "f16") < SMALL_KV_F16_BYTES


def recommend_kv_for_local(weight_bytes: int, geom: Gemma4Geometry, card: dict | None = None) -> tuple[str, str]:
    """The KV pair Auto starts from for a local Gemma 4 GGUF. The fit steps down from it (`kv_steps`).

    Small-KV models start at F16: it is exact, decodes 8-15 % faster than the quantized formats on the
    26B-A4B and costs 0.5 GiB more per 65K tokens (docs/BENCHMARKS.md). The dense 31B and 37B start at
    Q8_0 keys with 4-bit values: their F16 cache costs 5 GiB per 65K tokens, read prompts 9-36 % slower
    in the measurements and decoded faster in one run and slower in another.
    """
    if has_small_kv(geom):
        return ("f16", "f16")
    return ("q8_0", "nvfp4") if has_fp4(card) else ("q8_0", "q4_0")


def default_batch_sizes(preset: dict | None, geom: Gemma4Geometry) -> tuple[int, int]:
    """Batch and micro-batch a start asks for, before `effective_batch_sizes` checks the headroom.

    The fit and the llama-server command both start from this pair, so the plan counts the same
    micro-batch the server allocates (its attention mask is n_ubatch x n_ctx).
    """
    if preset:
        return int(preset.get("batch_size", 2048)), int(preset.get("ubatch_size", 512))
    return (4096, 1024) if geom.is_moe else (2048, 512)


def effective_batch_sizes(
    weight_bytes: int,
    geom: Gemma4Geometry,
    free_mib: float | None = None,
    preset_b: int = 2048,
    preset_ub: int = 512,
) -> tuple[int, int]:
    """Choose safe batch/ubatch sizes: step ub=1024 -> 512 when VRAM headroom is tight (< 7 GiB)."""
    b = max(512, int(preset_b or 2048))
    ub = max(256, int(preset_ub or 512))
    if free_mib is not None and ub > 512:
        spare_gib = free_mib / 1024.0 - weight_bytes / (1024 ** 3)
        if spare_gib < 7.5:
            return min(b, 2048), 512
    return b, ub


def runtime_gib(geom: Gemma4Geometry, ubatch_size: int = 512, card_total_mib: float | None = None) -> float:
    """Runtime VRAM that neither the weights nor the KV cache explain.

    Measured on two cards, it is the same for every Gemma 4 size and grows with the card's memory:
    about 0.37 GiB on an RTX 3080 Ti (12 GB) and 0.65 GiB on an RTX 5090 (32 GB).
    """
    card_gib = (float(card_total_mib) / 1024.0) if card_total_mib else RUNTIME_CARD_DEFAULT_GIB
    extra_ubatch = max(0.0, max(256, int(ubatch_size)) / 512.0 - 1.0)
    width = geom.embedding_length / 1024.0
    return RUNTIME_BASE_GIB + RUNTIME_CARD_FRACTION * card_gib + RUNTIME_UBATCH_GIB * width * extra_ubatch


def fixed_vram_gib(
    weight_bytes: int,
    geom: Gemma4Geometry,
    *,
    drafter_bytes: int = 0,
    drafter_type: str = "",
    mmproj_bytes: int = 0,
    vision: bool = False,
    slots: int = 1,
    ubatch_size: int = 512,
    card_total_mib: float | None = None,
) -> float:
    """VRAM that does not depend on context or KV format: weights, drafter, vision and runtime, in GiB."""
    runtime = runtime_gib(geom, ubatch_size, card_total_mib)
    # E2B/E4B keep their per-layer token embeddings in host RAM, so that part of the file needs no VRAM.
    total_bytes = max(0, int(weight_bytes) - int(geom.cpu_only_bytes))
    if drafter_bytes > 0:
        total_bytes += drafter_bytes
        runtime += DRAFTER_DFLASH_GIB if "dflash" in drafter_type else DRAFTER_MTP_GIB
    if vision:
        runtime += (mmproj_bytes / (1024 ** 3) + VISION_RUNTIME_GIB) if mmproj_bytes > 0 else 1.25
    runtime += max(0, int(slots) - 1) * EXTRA_SLOT_RUNTIME_GIB
    return total_bytes / (1024 ** 3) + runtime


def drafter_bytes_per_token(
    geom: Gemma4Geometry, kv_k: str, kv_v: str, drafter_type: str = "", ubatch_size: int = 512,
) -> int:
    """VRAM bytes per context token that a drafter needs on top of its file.

    An MTP head reads the target's KV cache. Its own context holds the same per-token buffers as the
    target's: the F16 scratch for one layer of K and V, and the attention mask. Measured: 9,285 bytes
    per token on the 31B (9,216 here), 3,072 on the 12B. DFlash keeps an F16 KV cache of its own.
    """
    kind = (drafter_type or "").lower()
    if "dflash" in kind:
        return DFLASH_BYTES_PER_TOKEN
    if "mtp" not in kind:
        return 0
    cost = MASK_BYTES_PER_UBATCH_ROW * max(256, int(ubatch_size))
    if geom.head_dim_full > 256:
        cost += geom.full_kv_heads * geom.head_dim_full * 2 * (int(kv_k != "f16") + int(kv_v != "f16"))
    return cost


def split_extra(
    geom: Gemma4Geometry, kv_k: str, kv_v: str, drafter_type: str, ubatch_size: int, second_card_total_mib: float,
) -> tuple[float, int]:
    """What spreading a model over two cards costs on top of one card: (fixed GiB, bytes per token).

    llama.cpp reserves the per-token compute buffers once per card, each copy larger than on a single
    card, and the second card needs its own CUDA context. A drafter doubles its buffers the same way.
    Measured with 31B and 37B models on an RTX 5090 plus an RTX 3080 Ti (docs/VRAM.md).
    """
    buffers = kv_bytes_per_token(geom, kv_k, kv_v, ubatch_size=ubatch_size) - kv_bytes_per_token(
        geom, kv_k, kv_v, include_f16_extra=False, ubatch_size=ubatch_size
    )
    fixed = SPLIT_BASE_GIB + RUNTIME_CARD_FRACTION * float(second_card_total_mib) / 1024.0
    per_token = buffers + SPLIT_BYTES_PER_TOKEN
    if "draft-" in (drafter_type or "").lower():
        fixed += 0.03
        per_token += drafter_bytes_per_token(geom, kv_k, kv_v, "draft-mtp", ubatch_size) + SPLIT_BYTES_PER_TOKEN
    return fixed, per_token


def second_gpu_reason(fit_one: dict | None, fit_both: dict | None, target_ctx: int, context_explicit: bool) -> str:
    """Why to spread the model over two cards, or "" to stay on one.

    One card reads the prompt about 30 % faster than two, so the second card is used only when the
    model does not fit the first, when the requested context does not fit the first, or when the
    default context would fall below MIN_COMFORT_CONTEXT.
    """
    if fit_both is None:
        return ""
    if fit_one is None:
        return "The model does not fit the first card"
    one_ctx, both_ctx = int(fit_one["context"]), int(fit_both["context"])
    if both_ctx <= one_ctx:
        return ""
    if context_explicit and one_ctx < target_ctx:
        return f"The requested context of {target_ctx:,} tokens does not fit the first card ({one_ctx:,} fit)"
    if not context_explicit and one_ctx < MIN_COMFORT_CONTEXT:
        return f"Only {one_ctx:,} tokens of context fit the first card"
    return ""


def estimate_vram_gib(
    weight_bytes: int,
    geom: Gemma4Geometry,
    context: int,
    kv_k: str,
    kv_v: str,
    *,
    drafter_bytes: int = 0,
    drafter_type: str = "",
    mmproj_bytes: int = 0,
    vision: bool = False,
    slots: int = 1,
    ubatch_size: int = 512,
    card_total_mib: float | None = None,
    second_card_total_mib: float | None = None,
) -> float:
    """Total VRAM in GiB that llama-server uses for a model at a given context (docs/VRAM.md).

    With `second_card_total_mib` it is the total over both cards of a model spread over two.
    """
    fixed = fixed_vram_gib(
        weight_bytes, geom, drafter_bytes=drafter_bytes, drafter_type=drafter_type,
        mmproj_bytes=mmproj_bytes, vision=vision, slots=slots, ubatch_size=ubatch_size,
        card_total_mib=card_total_mib,
    )
    kv = estimate_kv_gib(geom, context, kv_k, kv_v, slots=slots, ubatch_size=ubatch_size)
    active_drafter = drafter_type if drafter_bytes > 0 else ""
    per_token = drafter_bytes_per_token(geom, kv_k, kv_v, active_drafter, ubatch_size)
    if second_card_total_mib:
        split_fixed, split_bpt = split_extra(geom, kv_k, kv_v, active_drafter, ubatch_size, second_card_total_mib)
        fixed += split_fixed
        per_token += split_bpt
    return fixed + kv + context * per_token / (1024 ** 3)


def drafter_tradeoff(fit_with: dict | None, fit_without: dict | None, target_ctx: int, context_explicit: bool) -> str:
    """Why to run without the drafter, or "" to keep it.

    A drafter roughly doubles decode speed and costs VRAM that would otherwise hold context. It is
    given up when the model does not fit with it, when the context the user asked for only fits
    without it, or when the default context would fall below MIN_COMFORT_CONTEXT.
    """
    if fit_without is None:
        return ""
    if fit_with is None:
        return "Not enough free VRAM for the drafter"
    with_ctx, without_ctx = int(fit_with["context"]), int(fit_without["context"])
    if without_ctx <= with_ctx:
        return ""
    if context_explicit and with_ctx < target_ctx <= without_ctx:
        return f"The requested context of {target_ctx:,} tokens only fits without the drafter ({with_ctx:,} with it)"
    if not context_explicit and with_ctx < MIN_COMFORT_CONTEXT:
        return f"With the drafter only {with_ctx:,} tokens of context fit"
    return ""


def compute_subagent_context(pool_context: int, slots: int, main_first: bool) -> tuple[int, bool]:
    if not main_first or slots <= 1 or pool_context <= 0:
        return 0, False
    half = (pool_context // 2 // FIT_STEP) * FIT_STEP
    sub_ctx = min(pool_context, max(MIN_SUBAGENT_CONTEXT, half))
    fits = pool_context >= MIN_SUBAGENT_CONTEXT * 2
    return sub_ctx, fits


def fit_context_for_model(
    free_mib: float,
    weight_bytes: int,
    geom: Gemma4Geometry,
    *,
    target_ctx: int | None = None,
    kv_k: str = "nvfp4",
    kv_v: str = "nvfp4",
    kv_explicit: bool = False,
    drafter_bytes: int = 0,
    drafter_type: str = "",
    mmproj_bytes: int = 0,
    vision: bool = False,
    slots: int = 1,
    batch_size: int = 2048,
    ubatch_size: int = 512,
    os_headroom_gib: float | None = None,
    card_total_mib: float | None = None,
    second_card_total_mib: float | None = None,
    fp4_kv: bool | None = None,
) -> dict | None:
    """Compute the largest safe Gemma 4 context window without triggering OS GPU paging.

    With `second_card_total_mib` the model is spread over two cards: `free_mib` is then the free
    memory of both, and the plan includes what the second card costs (see `split_extra`).
    """
    max_native = min(NATIVE_MAX_CONTEXT, geom.context_length or NATIVE_MAX_CONTEXT)
    wanted_ctx = min(max_native, target_ctx or max_native)
    headroom = os_headroom_gib
    if headroom is None:
        if second_card_total_mib:
            headroom = 2 * SPLIT_FIT_TARGET_MIB / 1024.0 + SPLIT_LAYER_MARGIN_GIB
        else:
            headroom = OS_HEADROOM_WIN_GIB if os.name == "nt" else OS_HEADROOM_LINUX_GIB

    b, ub = effective_batch_sizes(weight_bytes, geom, free_mib=free_mib, preset_b=batch_size, preset_ub=ubatch_size)
    fixed_gib = fixed_vram_gib(
        weight_bytes,
        geom,
        drafter_bytes=drafter_bytes,
        drafter_type=drafter_type,
        mmproj_bytes=mmproj_bytes,
        vision=vision,
        slots=slots,
        ubatch_size=ub,
        card_total_mib=card_total_mib,
    )
    active_drafter = drafter_type if drafter_bytes > 0 else ""

    def try_kv(k_type: str, v_type: str) -> dict | None:
        swa_gib = swa_fixed_gib(geom, k_type, v_type, slots=slots, ubatch_size=ub)
        split_fixed, split_bpt = (
            split_extra(geom, k_type, v_type, active_drafter, ub, second_card_total_mib)
            if second_card_total_mib else (0.0, 0)
        )
        avail_linear_gib = free_mib / 1024.0 - fixed_gib - split_fixed - swa_gib - headroom
        if avail_linear_gib <= 0:
            return None
        extra_bpt = drafter_bytes_per_token(geom, k_type, v_type, active_drafter, ub) + split_bpt
        bpt = kv_bytes_per_token(geom, k_type, v_type, ubatch_size=ub) + extra_bpt
        raw_tokens = int((avail_linear_gib * (1024 ** 3)) / (bpt * LINEAR_SAFETY))
        # A wanted context that fits is taken as it is, also when it is not a multiple of the step.
        fitted = wanted_ctx if raw_tokens >= wanted_ctx else (raw_tokens // FIT_STEP) * FIT_STEP
        if fitted < MIN_FIT_CONTEXT:
            return None
        kv_gib = estimate_kv_gib(geom, fitted, k_type, v_type, slots=slots, ubatch_size=ub) + fitted * extra_bpt / (1024 ** 3)
        return {
            "context": fitted,
            "kv_gib": round(kv_gib, 2),
            "fixed_gib": round(fixed_gib + split_fixed, 2),
            "needed_gib": round(fixed_gib + split_fixed + kv_gib + headroom, 2),
            "kv_k": k_type,
            "kv_v": v_type,
            "kv_downgraded": False,
            "batch_size": b,
            "ubatch_size": ub,
            "split": bool(second_card_total_mib),
        }

    attempt = try_kv(kv_k, kv_v)
    if kv_explicit or (attempt is not None and attempt["context"] >= wanted_ctx):
        return attempt

    # Auto: context comes before KV precision. Step down until the wanted context fits; when no format
    # holds it, the one with the most context wins.
    best = attempt
    for step_k, step_v in kv_steps(kv_k, kv_v, fp4_kv):
        smaller = try_kv(step_k, step_v)
        if smaller is None or (best is not None and smaller["context"] <= best["context"]):
            continue
        smaller["kv_downgraded"] = True
        best = smaller
        if best["context"] >= wanted_ctx:
            break
    return best


def fit_context(
    free_mib: float,
    preset_name: str,
    max_context: int | None = None,
    vision: bool = False,
    os_headroom_gib: float | None = None,
    kv_override: tuple[str, str] | None = None,
    slots: int = 1,
    spec_enabled: bool = True,
    local_meta: dict | None = None,
    drafter_meta: dict | None = None,
    mmproj_meta: dict | None = None,
    kv_explicit: bool | None = None,
    card: dict | None = None,
    second_card: dict | None = None,
) -> dict | None:
    """Fit context for either a curated preset ID or a local GGUF model.

    With `second_card` the model is spread over `card` and that card; `free_mib` is then the free
    memory of both together.

    `kv_override` is the KV pair to plan with. `kv_explicit` says whether the user chose it (then it is
    never downgraded); it defaults to "an override was given". Without an override the preset's or the
    model's default pair is used, adapted to `card` when one is passed.
    """
    explicit = (kv_override is not None) if kv_explicit is None else bool(kv_explicit)
    fp4_kv = has_fp4(card) if card else None
    card_total = float(card["mem_total"]) if (card and card.get("mem_total")) else None
    second_total = float(second_card["mem_total"]) if (second_card and second_card.get("mem_total")) else None
    if preset_name in PRESETS:
        preset = PRESETS[preset_name]
        geom = geometry_for_preset(preset_name)
        weight_bytes = ARTIFACTS[preset["target"]]["bytes"]
        drafter_key = preset.get("drafter") if spec_enabled else None
        if spec_enabled and drafter_meta:
            drafter_bytes = int(drafter_meta["bytes"])
            drafter_type = str(drafter_meta.get("spec_type") or "draft-mtp")
        elif drafter_key:
            drafter_bytes = ARTIFACTS[drafter_key]["bytes"]
            drafter_type = ARTIFACTS[drafter_key].get("spec_type", "draft-mtp")
        else:
            drafter_bytes, drafter_type = 0, ""
        mm_key = preset.get("mmproj")
        mmproj_bytes = ARTIFACTS[mm_key]["bytes"] if mm_key else (mmproj_meta["bytes"] if mmproj_meta else 0)
        kv_k, kv_v = kv_override if kv_override else kv_for_card(preset["kv_k"], preset["kv_v"], card)
        return fit_context_for_model(
            free_mib,
            weight_bytes,
            geom,
            target_ctx=max_context or preset["context"],
            kv_k=kv_k,
            kv_v=kv_v,
            kv_explicit=explicit,
            drafter_bytes=drafter_bytes,
            drafter_type=drafter_type,
            mmproj_bytes=mmproj_bytes,
            vision=vision,
            slots=slots,
            batch_size=preset.get("batch_size", 2048),
            ubatch_size=preset.get("ubatch_size", 512),
            os_headroom_gib=os_headroom_gib,
            card_total_mib=card_total,
            second_card_total_mib=second_total,
            fp4_kv=fp4_kv,
        )
    if local_meta:
        geom = geometry_for_preset(preset_name, local_meta=local_meta)
        weight_bytes = int(local_meta["bytes"])
        drafter_bytes = int(drafter_meta["bytes"]) if (spec_enabled and drafter_meta) else 0
        drafter_type = str(drafter_meta.get("spec_type") or "") if (spec_enabled and drafter_meta) else ""
        mmproj_bytes = int(mmproj_meta["bytes"]) if mmproj_meta else 0
        def_k, def_v = recommend_kv_for_local(weight_bytes, geom, card=card)
        kv_k, kv_v = kv_override if kv_override else (def_k, def_v)
        local_b, local_ub = default_batch_sizes(None, geom)
        return fit_context_for_model(
            free_mib,
            weight_bytes,
            geom,
            target_ctx=max_context or geom.context_length,
            kv_k=kv_k,
            kv_v=kv_v,
            kv_explicit=explicit,
            drafter_bytes=drafter_bytes,
            drafter_type=drafter_type,
            mmproj_bytes=mmproj_bytes,
            vision=vision,
            slots=slots,
            batch_size=local_b,
            ubatch_size=local_ub,
            os_headroom_gib=os_headroom_gib,
            card_total_mib=card_total,
            second_card_total_mib=second_total,
            fp4_kv=fp4_kv,
        )
    return None


def _pretty_local_title(meta: dict) -> tuple[str, str]:
    """Derive a clean display title and short pill label for an auto-discovered local Gemma 4 GGUF."""
    stem = Path(meta["filename"]).stem
    quant = meta.get("quant") or "GGUF"
    raw_name = str(meta.get("name") or "").strip()
    if not raw_name or raw_name.lower() in ("merged", "hf", "model"):
        # Clean filename stem (strip trailing quant suffix)
        clean = re.sub(r"[._-]+(?:UD-|i1-|AD-)?(?:Q\d_[01K](?:_[SML]|_XL)?|IQ\d_[A-Z]+|BF16|F16)$", "", stem, flags=re.I)
        clean = clean.replace("_", " ").replace("-", " ").strip()
    else:
        clean = raw_name
    clean = re.sub(r"\s+", " ", clean).strip()
    short = clean[:26].rstrip()
    if quant and quant.lower() not in short.lower():
        short = f"{short} {quant}"
    title = f"{clean} · {quant}" if quant and quant.lower() not in clean.lower() else clean
    return title, short


def _infer_local_category(meta: dict) -> str:
    low = (meta["filename"] + " " + meta.get("folder", "") + " " + meta.get("name", "")).lower()
    if any(k in low for k in ("heretic", "uncensored", "abliterated", "unbound")):
        return "uncensored"
    if any(k in low for k in ("artemis", "sprinkle", "spectre", "garnet", "scotoma", "unslop", "lora", "queen")):
        return "finetune"
    return "local"


def _infer_local_profile(meta: dict) -> str:
    low = (meta["filename"] + " " + meta.get("name", "")).lower()
    if any(k in low for k in ("artemis", "sprinkle", "spectre", "garnet", "scotoma", "unslop", "heretic")):
        return "gemma4-creative"
    return "gemma4-balanced"


def required_artifacts(
    preset_name: str,
    vision: bool = False,
    spec_enabled: bool = True,
    drafter_override: str = "",
    spec_mode: str = "auto",
) -> list[str]:
    """Catalog files a model needs, from the settings alone (no look at the disk).

    A local model needs none, except a catalog drafter picked for it. A drafter is needed only when the
    speculation mode uses one: with `ngram-mod` or `none` nothing is drafted by a head. `needed_artifacts`
    is the same list for a model whose files can be inspected; a test holds the two together.
    """
    drafts = spec_enabled and (spec_mode or "auto") not in ("none", "ngram-mod")
    picked = ARTIFACTS.get(drafter_override) if (drafts and drafter_override) else None
    if picked is not None and picked.get("role") != "drafter":
        picked = None
    if preset_name not in PRESETS:
        return [drafter_override] if picked else []
    preset = PRESETS[preset_name]
    keys = [preset["target"]]
    if drafts:
        if picked:
            width = int(picked.get("width") or 0)
            fits = not width or width == geometry_for_preset(preset_name).embedding_length
            if fits:
                keys.append(drafter_override)
        elif not drafter_override and preset.get("drafter"):
            keys.append(preset["drafter"])
    if vision and preset.get("mmproj"):
        keys.append(preset["mmproj"])
    return keys


def tailored_catalog(
    card: dict | None,
    backend: str,
    models_dir: Path | None = None,
    vision: bool = False,
    spec_enabled: bool = True,
    library: LocalLibrary | None = None,
    spec_mode: str = "auto",
    drafter_override: str = "",
) -> list[dict]:
    """Return all curated + auto-discovered local Gemma 4 models annotated and ranked for the detected GPU.

    The files a catalog model needs come from `required_artifacts`, the list the setup downloads from, so a
    card never asks for a head that the speculation mode does not use.
    """
    mem_total = float(card.get("mem_total") or 0) if card else 0.0
    mem_free = card.get("mem_free") if card else None
    tier = gpu_vram_tier(mem_total if mem_total > 0 else None)
    default_id = recommended_preset(mem_total if mem_total > 0 else None, card=card, library=library)
    gpu_total_gib = round(mem_total / 1024.0, 1) if mem_total > 0 else 32.0
    ref_total_mib = mem_total * 0.94 if mem_total > 0 else 30200.0
    engine_bytes = 660_000_000 if backend == "cuda" else 40_000_000

    tier_primary: dict[str, tuple[str, ...]] = {
        "32gb": (
            "artemis-v1.2-q5ks-32g",
            "sprinkle-vanilla-q6k-32g",
            "sprinkle-vanilla-iq4xs-24g",
            "gemma4-31b-q4xl-32g",
            "gemma4-31b-q5xl-32g",
            "gemma4-26b-a4b-q6k-32g",
            "gemma4-31b-qat-24g",
            "heretic-31b-q5km-32g",
            "heretic-26b-a4b-q6k-32g",
        ),
        "24gb": (
            "gemma4-31b-qat-24g",
            "sprinkle-vanilla-iq4xs-24g",
            "artemis-v1.2-q4km-24g",
            "gemma4-26b-a4b-q4xl-24g",
            "heretic-31b-q4km-24g",
            "gemma4-12b-q8-16g",
        ),
        "16gb": (
            "gemma4-12b-q8-16g",
            "gemma4-26b-a4b-iq3-16g",
            "gemma4-12b-q4xl-12g",
            "gemma4-e4b-q8-12g",
        ),
        "12gb": (
            "gemma4-12b-q4xl-12g",
            "gemma4-e4b-q8-12g",
        ),
    }
    primary_list = tier_primary.get(tier, tier_primary["32gb"])

    def locate_artifact(key: str) -> Path | None:
        art = ARTIFACTS[key]
        if models_dir is not None:
            p = models_dir / art["local"]
            if p.is_file() and p.stat().st_size == art["bytes"]:
                return p
        if library is not None:
            for name in artifact_filenames(art):
                hit = library.find_file_match(name, art["bytes"])
                if hit is not None:
                    return hit
        return None

    items: list[dict] = []
    claimed_paths: set[str] = set()

    # 1. Curated presets. Files that are already in the models folder or a scan folder are used in place.
    for preset_id, preset in PRESETS.items():
        geom = geometry_for_preset(preset_id)
        req_keys = required_artifacts(preset_id, vision, spec_enabled, drafter_override, spec_mode)
        head_key = next((k for k in req_keys if ARTIFACTS[k].get("role") == "drafter"), None)
        head_meta = (
            {"bytes": ARTIFACTS[head_key]["bytes"], "spec_type": ARTIFACTS[head_key].get("spec_type", "draft-mtp")}
            if head_key else None
        )
        # A head is drafted with only when the mode uses one; ngram-mod and "no drafter" need no file.
        may_draft = bool(spec_enabled and spec_mode not in ("none", "ngram-mod") and not drafter_override)

        total_model_bytes = sum(ARTIFACTS[k]["bytes"] for k in req_keys)
        missing_bytes = 0
        reused_bytes = 0
        file_rows: list[dict] = []
        target_found_path: Path | None = None
        all_ok = True
        for k in req_keys:
            art = ARTIFACTS[k]
            found = locate_artifact(k) if (models_dir is not None or library is not None) else None
            present = found is not None
            if k == preset["target"] and found is not None:
                target_found_path = found
                claimed_paths.add(str(found.resolve()).lower())
            if present:
                reused_bytes += art["bytes"]
            else:
                all_ok = False
                missing_bytes += art["bytes"]
            file_rows.append({
                "name": art["local"],
                "role": art["role"],
                "repo": art["repo"],
                "gb": round(art["bytes"] / 1e9, 2),
                "present": present,
                "local_path": str(found) if found else "",
            })
        installed = all_ok and (models_dir is not None or library is not None)

        # A preset without a drafter uses a compatible MTP head when one is already on disk.
        opp_drafter = None
        if may_draft and head_key is None and library is not None:
            t_name = ARTIFACTS[preset["target"]]["local"]
            compat_mtp = [
                d for d in library.compatible_drafters(geom.embedding_length, t_name, qat="qat" in t_name.lower())
                if d.get("spec_type") == "draft-mtp"
            ]
            if compat_mtp:
                opp_drafter = compat_mtp[0]

        drafts = bool(head_key or opp_drafter)
        fit_gpu = fit_context(
            ref_total_mib, preset_id, vision=vision, spec_enabled=drafts, drafter_meta=opp_drafter or head_meta,
            card=card,
        )
        fit_now = (
            fit_context(
                float(mem_free), preset_id, vision=vision, spec_enabled=drafts, drafter_meta=opp_drafter or head_meta,
                card=card,
            )
            if mem_free is not None
            else fit_gpu
        )
        fits_gpu = fit_gpu is not None
        fits_now = fit_now is not None

        if preset_id == default_id:
            group = "recommended"
        elif fits_gpu and preset_id in primary_list:
            group = "tailored"
        elif fits_gpu:
            group = "compact"
        else:
            group = "too_large"

        vram_weights = round(fit_gpu["fixed_gib"] if fit_gpu else fixed_vram_gib(
            ARTIFACTS[preset["target"]]["bytes"],
            geom,
            drafter_bytes=(head_meta["bytes"] if head_meta else (opp_drafter["bytes"] if opp_drafter else 0)),
            drafter_type=(opp_drafter["spec_type"] if opp_drafter else (preset.get("spec_type") or "")),
            vision=vision,
        ), 1)
        card_k, card_v = kv_for_card(preset["kv_k"], preset["kv_v"], card)
        kv_k = fit_gpu["kv_k"] if fit_gpu else card_k
        kv_v = fit_gpu["kv_v"] if fit_gpu else card_v
        vram_kv = round(fit_gpu["kv_gib"], 1) if fit_gpu else round(
            estimate_kv_gib(geom, preset["context"], kv_k, kv_v), 1
        )
        vram_total = round(vram_weights + vram_kv, 1)
        headroom = round(max(0.0, gpu_total_gib - vram_total), 1)
        denom = max(1.0, gpu_total_gib)

        if not spec_enabled or spec_mode == "none":
            spec_effective, drafter_label_eff = "none", "speculative decoding off"
        elif opp_drafter:
            spec_effective = AUTO_MTP_SPEC
            drafter_label_eff = f"{Path(opp_drafter['filename']).stem} (found on disk)"
        elif head_key:
            own_head = head_key == preset.get("drafter")
            spec_effective = preset["spec_type"] if (own_head and spec_mode == "auto") else (
                spec_mode if spec_mode != "auto" else auto_spec_for(head_meta["spec_type"])
            )
            drafter_label_eff = preset["drafter_label"] if own_head else Path(ARTIFACTS[head_key]["local"]).stem
        else:
            spec_effective, drafter_label_eff = "ngram-mod", "no MTP head (ngram-mod only)"
        drafter_why = SPEC_EXPLAINED.get(spec_effective, SPEC_EXPLAINED["none"])

        target_meta = inspect_gguf(target_found_path) if target_found_path else None
        mm_path = locate_artifact(preset["mmproj"]) if preset.get("mmproj") else None

        items.append({
            "id": preset_id,
            "source": "curated",
            "category": preset.get("category", "official"),
            "family": geom.family,
            "geometry": geom.to_dict(),
            "embedding_length": geom.embedding_length,
            "short": preset.get("short") or preset["title"].split(" · ")[0],
            "tone": preset.get("tone", "accent"),
            "title": preset["title"],
            "bytes": total_model_bytes,
            "target_bytes": ARTIFACTS[preset["target"]]["bytes"],
            "missing_bytes": missing_bytes,
            "quant_badge": preset["quant_badge"],
            "label": preset["label"],
            "badge": "Default" if preset_id == default_id else CATEGORY_LABELS.get(preset.get("category", ""), "Official"),
            "role_badge": CATEGORY_LABELS.get(preset.get("category", ""), "Official"),
            "tier": preset["tier"],
            "group": group,
            "is_default": preset_id == default_id,
            "fits_gpu": fits_gpu,
            "fits_now": fits_now,
            "context_target": preset["context"],
            "context_fit_gpu": fit_gpu["context"] if fit_gpu else None,
            "context_fit_now": fit_now["context"] if fit_now else None,
            "kv_k": kv_k,
            "kv_v": kv_v,
            "bpt_kv": kv_bytes_per_token(geom, kv_k, kv_v),
            "vram_gib": vram_weights,
            "kv_gib": vram_kv,
            "total_vram_gib": vram_total,
            "gpu_total_gib": gpu_total_gib,
            "headroom_gib": headroom,
            "vram_weights_pct": round(min(100.0, vram_weights / denom * 100.0), 1),
            "vram_kv_pct": round(min(100.0, vram_kv / denom * 100.0), 1),
            "download_gb": round((total_model_bytes + engine_bytes) / 1e9, 1),
            "model_gb": round(total_model_bytes / 1e9, 1),
            "missing_gb": round(missing_bytes / 1e9, 1),
            "reused_gb": round(reused_bytes / 1e9, 1),
            "files": file_rows,
            "installed": installed,
            "local_path": str(target_found_path) if target_found_path else "",
            "mmproj_present": mm_path is not None,
            "has_canonical_tool_fix": bool(target_meta["has_canonical_tool_fix"]) if target_meta else (preset_id.startswith("artemis")),
            "default_profile": preset.get("default_profile", "gemma4-balanced"),
            "drafter_label": drafter_label_eff,
            "drafter_why": drafter_why,
            "spec_type": spec_effective,
            "draft_n_max": DEFAULT_MTP_DRAFT_TOKENS if "mtp" in spec_effective else DEFAULT_NGRAM_DRAFT_TOKENS,
            "target_repo": ARTIFACTS[preset["target"]]["repo"],
            "quality_label": preset["quality_label"],
            "speed_label": preset.get("speed_label", ""),
            "tagline": preset["tagline"],
            "why_choose": preset["why_choose"],
            "best_for": preset["best_for"],
            "tradeoff": preset["tradeoff"],
            "note": preset["tagline"],
        })

    # 2. Local Gemma 4 GGUFs from the scan folders that no curated preset already covers.
    if library is not None:
        for meta in library.targets:
            resolved_low = meta["path"].lower()
            if resolved_low in claimed_paths:
                continue
            claimed_paths.add(resolved_low)
            lid = local_model_id(meta["path"])
            geom = geometry_for_preset(lid, local_meta=meta)
            mm = library.find_mmproj_for(meta["path"])
            compat_drafters = [
                d for d in library.compatible_drafters(geom.embedding_length, meta["filename"], qat=bool(meta.get("qat")))
                if d.get("spec_type") == "draft-mtp"
            ]
            # The best-ranked compatible MTP head that is already on disk.
            best_drafter = compat_drafters[0] if compat_drafters else None

            def_k, def_v = recommend_kv_for_local(meta["bytes"], geom, card=card)
            fit_gpu = fit_context(
                ref_total_mib, lid, vision=vision, spec_enabled=spec_enabled,
                kv_override=(def_k, def_v), kv_explicit=False, local_meta=meta, drafter_meta=best_drafter,
                mmproj_meta=mm,
            )
            fit_now = (
                fit_context(
                    float(mem_free), lid, vision=vision, spec_enabled=spec_enabled,
                    kv_override=(def_k, def_v), kv_explicit=False, local_meta=meta, drafter_meta=best_drafter,
                    mmproj_meta=mm,
                )
                if mem_free is not None
                else fit_gpu
            )
            fits_gpu = fit_gpu is not None
            fits_now = fit_now is not None
            kv_k = fit_gpu["kv_k"] if fit_gpu else def_k
            kv_v = fit_gpu["kv_v"] if fit_gpu else def_v
            vram_weights = round(
                fit_gpu["fixed_gib"] if fit_gpu else fixed_vram_gib(
                    meta["bytes"], geom,
                    drafter_bytes=best_drafter["bytes"] if (spec_enabled and best_drafter) else 0,
                    drafter_type=best_drafter.get("spec_type", "") if best_drafter else "",
                    mmproj_bytes=mm["bytes"] if mm else 0,
                    vision=vision,
                ),
                1,
            )
            vram_kv = round(fit_gpu["kv_gib"], 1) if fit_gpu else round(
                estimate_kv_gib(geom, geom.context_length, kv_k, kv_v), 1
            )
            vram_total = round(vram_weights + vram_kv, 1)
            headroom = round(max(0.0, gpu_total_gib - vram_total), 1)
            denom = max(1.0, gpu_total_gib)

            title, short = _pretty_local_title(meta)
            cat = _infer_local_category(meta)
            prof = _infer_local_profile(meta)
            spec_eff = (auto_spec_for(best_drafter["spec_type"]) if best_drafter else "ngram-mod") if spec_enabled else "none"
            drafter_lbl = (
                f"{Path(best_drafter['filename']).stem} (found on disk)"
                if (spec_enabled and best_drafter)
                else ("ngram-mod (no drafter file)" if spec_enabled else "speculative decoding off")
            )
            parent_label = Path(meta["folder"]).name
            file_rows = [{
                "name": meta["filename"],
                "role": "target",
                "repo": parent_label,
                "gb": round(meta["bytes"] / 1e9, 2),
                "present": True,
                "local_path": meta["path"],
            }]
            if best_drafter and spec_enabled:
                file_rows.append({
                    "name": best_drafter["filename"],
                    "role": "drafter",
                    "repo": Path(best_drafter["folder"]).name,
                    "gb": round(best_drafter["bytes"] / 1e9, 2),
                    "present": True,
                    "local_path": best_drafter["path"],
                })
            if mm and vision:
                file_rows.append({
                    "name": mm["filename"],
                    "role": "mmproj",
                    "repo": Path(mm["folder"]).name,
                    "gb": round(mm["bytes"] / 1e9, 2),
                    "present": True,
                    "local_path": mm["path"],
                })

            total_bytes = meta["bytes"] + (best_drafter["bytes"] if (spec_enabled and best_drafter) else 0)
            items.append({
                "id": lid,
                "source": "local",
                "category": cat,
                "family": geom.family,
                "geometry": geom.to_dict(),
                "embedding_length": geom.embedding_length,
                "short": short,
                "tone": "sub" if cat == "uncensored" else ("good" if cat == "finetune" else "accent"),
                "title": title,
                "bytes": total_bytes,
                "target_bytes": meta["bytes"],
                "missing_bytes": 0,
                "quant_badge": f"{meta['quant']}",
                "label": f"[Local · {geom.family}] {title}",
                "badge": f"Local · {geom.family}",
                "role_badge": f"Local · {geom.family}",
                "tier": tier if fits_gpu else "other",
                "group": "tailored" if fits_gpu else "too_large",
                "is_default": False,
                "fits_gpu": fits_gpu,
                "fits_now": fits_now,
                "context_target": geom.context_length,
                "context_fit_gpu": fit_gpu["context"] if fit_gpu else None,
                "context_fit_now": fit_now["context"] if fit_now else None,
                "kv_k": kv_k,
                "kv_v": kv_v,
                "bpt_kv": kv_bytes_per_token(geom, kv_k, kv_v),
                "vram_gib": vram_weights,
                "kv_gib": vram_kv,
                "total_vram_gib": vram_total,
                "gpu_total_gib": gpu_total_gib,
                "headroom_gib": headroom,
                "vram_weights_pct": round(min(100.0, vram_weights / denom * 100.0), 1),
                "vram_kv_pct": round(min(100.0, vram_kv / denom * 100.0), 1),
                "download_gb": 0.0,
                "model_gb": round(total_bytes / 1e9, 1),
                "missing_gb": 0.0,
                "reused_gb": round(total_bytes / 1e9, 1),
                "files": file_rows,
                "installed": True,
                "local_path": meta["path"],
                "local_drafter_path": best_drafter["path"] if best_drafter else "",
                "local_mmproj_path": mm["path"] if mm else "",
                "mmproj_present": mm is not None,
                "has_canonical_tool_fix": bool(meta.get("has_canonical_tool_fix")),
                "default_profile": prof,
                "drafter_label": drafter_lbl,
                "drafter_why": SPEC_EXPLAINED.get(spec_eff, SPEC_EXPLAINED["none"]),
                "spec_type": spec_eff,
                "draft_n_max": DEFAULT_MTP_DRAFT_TOKENS if "mtp" in spec_eff else DEFAULT_NGRAM_DRAFT_TOKENS,
                "target_repo": parent_label,
                "quality_label": f"{meta['quant']} · {geom.family}, {geom.block_count} layers",
                "speed_label": "",
                "tagline": f"Local {geom.family} model ({meta['quant']}, {meta['bytes'] / 1e9:.1f} GB), set up from its GGUF header.",
                "why_choose": (
                    f"Found in {meta['folder']}. The station read the layer layout from the file "
                    f"({geom.n_full_kv_layers} global attention layers with {geom.full_kv_heads} KV heads, "
                    f"{geom.n_swa_kv_layers} sliding-window layers) and uses it for the VRAM estimate."
                ),
                "best_for": "A model you already have on disk: nothing is downloaded or copied.",
                "tradeoff": (
                    "Larger than this GPU's VRAM. Pick a smaller quantization or a GPU with more memory."
                    if not fits_gpu
                    else ("The file has an older chat template. For tool calling, switch the template to Canonical in Settings."
                          if not meta.get("has_canonical_tool_fix") else "None known for this file.")
                ),
                "note": f"Local GGUF ({meta['filename']})",
            })

    group_order = {"recommended": 0, "tailored": 1, "compact": 2, "too_large": 3}

    def sort_key(item: dict) -> tuple:
        g = group_order[item["group"]]
        # Presets in primary_list order first, then the other presets, then local models.
        if item["id"] in primary_list:
            idx = primary_list.index(item["id"])
        elif item["source"] == "curated":
            idx = 50
        else:
            idx = 80
        return (g, idx, 0 if item["installed"] else 1, -item["model_gb"])

    items.sort(key=sort_key)
    return items


@dataclass
class Config:
    preset: str = "gemma4-31b-q4xl-32g"
    preset_explicit: bool = False
    backend: str = "auto"                # "auto" | "cuda" | "vulkan" | "rocm"
    api_host: str = LOCAL_HOST
    api_key: str = ""
    api_port: int = 8002                 # Side-by-side with Qwen (8000) & Inkling (8001)
    station_port: int = 8012             # Side-by-side with Qwen (8010) & Inkling (8011)
    lan: bool = False
    autostart: bool = True
    close_action: str = "stop"           # "stop" | "keep"
    gpu_match: str = ""                  # empty: auto-pick strongest discrete GPU
    context_size: int = 0                # 0 = model/preset default; up to 262,144
    kv_cache: str = "auto"               # "auto" | "nvfp4/nvfp4" | "f8_e4m3/nvfp4" | ...
    slots: int = 1                       # 1..4 concurrent requests sharing unified KV
    main_first: bool = False             # Expose gemma-4-subagent when slots >= 2
    # ---- Gemma 4 Tuning Profile & Samplers ----
    tuning_profile: str = "auto"         # "auto" | "gemma4-balanced" | "gemma4-coding" | "gemma4-creative" | "gemma4-fast" | "custom"
    reasoning_mode: str = "auto"         # "auto" (profile default) | "on" | "off"
    reasoning_budget: int = -1           # -1 = unlimited, 0 = immediate end, >0 = token cap
    chat_template_mode: str = "embedded" # "embedded" | "canonical" (2026-07-09 Google fix)
    temp: float = 1.0
    top_p: float = 0.95
    top_k: int = 64
    min_p: float = 0.05
    repeat_penalty: float = 1.0
    presence_penalty: float = 0.0
    dry_multiplier: float = 0.0
    # ---- Speculative Decoding & Drafter ----
    spec_enabled: bool = True
    spec_mode: str = "auto"              # "auto" | "draft-mtp" | "ngram-mod,draft-mtp" | "draft-dflash" | "ngram-mod" | "none"
    drafter_override: str = ""           # "" = preset/auto; or explicit local drafter .gguf path / artifact key
    draft_tokens: int = 0                # 0 = preset default (4 for MTP, 12 for ngram-mod)
    draft_sampling: str = "probabilistic"
    # ---- Capabilities, Library & Agents ----
    vision: bool = False
    fit_context: bool = True
    second_gpu: bool = False             # spread a model over two NVIDIA cards when it does not fit the first
    register_clients: bool = True
    register_locked: bool = False   # --no-register-clients: no agent config is written in this run
    agents: list[str] = field(default_factory=list)   # opt-in: no agent config is touched until one is chosen
    open_window: bool = True
    check_updates: bool = True
    idle_unload_minutes: int = 0         # 0 = keep the model loaded; N = free the VRAM after N idle minutes
    ram_cache_gib: int = 8
    cache_ram_mib: int = 8192
    ctx_checkpoints: int = 16
    checkpoint_min_step: int = 8192
    llama_server_bin: str = ""
    models_dir: str = ""
    scan_dirs: list[str] = field(default_factory=default_scan_dirs)
    custom_models: list[str] = field(default_factory=list)
    extra_args: str = ""
    extra_env: str = ""
    mock: bool = False
    config_path: str = ""
    agents_kept: bool = False            # no agent choice made in this version yet: only existing entries are kept
    agents_legacy: list | None = None    # the agent list of a settings file from 0.1.0, None when it has none
    extra: dict = field(default_factory=dict)

    @property
    def bind_host(self) -> str:
        if self.api_host and self.api_host != LOCAL_HOST:
            return self.api_host
        return ANY_HOST if self.lan else LOCAL_HOST

    @property
    def shared(self) -> bool:
        return self.bind_host != LOCAL_HOST

    @property
    def api_base_url(self) -> str:
        host = LOCAL_HOST if self.bind_host in (LOCAL_HOST, ANY_HOST) else self.bind_host
        return f"http://{host}:{self.api_port}/v1"

    @property
    def effective_cache_ram_mib(self) -> int:
        return max(0, int(self.ram_cache_gib)) * 1024

    @property
    def key_file_path(self) -> Path:
        return data_dir() / KEY_FILE

    def resolved_work_dir(self) -> Path:
        if installer.is_packaged():
            return data_dir()
        return app_dir()

    def resolved_models_dir(self) -> Path:
        if self.models_dir:
            return Path(self.models_dir)
        return self.resolved_work_dir() / "models"

    def resolved_bin_dir(self) -> Path:
        return self.resolved_work_dir() / "bin"

    def all_scan_dirs(self) -> list[Path]:
        dirs: list[Path] = []
        seen: set[str] = set()
        for raw in [str(self.resolved_models_dir()), *self.scan_dirs]:
            if not raw:
                continue
            p = Path(raw)
            key = str(p).lower()
            if key not in seen:
                seen.add(key)
                dirs.append(p)
        return dirs

    def scan_library(self) -> LocalLibrary:
        return scan_local_library(self.all_scan_dirs(), extra_files=self.custom_models)

    def resolve_tuning(self, preset_id: str | None = None, local_meta: dict | None = None) -> dict:
        """Resolve effective sampling, reasoning, and template settings from active tuning profile + overrides."""
        pid = preset_id or self.preset
        prof_id = self.tuning_profile
        if prof_id == "auto":
            if pid in PRESETS:
                prof_id = PRESETS[pid].get("default_profile", "gemma4-balanced")
            elif local_meta:
                prof_id = _infer_local_profile(local_meta)
            else:
                prof_id = "gemma4-balanced"

        if prof_id == "custom" or prof_id not in TUNING_PROFILES or "temp" not in TUNING_PROFILES[prof_id]:
            base = {
                "profile": "custom",
                "profile_label": TUNING_PROFILES["custom"]["label"],
                "temp": float(self.temp),
                "top_p": float(self.top_p),
                "top_k": int(self.top_k),
                "min_p": float(self.min_p),
                "repeat_penalty": float(self.repeat_penalty),
                "presence_penalty": float(self.presence_penalty),
                "dry_multiplier": float(self.dry_multiplier),
                "reasoning": "on" if self.reasoning_mode == "auto" else self.reasoning_mode,
                "reasoning_budget": int(self.reasoning_budget),
                "chat_template_mode": self.chat_template_mode,
            }
        else:
            p = TUNING_PROFILES[prof_id]
            base = {
                "profile": prof_id,
                "profile_label": p["label"],
                "temp": float(p["temp"]),
                "top_p": float(p["top_p"]),
                "top_k": int(p["top_k"]),
                "min_p": float(p["min_p"]),
                "repeat_penalty": float(p["repeat_penalty"]),
                "presence_penalty": float(p["presence_penalty"]),
                "dry_multiplier": float(p["dry_multiplier"]),
                "reasoning": p["reasoning"] if self.reasoning_mode == "auto" else self.reasoning_mode,
                "reasoning_budget": int(self.reasoning_budget) if self.reasoning_budget != -1 else int(p["reasoning_budget"]),
                "chat_template_mode": (
                    self.chat_template_mode
                    if self.chat_template_mode == "canonical"
                    else p.get("chat_template_mode", "embedded")
                ),
            }
        return base

    def effective_kv(self, preset_name: str | None = None, local_meta: dict | None = None, card: dict | None = None) -> tuple[str, str]:
        pid = preset_name or self.preset
        if pid in PRESETS:
            p = PRESETS[pid]
            return parse_kv_cache(self.kv_cache, *kv_for_card(p["kv_k"], p["kv_v"], card))
        if local_meta:
            geom = geometry_for_preset(pid, local_meta=local_meta)
            dk, dv = recommend_kv_for_local(int(local_meta["bytes"]), geom, card=card)
            return parse_kv_cache(self.kv_cache, dk, dv)
        return parse_kv_cache(self.kv_cache, "nvfp4", "nvfp4")

    def effective_target_context(self, preset_name: str | None = None, local_meta: dict | None = None) -> int:
        pid = preset_name or self.preset
        geom = geometry_for_preset(pid, local_meta=local_meta)
        max_ctx = min(NATIVE_MAX_CONTEXT, geom.context_length or NATIVE_MAX_CONTEXT)
        if self.context_size and self.context_size >= MIN_FIT_CONTEXT:
            return min(max_ctx, int(self.context_size))
        if pid in PRESETS:
            return min(max_ctx, int(PRESETS[pid]["context"]))
        return max_ctx

    def effective_draft_tokens(self, preset_name: str | None = None, spec_type: str = "", profile: str = "") -> int:
        """Draft tokens per round: the user's value, else the measured default for drafter type and profile."""
        if self.draft_tokens and self.draft_tokens > 0:
            return min(MAX_DRAFT_TOKENS, int(self.draft_tokens))
        pid = preset_name or self.preset
        kind = (spec_type or "").lower()
        if "mtp" in kind:
            return int(TUNING_PROFILES.get(profile, {}).get("mtp_draft_tokens", DEFAULT_MTP_DRAFT_TOKENS))
        if "dflash" in kind:
            return DEFAULT_DFLASH_DRAFT_TOKENS
        if pid in PRESETS:
            return int(PRESETS[pid].get("draft_n_max") or DEFAULT_NGRAM_DRAFT_TOKENS)
        return DEFAULT_NGRAM_DRAFT_TOKENS

    def validate(self) -> None:
        if self.preset not in PRESETS and not self.preset.startswith("local:"):
            raise ValueError(f"Unknown preset: {self.preset}")
        if self.backend not in VALID_BACKENDS:
            raise ValueError(f"backend must be one of {VALID_BACKENDS}")
        if self.close_action not in ("stop", "keep"):
            raise ValueError("close_action must be 'stop' or 'keep'")
        if self.kv_cache not in KV_CACHE_CHOICES:
            raise ValueError(f"kv_cache must be one of {KV_CACHE_CHOICES}")
        if self.tuning_profile not in VALID_TUNING_PROFILES:
            raise ValueError(f"tuning_profile must be one of {VALID_TUNING_PROFILES}")
        if self.reasoning_mode not in REASONING_MODES:
            raise ValueError(f"reasoning_mode must be one of {REASONING_MODES}")
        if self.chat_template_mode not in TEMPLATE_MODES:
            raise ValueError(f"chat_template_mode must be one of {TEMPLATE_MODES}")
        if self.spec_mode not in SPEC_MODES:
            raise ValueError(f"spec_mode must be one of {SPEC_MODES}")
        if self.draft_sampling not in DRAFT_SAMPLING_MODES:
            raise ValueError(f"draft_sampling must be one of {DRAFT_SAMPLING_MODES}")
        if self.context_size != 0 and not (MIN_FIT_CONTEXT <= self.context_size <= NATIVE_MAX_CONTEXT):
            raise ValueError(f"context_size must be 0 or between {MIN_FIT_CONTEXT} and {NATIVE_MAX_CONTEXT}")
        if not 1 <= self.slots <= MAX_SLOTS:
            raise ValueError(f"slots must be between 1 and {MAX_SLOTS}")
        if not 0 <= self.draft_tokens <= MAX_DRAFT_TOKENS:
            raise ValueError(f"draft_tokens must be between 0 and {MAX_DRAFT_TOKENS}")
        if not 0 <= self.ram_cache_gib <= MAX_RAM_CACHE_GIB:
            raise ValueError(f"ram_cache_gib must be between 0 and {MAX_RAM_CACHE_GIB}")
        if not 0 <= self.idle_unload_minutes <= MAX_IDLE_UNLOAD_MINUTES:
            raise ValueError(f"idle_unload_minutes must be between 0 and {MAX_IDLE_UNLOAD_MINUTES}")
        if not -1 <= self.reasoning_budget <= 131_072:
            raise ValueError("reasoning_budget must be -1 (unlimited), 0 (off), or up to 131,072")
        if not 0.0 <= float(self.temp) <= 2.5:
            raise ValueError("temp must be between 0.0 and 2.5")
        if not 0.05 <= float(self.top_p) <= 1.0:
            raise ValueError("top_p must be between 0.05 and 1.0")
        if not 0 <= int(self.top_k) <= 500:
            raise ValueError("top_k must be between 0 and 500")
        if not 0.0 <= float(self.min_p) <= 0.5:
            raise ValueError("min_p must be between 0.0 and 0.5")
        if not 0.8 <= float(self.repeat_penalty) <= 2.0:
            raise ValueError("repeat_penalty must be between 0.8 and 2.0")
        if not -2.0 <= float(self.presence_penalty) <= 2.0:
            raise ValueError("presence_penalty must be between -2.0 and 2.0")
        if not 0.0 <= float(self.dry_multiplier) <= 3.0:
            raise ValueError("dry_multiplier must be between 0.0 and 3.0")
        try:
            ipaddress.IPv4Address(self.api_host or LOCAL_HOST)
        except ValueError as exc:
            raise ValueError(f"Invalid api_host: {self.api_host}") from exc
        if self.api_key and not API_KEY_PATTERN.fullmatch(self.api_key):
            raise ValueError("Invalid api_key format")
        if any(a not in AGENT_IDS for a in self.agents):
            raise ValueError(f"agents must be a subset of {AGENT_IDS}")
        for name in ("api_port", "station_port"):
            port = getattr(self, name)
            if not isinstance(port, int) or not 1 <= port <= 65535:
                raise ValueError(f"{name} must be between 1 and 65535")


def app_dir() -> Path:
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent.parent


def data_dir() -> Path:
    if os.name == "nt":
        base = os.environ.get("LOCALAPPDATA") or str(Path.home())
        path = Path(base) / "GemmaStation"
    else:
        base = os.environ.get("XDG_DATA_HOME") or str(Path.home() / ".local" / "share")
        path = Path(base) / "gemma-station"
    path.mkdir(parents=True, exist_ok=True)
    return path


def resource_path(name: str) -> Path:
    bundle = getattr(sys, "_MEIPASS", None)
    if bundle:
        return Path(bundle) / "gemma_station" / name
    return Path(__file__).resolve().parent / name


def canonical_template_path() -> Path:
    return resource_path("templates/gemma4-canonical-2026-07-09.jinja")


_FILE_KEYS: dict[str, type | tuple[type, ...]] = {
    "preset": str,
    "backend": str,
    "api_host": str,
    "api_key": str,
    "api_port": int,
    "station_port": int,
    "lan": bool,
    "autostart": bool,
    "close_action": str,
    "gpu_match": str,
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
    "vision": bool,
    "fit_context": bool,
    "second_gpu": bool,
    "register_clients": bool,
    "agents": list,
    "open_window": bool,
    "check_updates": bool,
    "idle_unload_minutes": int,
    "ram_cache_gib": int,
    "cache_ram_mib": int,
    "ctx_checkpoints": int,
    "checkpoint_min_step": int,
    "llama_server_bin": str,
    "models_dir": str,
    "scan_dirs": list,
    "custom_models": list,
    "extra_args": str,
    "extra_env": str,
}


def settings_path() -> Path:
    return data_dir() / CONFIG_NAME


def save_settings(values: dict, path: Path | None = None) -> Path:
    path = path or settings_path()
    current: dict = {}
    if path.is_file():
        with path.open("r", encoding="utf-8-sig") as handle:
            loaded = json.load(handle)
        if isinstance(loaded, dict):
            current = loaded
    current.update(values)
    if "agents" in values:
        current["agents_opt_in"] = True  # this list is a choice made under the opt-in rule
    if "agents" in values and "register_clients" not in values and current.get("register_clients") is False:
        # A file from 0.1.0 can carry `register_clients: false`. Choosing agents replaces that switch;
        # left in the file it would switch the chosen agents off again at the next start.
        current["register_clients"] = True
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(current, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return path


def load_config(explicit_path: str | None = None, overrides: dict | None = None) -> Config:
    config = Config()
    path = Path(explicit_path) if explicit_path else app_dir() / CONFIG_NAME
    if not explicit_path and not path.is_file():
        path = settings_path()
    file_values: dict = {}
    if path.is_file():
        with path.open("r", encoding="utf-8-sig") as handle:
            loaded = json.load(handle)
        if not isinstance(loaded, dict):
            raise ValueError(f"{path}: configuration must be a JSON object")
        file_values = loaded
        config.config_path = str(path)
    elif explicit_path:
        raise FileNotFoundError(explicit_path)
    for key, kind in _FILE_KEYS.items():
        if key not in file_values:
            continue
        value = file_values[key]
        is_float_field = isinstance(kind, tuple)
        if isinstance(value, bool) and (kind is int or is_float_field):
            raise ValueError(f"{path}: '{key}' has the wrong type")
        if not isinstance(value, kind):
            raise ValueError(f"{path}: '{key}' has the wrong type")
        if is_float_field:
            try:
                value = float(value)  # an integer beyond the float range raises OverflowError
            except OverflowError:
                raise ValueError(f"{path}: '{key}' is out of range") from None
        setattr(config, key, value)
    if "ram_cache_gib" not in file_values and "cache_ram_mib" in file_values:
        config.ram_cache_gib = max(0, min(MAX_RAM_CACHE_GIB, int(file_values["cache_ram_mib"]) // 1024))
    config.register_locked = (overrides or {}).get("register_clients") is False
    if file_values.get("register_clients") is False and "agents" not in file_values:
        config.agents, config.register_clients = [], True
    # Agents are opt-in. A list counts as the user's choice only with the mark `agents_opt_in`, which is set
    # when agents are saved in the settings window. A list without it comes from 0.1.0 (whose default was
    # T3 Code, OpenCode and Pi) and never creates an entry: see `Station` and `clients.sync_all`.
    opted_in = "agents" in file_values and file_values.get("agents_opt_in") is True
    config.agents_kept = (
        not opted_in
        and (overrides or {}).get("agents") is None
        and file_values.get("register_clients") is not False
    )
    config.agents_legacy = list(config.agents) if (config.agents_kept and "agents" in file_values) else None
    if "api_host" not in file_values and file_values.get("lan"):
        config.api_host = ANY_HOST
    if "preset" in file_values:
        config.preset_explicit = True
    config.preset = PRESET_ALIASES.get(config.preset, config.preset)
    for key, value in (overrides or {}).items():
        if value is not None:
            setattr(config, key, value)
            if key == "preset":
                config.preset_explicit = True
            elif key == "lan" and value and not (overrides or {}).get("api_host"):
                config.api_host = ANY_HOST
            elif key == "ram_cache_gib":
                config.cache_ram_mib = int(value) * 1024
    config.preset = PRESET_ALIASES.get(config.preset, config.preset)
    config.cache_ram_mib = config.effective_cache_ram_mib
    config.validate()
    return config
