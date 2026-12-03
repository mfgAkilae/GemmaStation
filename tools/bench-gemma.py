#!/usr/bin/env python3
"""Benchmark a running Gemma Station (or any llama-server that serves a Gemma 4 model).

Workloads, chosen for what Gemma 4 is used for locally:
  sanity        short fixed answer; catches a broken template or a wrong GGUF at once
  prose         creative writing at the server's sampling defaults, thinking off
  prose-think   the same prompt with thinking on (reports thinking and answer tokens)
  code-gen      a small Python module, thinking off
  code-edit     reprint a file with a small change; the best case for a drafter
  cold-<N>k     a long prompt nothing is cached for (prefill speed)
  warm-<N>k     the follow-up turn on that prompt (prefix cache reuse)

Speeds come from llama-server's own per-request `timings`; draft statistics from the
change in its /metrics counters around each request.

  python tools/bench-gemma.py --label rtx5090-artemis-q5ks-mtp
  python tools/bench-gemma.py --base http://127.0.0.1:8002 --ctx-probe 32768 --runs 2
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # the repo root, for gemma_station
from gemma_station import metrics as mparser  # noqa: E402

PROSE_PROMPT = (
    "Write the opening scene of a short story: a lighthouse keeper on a remote northern island finds "
    "a sealed brass cylinder washed up after a storm. Third person, past tense, concrete sensory "
    "detail, no dialogue yet. About 350 words."
)

CODE_PROMPT = (
    "Write a self-contained Python module that implements an LRU cache with per-entry TTL expiry, "
    "full type hints, and five unittest test cases. Output the code only."
)

EDIT_SOURCE = '''\
from dataclasses import dataclass


@dataclass(frozen=True)
class CacheBlock:
    block_id: int
    tokens: int
    pinned: bool = False
    hits: int = 0


class PrefixPool:
    def __init__(self, capacity_tokens: int) -> None:
        self.capacity_tokens = capacity_tokens
        self._blocks: dict[int, CacheBlock] = {}

    def used_tokens(self) -> int:
        return sum(b.tokens for b in self._blocks.values())

    def insert(self, block: CacheBlock) -> bool:
        if block.tokens > self.capacity_tokens:
            return False
        while self.used_tokens() + block.tokens > self.capacity_tokens:
            victim = self._pick_victim()
            if victim is None:
                return False
            del self._blocks[victim]
        self._blocks[block.block_id] = block
        return True

    def _pick_victim(self) -> int | None:
        candidates = [b for b in self._blocks.values() if not b.pinned]
        if not candidates:
            return None
        candidates.sort(key=lambda b: (b.hits, b.block_id))
        return candidates[0].block_id

    def touch(self, block_id: int) -> CacheBlock | None:
        blk = self._blocks.get(block_id)
        if blk is None:
            return None
        updated = CacheBlock(blk.block_id, blk.tokens, blk.pinned, blk.hits + 1)
        self._blocks[block_id] = updated
        return updated
'''

EDIT_PROMPT = (
    "Add a method `stats(self) -> dict` to PrefixPool that returns the number of blocks and the used "
    "tokens. Change nothing else. Print the complete updated file in one Python code block.\n\n"
    f"```python\n{EDIT_SOURCE}```"
)

SENTINEL = "GEMMA-STATION-OK-42"


def long_context(approx_tokens: int) -> str:
    """Deterministic code-like filler of roughly `approx_tokens` tokens (about 3.4 characters each)."""
    block = (
        "def window_score_{i}(entries: list[dict], threshold: float = 0.75) -> dict:\n"
        "    matched = [e['id'] for e in entries if e.get('score', 0.0) >= threshold]\n"
        "    weight = sum(float(e.get('weight', 1.0)) for e in entries if e['id'] in matched)\n"
        "    return {{'module': {i}, 'count': len(matched), 'weight': round(weight, 4)}}\n\n"
    )
    target = int(approx_tokens * 3.4)
    parts: list[str] = []
    size = idx = 0
    while size < target:
        part = block.format(i=idx)
        parts.append(part)
        size += len(part)
        idx += 1
    parts.append(f"TARGET_SENTINEL_VALUE = '{SENTINEL}'\n")
    return "".join(parts)


class Server:
    def __init__(self, base: str, model: str, api_key: str = "") -> None:
        self.base = base.rstrip("/")
        self.model = model
        self.headers = {"Content-Type": "application/json"}
        if api_key:
            self.headers["Authorization"] = f"Bearer {api_key}"

    def get(self, path: str, timeout: float = 10.0) -> bytes:
        req = urllib.request.Request(self.base + path, headers=self.headers)
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.read()

    def metrics(self) -> dict:
        try:
            return mparser.extract(mparser.parse_prometheus(self.get("/metrics").decode("utf-8", "replace")))
        except (urllib.error.URLError, OSError, ValueError):
            return {}

    def props(self) -> dict:
        try:
            return json.loads(self.get("/props"))
        except (urllib.error.URLError, OSError, ValueError):
            return {}

    def chat(self, messages: list[dict], *, max_tokens: int, think: bool,
             temperature: float | None = None) -> dict:
        body: dict = {
            "model": self.model,
            "messages": messages,
            "stream": True,
            "stream_options": {"include_usage": True},
            "max_tokens": max_tokens,
            "timings_per_token": False,
            "chat_template_kwargs": {"enable_thinking": bool(think)},
        }
        if temperature is not None:
            body["temperature"] = temperature
        before = self.metrics()
        req = urllib.request.Request(
            self.base + "/v1/chat/completions", data=json.dumps(body).encode("utf-8"), headers=self.headers
        )
        started = time.monotonic()
        first = None
        content: list[str] = []
        reasoning: list[str] = []
        usage: dict = {}
        timings: dict = {}
        with urllib.request.urlopen(req, timeout=3600) as resp:
            for raw in resp:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:") or line == "data: [DONE]":
                    continue
                event = json.loads(line[5:])
                if event.get("usage"):
                    usage = event["usage"]
                if event.get("timings"):
                    timings = event["timings"]
                for choice in event.get("choices", []):
                    delta = choice.get("delta", {})
                    thought = delta.get("reasoning_content") or delta.get("reasoning")
                    if thought:
                        first = first or time.monotonic()
                        reasoning.append(thought)
                    if delta.get("content"):
                        first = first or time.monotonic()
                        content.append(delta["content"])
        ended = time.monotonic()
        after = self.metrics()

        def delta_of(key: str) -> float:
            return max(0.0, float(after.get(key, 0.0)) - float(before.get(key, 0.0)))

        answer = "".join(content)
        thoughts = "".join(reasoning)
        out_tokens = int(timings.get("predicted_n") or usage.get("completion_tokens") or 0)
        prompt_new = int(timings.get("prompt_n") or delta_of("prompt_tokens_processed"))
        cached = int(timings.get("cache_n") or delta_of("prompt_tokens_cached"))
        decode = timings.get("predicted_per_second")
        prefill = timings.get("prompt_per_second") if prompt_new >= 64 else None
        drafts, drafted, accepted = delta_of("drafts"), delta_of("draft_tokens"), delta_of("accepted_tokens")
        thinking_share = len(thoughts) / max(1, len(thoughts) + len(answer))
        return {
            "prompt_new": prompt_new,
            "prompt_cached": cached,
            "output_tokens": out_tokens,
            "thinking_tokens": int(round(out_tokens * thinking_share)) if thoughts else 0,
            "ttft_s": round((first or ended) - started, 3),
            "total_s": round(ended - started, 2),
            "prefill_tok_s": round(float(prefill), 1) if prefill else None,
            "decode_tok_s": round(float(decode), 1) if decode else None,
            "draft_acceptance": round(accepted / drafted, 3) if drafted > 0 else None,
            "tokens_per_round": round(1.0 + accepted / drafts, 2) if drafts > 0 else None,
            "loop_warning": bool(re.search(r"(.{12,})\1{4,}", answer, flags=re.S)),
            "answer": answer,
        }


def median_of(rows: list[dict], key: str) -> float | None:
    values = [r[key] for r in rows if r.get(key) is not None]
    return round(statistics.median(values), 3 if key == "draft_acceptance" else 2) if values else None


def main() -> int:
    ap = argparse.ArgumentParser(description="Benchmark a running Gemma Station / llama-server")
    ap.add_argument("--base", default="http://127.0.0.1:8002", help="Base URL of the API (default: Gemma Station)")
    ap.add_argument("--model", default="gemma-4", help="Model ID")
    ap.add_argument("--api-key", default="", help="Bearer key, if the API asks for one")
    ap.add_argument("--label", default="gemma-run", help="Name of this run")
    ap.add_argument("--ctx-probe", type=int, default=16384, help="Tokens for the cold/warm prefill probe (0 = skip)")
    ap.add_argument("--runs", type=int, default=1, help="Repeat each speed workload and report the median")
    ap.add_argument("--only", default="", help="Comma-separated workloads to run (default: all)")
    ap.add_argument("--out", default="", help="Output JSON path (default: logs/bench-<label>-<time>.json)")
    args = ap.parse_args()

    server = Server(args.base, args.model, args.api_key)
    props = server.props()
    if not props:
        print(f"No llama-server answers at {args.base}. Is the model loaded?")
        return 1
    only = {x.strip() for x in args.only.split(",") if x.strip()}
    results: list[dict] = []

    def run(name: str, messages: list[dict], *, max_tokens: int, think: bool,
            temperature: float | None = None, repeat: bool = True) -> dict | None:
        if only and name not in only and name.split("-")[0] not in (only & {"cold", "warm"}):
            return None
        rows = [
            server.chat(messages, max_tokens=max_tokens, think=think, temperature=temperature)
            for _ in range(max(1, args.runs) if repeat else 1)
        ]
        last = rows[-1]
        row = {
            "test": name,
            "runs": len(rows),
            "prompt_new": last["prompt_new"],
            "prompt_cached": last["prompt_cached"],
            "output_tokens": last["output_tokens"],
            "thinking_tokens": last["thinking_tokens"],
            "ttft_s": median_of(rows, "ttft_s"),
            "prefill_tok_s": median_of(rows, "prefill_tok_s"),
            "decode_tok_s": median_of(rows, "decode_tok_s"),
            "draft_acceptance": median_of(rows, "draft_acceptance"),
            "tokens_per_round": median_of(rows, "tokens_per_round"),
            "loop_warning": any(r["loop_warning"] for r in rows),
            "answer_head": last["answer"][:160].replace("\n", " "),
        }
        results.append(row)
        acc = "-" if row["draft_acceptance"] is None else f"{row['draft_acceptance'] * 100:.0f}%"
        print(
            f"[{name:12s}] prompt {row['prompt_new']}+{row['prompt_cached']}c  out {row['output_tokens']}"
            f" (think {row['thinking_tokens']})  ttft {row['ttft_s']}s  prefill {row['prefill_tok_s']}"
            f"  decode {row['decode_tok_s']} tok/s  tok/round {row['tokens_per_round']}  accepted {acc}"
            f"{'  LOOP!' if row['loop_warning'] else ''}",
            flush=True,
        )
        return last

    model_file = Path(str(props.get("model_path", ""))).name
    n_ctx = (props.get("default_generation_settings") or {}).get("n_ctx")
    print(f"=== {args.label}: {model_file} at {args.base} (context {n_ctx})", flush=True)

    sanity = run("sanity", [{"role": "user", "content": "Reply with exactly: OK-GEMMA-4"}],
                 max_tokens=24, think=False, temperature=0.0, repeat=False)
    if sanity is not None and "OK-GEMMA-4" not in sanity["answer"]:
        print(f"WARNING: unexpected sanity answer: {sanity['answer'][:120]!r}", flush=True)

    run("prose", [{"role": "user", "content": PROSE_PROMPT}], max_tokens=480, think=False)
    run("prose-think", [{"role": "user", "content": PROSE_PROMPT}], max_tokens=1200, think=True)
    run("code-gen", [{"role": "user", "content": CODE_PROMPT}], max_tokens=640, think=False)
    run("code-edit", [{"role": "user", "content": EDIT_PROMPT}], max_tokens=640, think=False, temperature=0.0)

    if args.ctx_probe > 0:
        tag = f"{args.ctx_probe // 1024}k"
        system = {"role": "system", "content": f"You are a precise code analysis assistant. Run {time.time():.0f}."}
        first_turn = {
            "role": "user",
            "content": "Read this file and answer with only the value of TARGET_SENTINEL_VALUE:\n\n"
                       + long_context(args.ctx_probe),
        }
        cold = run(f"cold-{tag}", [system, first_turn], max_tokens=48, think=False, temperature=0.0, repeat=False)
        if cold is not None:
            if SENTINEL not in cold["answer"]:
                print(f"WARNING: the model did not find the sentinel: {cold['answer'][:120]!r}", flush=True)
            run(f"warm-{tag}", [
                system, first_turn,
                {"role": "assistant", "content": cold["answer"] or SENTINEL},
                {"role": "user", "content": "Write a 20-line Python helper that sums the 'weight' of window_score_0 to window_score_9."},
            ], max_tokens=320, think=False, temperature=0.0, repeat=False)

    out_path = Path(args.out) if args.out else Path("logs") / f"bench-{args.label}-{time.strftime('%Y%m%d-%H%M%S')}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    settings = (props.get("default_generation_settings") or {}).get("params") or {}
    payload = {
        "label": args.label,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "base": args.base,
        "model_file": model_file,
        "n_ctx": n_ctx,
        "build": props.get("build_info"),
        "samplers": settings.get("samplers"),
        "backend_sampling": settings.get("backend_sampling"),
        "results": results,
    }
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    lines = [
        f"# Gemma Station benchmark: {args.label}",
        "",
        f"`{model_file}` · context {n_ctx} · llama.cpp `{props.get('build_info')}` · {payload['timestamp']}",
        "",
        "| Workload | Prompt (new + cached) | Output | TTFT (s) | Prefill (tok/s) | Decode (tok/s) | Tokens/round | Accepted |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        cell = lambda v, fmt="{}": "-" if v is None else fmt.format(v)  # noqa: E731
        acc = "-" if r["draft_acceptance"] is None else f"{r['draft_acceptance'] * 100:.0f} %"
        lines.append(
            f"| {r['test']} | {r['prompt_new']} + {r['prompt_cached']} | {r['output_tokens']} | {cell(r['ttft_s'])} "
            f"| {cell(r['prefill_tok_s'])} | {cell(r['decode_tok_s'])} | {cell(r['tokens_per_round'])} | {acc} |"
        )
    out_path.with_suffix(".md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"=== Saved {out_path} and {out_path.with_suffix('.md')}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
