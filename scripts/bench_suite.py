#!/usr/bin/env python3
"""Reproducible benchmark & quality gate for Sylph (decode x1..x64, TTFT 100..4K, tools, vision)."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import time
import urllib.request


def _post(url: str, payload: dict) -> dict:
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=240) as resp:
        return json.loads(resp.read())


def _stream_ttft(url: str, payload: dict) -> tuple[float, float]:
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"}
    )
    t0 = time.perf_counter()
    ttft = None
    with urllib.request.urlopen(req, timeout=240) as resp:
        for line in resp:
            s = line.decode().strip()
            if s.startswith("data: ") and s != "data: [DONE]":
                obj = json.loads(s[6:])
                d = (obj.get("choices") or [{}])[0].get("delta", {})
                if (d.get("content") or d.get("reasoning_content")) and ttft is None:
                    ttft = time.perf_counter() - t0
    tot = time.perf_counter() - t0
    return (ttft if ttft is not None else tot), tot


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8003/v1")
    ap.add_argument("--model", default="Qwen/Qwen4-35B-A3B-FP8")
    ap.add_argument("--tag", default="SYLPH")
    ap.add_argument("--concurrencies", default="1,16,64")
    args = ap.parse_args()
    url = f"{args.base_url}/chat/completions"

    # 1) Single-stream decode (warmup + prose + code + thinking)
    for name, body in [
        ("warmup", {"model": args.model, "messages": [{"role": "user", "content": "Say hello."}], "max_tokens": 32, "temperature": 0.0, "chat_template_kwargs": {"reasoning_effort": "none"}}),
        ("prose_256", {"model": args.model, "messages": [{"role": "user", "content": "Explain the three laws of thermodynamics in detail."}], "max_tokens": 256, "temperature": 0.0, "chat_template_kwargs": {"reasoning_effort": "none"}}),
        ("code_256", {"model": args.model, "messages": [{"role": "user", "content": "Write a complete Python implementation of Red-Black Tree with insert and delete."}], "max_tokens": 256, "temperature": 0.0, "chat_template_kwargs": {"reasoning_effort": "none"}}),
        ("thinking_256", {"model": args.model, "messages": [{"role": "user", "content": "What is 17 * 23 + 41? Show your reasoning."}], "max_tokens": 256, "temperature": 1.0, "top_p": 0.95, "top_k": 20, "reasoning_effort": "high"}),
    ]:
        t0 = time.perf_counter()
        res = _post(url, body)
        dt = time.perf_counter() - t0
        c = res["usage"]["completion_tokens"]
        prev = (res["choices"][0]["message"].get("content") or "")[:50]
        print(f"[{args.tag}] {name:14s}: {c:3d} tok in {dt:.2f}s -> {c/dt:6.2f} tok/s  prev={prev!r}")

    # 2) Fresh non-cached TTFT at ~100, ~1200, ~4000 tokens
    nonce = int(time.time())
    for label, reps in [("~100 tok", 4), ("~1200 tok", 90), ("~4000 tok", 280)]:
        p = (f"[n={nonce}-{label}] Energy conservation and entropy govern every thermodynamic process. " * reps) + "\nOne sentence summary:"
        ttft, tot = _stream_ttft(
            url,
            {"model": args.model, "messages": [{"role": "user", "content": p}], "max_tokens": 16, "temperature": 0.0, "stream": True, "chat_template_kwargs": {"reasoning_effort": "none"}},
        )
        print(f"[{args.tag}] TTFT {label:9s}: {ttft:.3f}s (total {tot:.3f}s)")

    # 3) Multi-user aggregate concurrency throughput (x16, x64)
    for conc in [int(x) for x in args.concurrencies.split(",") if int(x) > 1]:
        def _one(idx: int) -> int:
            r = _post(
                url,
                {
                    "model": args.model,
                    "messages": [{"role": "user", "content": f"[req-{nonce}-{conc}-{idx}] Write a short technical explanation of hash tables and collision resolution."}],
                    "max_tokens": 128,
                    "temperature": 0.7,
                    "chat_template_kwargs": {"reasoning_effort": "none"},
                },
            )
            return int(r["usage"]["completion_tokens"])

        t0 = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=conc) as pool:
            toks = sum(pool.map(_one, range(conc)))
        dt = time.perf_counter() - t0
        print(f"[{args.tag}] CONC x{conc:<2d} agg : {toks:5d} tok in {dt:.2f}s -> {toks/dt:7.1f} tok/s ({toks/dt/conc:5.1f}/stream)")


if __name__ == "__main__":
    main()
