"""
Load test for vLLM (OpenAI-compatible) endpoint on Modal.

Usage:
    python load_test.py --levels 1 8 16 24 32
    python load_test.py --levels 16 32 --per-worker 5 --max-tokens 1000

Env vars (ya .env file):
    MODAL_LLM_URL      = https://<workspace>--qwen3-4b-server-serve.modal.run/v1
    MODAL_LLM_API_KEY  = <tumhari key>

Prompts:
    judge_prompts.json = list of strings (asli eval prompts).
    File na mile to synthetic prompt use hota hai (misleading ho sakta hai).
"""
import argparse
import asyncio
import json
import os
import random
import time

from openai import AsyncOpenAI

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

MODEL = "qwen3-4b"  # --served-model-name wala naam


def load_prompts(path: str) -> list[str]:
    if os.path.exists(path):
        prompts = json.load(open(path))
        print(f"[prompts] {len(prompts)} asli prompts loaded from {path}")
        return prompts
    print(f"[prompts] {path} nahi mila, synthetic prompt use ho raha hai (~1300 tokens)")
    filler = "The quick brown fox jumps over the lazy dog. " * 130
    return [f"Summarize the following text in detail and explain each sentence.\n\n{filler}"]


def pct(values: list[float], p: float) -> float:
    if not values:
        return float("nan")
    s = sorted(values)
    k = min(len(s) - 1, int(round((p / 100) * (len(s) - 1))))
    return s[k]


async def one_request(client: AsyncOpenAI, prompt: str, max_tokens: int):
    """Returns dict: ttft, latency, out_tokens, ok."""
    t0 = time.perf_counter()
    ttft = None
    out_tokens = 0
    try:
        stream = await client.chat.completions.create(
            model=MODEL,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=max_tokens,
            temperature=0,
            stream=True,
            stream_options={"include_usage": True},
        )
        async for chunk in stream:
            if chunk.choices and chunk.choices[0].delta.content and ttft is None:
                ttft = time.perf_counter() - t0
            if chunk.usage:
                out_tokens = chunk.usage.completion_tokens
        return {"ttft": ttft, "latency": time.perf_counter() - t0,
                "out_tokens": out_tokens, "ok": True, "err": None}
    except Exception as e:
        return {"ttft": None, "latency": time.perf_counter() - t0,
                "out_tokens": 0, "ok": False, "err": repr(e)[:150]}


async def worker(client, prompts, n_requests, max_tokens, results):
    # closed-loop: ek worker ek ke baad ek request bhejta hai
    for _ in range(n_requests):
        results.append(await one_request(client, random.choice(prompts), max_tokens))


async def run_level(client, prompts, concurrency, per_worker, max_tokens):
    results: list[dict] = []
    t0 = time.perf_counter()
    # saare workers ek saath start -> pehli wave burst hoti hai
    await asyncio.gather(*[
        worker(client, prompts, per_worker, max_tokens, results)
        for _ in range(concurrency)
    ])
    wall = time.perf_counter() - t0

    ok = [r for r in results if r["ok"]]
    errs = [r for r in results if not r["ok"]]
    total_out = sum(r["out_tokens"] for r in ok)
    ttfts = [r["ttft"] for r in ok if r["ttft"] is not None]
    lats = [r["latency"] for r in ok]
    # per-request decode speed (first token ke baad)
    speeds = [
        r["out_tokens"] / (r["latency"] - r["ttft"])
        for r in ok
        if r["ttft"] is not None and r["latency"] - r["ttft"] > 0.05 and r["out_tokens"] > 1
    ]

    print(
        f"c={concurrency:3d} | reqs {len(ok):3d}/{len(results):3d} ok | "
        f"{total_out / wall:7.0f} tok/s total | "
        f"TTFT p50 {pct(ttfts, 50):5.2f}s p90 {pct(ttfts, 90):5.2f}s | "
        f"latency p50 {pct(lats, 50):5.1f}s p90 {pct(lats, 90):5.1f}s | "
        f"per-req {pct(speeds, 50):4.0f} tok/s | wall {wall:5.1f}s"
    )
    if errs:
        print(f"        errors: {len(errs)} | e.g. {errs[0]['err']}")


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--levels", type=int, nargs="+", default=[1, 8, 16, 24, 32, 64])
    ap.add_argument("--per-worker", type=int, default=3,
                    help="har concurrent worker kitni requests bhejega")
    ap.add_argument("--max-tokens", type=int, default=1000)
    ap.add_argument("--prompts", default="judge_prompts.json")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    random.seed(args.seed)
    url = os.environ.get("MODAL_LLM_URL")
    key = os.environ.get("MODAL_LLM_API_KEY")
    if not url or not key:
        raise SystemExit("MODAL_LLM_URL / MODAL_LLM_API_KEY set karo")

    client = AsyncOpenAI(base_url=url, api_key=key, timeout=900, max_retries=0)
    prompts = load_prompts(args.prompts)

    print("[warmup] cold start ho to yahin lagega, measurement mein nahi gina jayega...")
    w = await one_request(client, prompts[0], 32)
    if not w["ok"]:
        raise SystemExit(f"warmup fail: {w['err']}")
    print(f"[warmup] done in {w['latency']:.1f}s\n")

    for c in args.levels:
        await run_level(client, prompts, c, args.per_worker, args.max_tokens)
        await asyncio.sleep(2)  # levels ke beech thoda gap


if __name__ == "__main__":
    asyncio.run(main())