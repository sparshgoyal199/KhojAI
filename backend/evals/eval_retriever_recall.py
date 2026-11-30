# evals/eval_retriever.py
"""
Parallel retriever eval (Contextual Recall).

All test cases run concurrently, capped by MAX_CONCURRENCY so we don't hit
rate limits. Results are saved to JSON as each case finishes.

Usage:
    uv run python -m evals.eval_retriever
    uv run python -m evals.eval_retriever --limit 3
"""
import argparse
import asyncio
import json
import time

from dotenv import load_dotenv

load_dotenv()

import modal
from deepeval.metrics import ContextualRecallMetric
from deepeval.test_case import LLMTestCase

from evals.fallback_judge import FallbackJudge
from evals.harness import load_goldens
from services.retrieval_service import retrieve_relevant_chunks

parsing_and_embedding_model = modal.Cls.from_name(
    "parsing_and_embedding_generator", "ParsingEmbeddingModel"
)

GOLDEN_PATH = "goldens/retriever_goldens.json"
RESULTS_PATH = "goldens/retriever_results.json"
DOC_ID = "9c62fdb3e7d84c989ae6ad6b8175878f"
THRESHOLD = 0.7
MAX_CONCURRENCY = 5  # lower to 2-3 if you see 429s, raise if Euri allows more

judge = FallbackJudge()
modal_obj = parsing_and_embedding_model()


async def build_one(g: dict) -> LLMTestCase:
    emb = await modal_obj.embed_query.remote.aio(g["query"])
    retrieved = await retrieve_relevant_chunks(DOC_ID, emb, g["query"])
    return LLMTestCase(
        input=g["query"],
        expected_output=g["ideal_answer"],
        retrieval_context=[d["content"] for d in retrieved],
        actual_output="(generator not evaluated in this run)",
    )


async def judge_one(
    idx: int,
    total: int,
    tc: LLMTestCase,
    sem: asyncio.Semaphore,
    results: list,
    lock: asyncio.Lock,
):
    async with sem:
        # fresh metric per case so no state leaks between concurrent runs
        metric = ContextualRecallMetric(
            threshold=THRESHOLD,
            model=judge,
            include_reason=True,
            async_mode=True,
        )
        started = time.monotonic()
        try:
            await metric.a_measure(tc)
            row = {
                "query": tc.input,
                "score": metric.score,
                "passed": metric.is_successful(),
                "reason": metric.reason,
                "judge_model": judge.last_model,
                "error": None,
            }
        except Exception as e:
            row = {
                "query": tc.input,
                "score": None,
                "passed": False,
                "reason": None,
                "judge_model": judge.last_model,
                "error": repr(e)[:300],
            }

    # results[idx] keeps the original golden order even though cases finish out of order
    async with lock:
        results[idx] = row
        save([r for r in results if r is not None])  # persist after every finished case
        print(
            f"[{idx + 1}/{total}] {time.monotonic() - started:.0f}s "
            f"score={row['score']} passed={row['passed']} | {tc.input[:60]!r}"
        )


def save(results: list[dict]):
    with open(RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)


def print_summary(results: list[dict]):
    scored = [r["score"] for r in results if r["score"] is not None]
    print("\n=== retriever: contextual recall ===")
    print(f"judge:      {judge.get_model_name()}")
    print(f"scored:     {len(scored)}/{len(results)}")
    if scored:
        print(f"avg recall: {sum(scored) / len(scored):.3f}")
        print(f"pass rate:  {sum(r['passed'] for r in results) / len(results):.0%} "
              f"(threshold {THRESHOLD})")
    for r in results:
        if r["error"]:
            print(f"FAILED: {r['query'][:60]!r} -> {r['error']}")
    print(f"details saved to {RESULTS_PATH}")


async def run(limit: int | None) -> list[dict]:
    goldens = load_goldens(GOLDEN_PATH)
    if limit:
        goldens = goldens[:limit]

    # Step 1: retrieval for all goldens in parallel
    sem = asyncio.Semaphore(MAX_CONCURRENCY)

    async def build_limited(g):
        async with sem:
            return await build_one(g)

    test_cases = await asyncio.gather(*[build_limited(g) for g in goldens])
    print(f"Built {len(test_cases)} test case(s). Judging in parallel "
          f"(max {MAX_CONCURRENCY} at a time)...\n")

    # Step 2: judging for all cases in parallel
    results: list = [None] * len(test_cases)
    lock = asyncio.Lock()
    await asyncio.gather(*[
        judge_one(i, len(test_cases), tc, sem, results, lock)
        for i, tc in enumerate(test_cases)
    ])
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None, help="only run first N goldens")
    args = parser.parse_args()

    # ONE asyncio.run for everything: the async OpenAI client and modal calls
    # must live in the same event loop
    results = asyncio.run(run(args.limit))
    print_summary(results)


if __name__ == "__main__":
    main()