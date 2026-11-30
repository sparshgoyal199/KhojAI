# evals/eval_all.py
"""
Component-wise RAG eval from a prepared JSON file.

Retriever  -> Contextual Recall, Contextual Precision
Generator  -> Faithfulness, Answer Relevancy

Input JSON (output of generate_actual_outputs.py), list of rows:
    {"query", "retrieval_context": [...], "ideal_answer", "actual_output", ...}

Usage:
    uv run python -m evals.eval_all
    uv run python -m evals.eval_all --limit 3
    uv run python -m evals.eval_all --metrics contextual_recall contextual_precision
    uv run python -m evals.eval_all --input goldens/eval_rows.json --output goldens/eval_results.json
"""
import argparse
import asyncio
import json
import time

from dotenv import load_dotenv

load_dotenv()

from deepeval.metrics import (
    AnswerRelevancyMetric,
    ContextualPrecisionMetric,
    ContextualRecallMetric,
    FaithfulnessMetric,
)
from deepeval.test_case import LLMTestCase

from evals.fallback_judge import FallbackJudge

INPUT_PATH = "goldens/golden_dataset_with_actual_output.json"
RESULTS_PATH = "goldens/eval_results.json"
CONTEXT_KEY = "retrieval_context"
MAX_CONCURRENCY = 4  # cases at a time; each case runs 4 metrics, each metric makes several judge calls

# name -> (component, metric class, threshold)
METRIC_SPECS = {
    "contextual_recall": ("retriever", ContextualRecallMetric, 0.7),
    "contextual_precision": ("retriever", ContextualPrecisionMetric, 0.7),
    "faithfulness": ("generator", FaithfulnessMetric, 0.7),
    "answer_relevancy": ("generator", AnswerRelevancyMetric, 0.7),
}

judge = FallbackJudge()


def normalize_chunks(raw) -> list[str]:
    """retrieval_context list of str ya list of dict ({"text"/"content"}) dono chalega."""
    if not raw:
        return []
    if isinstance(raw, str):
        return [raw]
    out = []
    for c in raw:
        if isinstance(c, str):
            out.append(c)
        elif isinstance(c, dict):
            out.append(c.get("text") or c.get("content") or c.get("page_content") or json.dumps(c))
        else:
            out.append(str(c))
    return out


def build_test_case(row: dict) -> LLMTestCase:
    return LLMTestCase(
        input=row["query"],
        actual_output=row["actual_output"],
        expected_output=row["ideal_answer"],
        retrieval_context=normalize_chunks(row.get(CONTEXT_KEY)),
    )


async def run_metric(name: str, tc: LLMTestCase) -> dict:
    """Ek metric ek test case pe. Fail ho to sirf wahi metric error hota hai, baaki chalte rehte hain."""
    _, metric_cls, threshold = METRIC_SPECS[name]
    # fresh metric per run: concurrent cases ke beech state leak nahi hota
    metric = metric_cls(threshold=threshold, model=judge, include_reason=True, async_mode=True)
    try:
        await metric.a_measure(tc)
        return {
            "score": metric.score,
            "passed": metric.is_successful(),
            "reason": metric.reason,
            "error": None,
        }
    except Exception as e:
        return {"score": None, "passed": False, "reason": None, "error": repr(e)[:300]}


async def eval_one(idx, total, row, metric_names, sem, results, lock):
    async with sem:
        started = time.monotonic()
        out = {"query": row["query"], "metrics": {}, "judge_model": None}

        if not row.get("actual_output"):
            err = f"no actual_output ({row.get('error') or 'empty'})"
            out["metrics"] = {
                n: {"score": None, "passed": False, "reason": None, "error": err}
                for n in metric_names
            }
        else:
            tc = build_test_case(row)
            # ek case ke saare metrics parallel
            scores = await asyncio.gather(*[run_metric(n, tc) for n in metric_names])
            out["metrics"] = dict(zip(metric_names, scores))
        out["judge_model"] = judge.last_model

    async with lock:
        results[idx] = out
        save([r for r in results if r is not None])  # har case ke baad persist
        short = " ".join(
            f"{n.split('_')[-1][:5]}={m['score'] if m['score'] is None else round(m['score'], 2)}"
            for n, m in out["metrics"].items()
        )
        print(f"[{idx + 1}/{total}] {time.monotonic() - started:.0f}s {short} | {row['query'][:50]!r}")


def save(results: list[dict], path: str | None = None):
    with open(path or RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)


def print_summary(results: list[dict], metric_names: list[str]):
    print(f"\n=== RAG eval (judge: {judge.get_model_name()}) ===")
    for component in ("retriever", "generator"):
        names = [n for n in metric_names if METRIC_SPECS[n][0] == component]
        if not names:
            continue
        print(f"\n[{component}]")
        for n in names:
            ms = [r["metrics"][n] for r in results]
            scored = [m["score"] for m in ms if m["score"] is not None]
            n_err = sum(1 for m in ms if m["error"])
            threshold = METRIC_SPECS[n][2]
            if scored:
                avg = sum(scored) / len(scored)
                pass_rate = sum(m["passed"] for m in ms) / len(ms)
                print(f"  {n:22s} avg {avg:.3f} | pass {pass_rate:4.0%} (>= {threshold}) "
                      f"| scored {len(scored)}/{len(ms)} | errors {n_err}")
            else:
                print(f"  {n:22s} no scores | errors {n_err}")
    first_err = next(
        ((r["query"], n, m["error"]) for r in results for n, m in r["metrics"].items() if m["error"]),
        None,
    )
    if first_err:
        print(f"\nfirst error: [{first_err[1]}] {first_err[0][:50]!r} -> {first_err[2]}")
    print(f"\ndetails saved to {RESULTS_PATH}")


async def run(rows: list[dict], metric_names: list[str]) -> list[dict]:
    sem = asyncio.Semaphore(MAX_CONCURRENCY)
    lock = asyncio.Lock()
    results: list = [None] * len(rows)
    print(f"Evaluating {len(rows)} row(s) on {metric_names} (max {MAX_CONCURRENCY} cases at a time)...\n")
    await asyncio.gather(*[
        eval_one(i, len(rows), r, metric_names, sem, results, lock)
        for i, r in enumerate(rows)
    ])
    return results


def main():
    global RESULTS_PATH, CONTEXT_KEY, MAX_CONCURRENCY

    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=INPUT_PATH)
    ap.add_argument("--output", default=RESULTS_PATH)
    ap.add_argument("--limit", type=int, default=None, help="only first N rows")
    ap.add_argument("--metrics", nargs="+", default=list(METRIC_SPECS), choices=list(METRIC_SPECS))
    ap.add_argument("--context-key", default=CONTEXT_KEY)
    ap.add_argument("--concurrency", type=int, default=MAX_CONCURRENCY)
    args = ap.parse_args()

    RESULTS_PATH, CONTEXT_KEY, MAX_CONCURRENCY = args.output, args.context_key, args.concurrency

    rows = json.load(open(args.input, encoding="utf-8"))
    if args.limit:
        rows = rows[: args.limit]

    # ONE asyncio.run: async OpenAI client ek hi event loop mein rehna chahiye
    results = asyncio.run(run(rows, args.metrics))
    print_summary(results, args.metrics)


if __name__ == "__main__":
    main()