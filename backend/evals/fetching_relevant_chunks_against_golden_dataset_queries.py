import argparse
import asyncio
import json
import time
import traceback

from dotenv import load_dotenv

load_dotenv()

import modal
from deepeval.metrics import ContextualPrecisionMetric
from deepeval.test_case import LLMTestCase

from evals.fallback_judge import FallbackJudge
from evals.harness import load_goldens
from services.retrieval_service import retrieve_relevant_chunks

parsing_and_embedding_model = modal.Cls.from_name(
    "parsing_and_embedding_generator", "ParsingEmbeddingModel"
)
GOLDEN_LIST = []
ID = 1
GOLDEN_PATH = "goldens/retriever_goldens.json"
RESULTS_PATH = "goldens/golden_dataset.json"
DOC_ID = "9c62fdb3e7d84c989ae6ad6b8175878f"
THRESHOLD = 0.7
MAX_CONCURRENCY = 30  # lower to 2-3 if you see 429s, raise if Euri allows more

judge = FallbackJudge()


async def build_one(modal_obj, g: dict) -> LLMTestCase:
    global ID
    emb = await modal_obj.embed_query.remote.aio(g["query"])
    retrieved = await retrieve_relevant_chunks(DOC_ID, emb, g["query"])
    json_obj = {"id": ID, "query": g["query"], "ideal_answer": g["ideal_answer"], "retrieval_context": [d["content"] for d in retrieved]}
    ID = ID + 1
    GOLDEN_LIST.append(json_obj)
    return LLMTestCase(
        input=g["query"],
        expected_output=g["ideal_answer"],
        retrieval_context=[d["content"] for d in retrieved],
        actual_output="(generator not evaluated in this run)",
    )


async def run(limit: int | None) -> list[dict]:
    goldens = load_goldens(GOLDEN_PATH)
    if limit:
        goldens = goldens[:limit]

    modal_obj = parsing_and_embedding_model()
    sem = asyncio.Semaphore(MAX_CONCURRENCY)

    # Step 1: retrieval for all goldens in parallel
    async def build_limited(g):
        async with sem:
            return await build_one(modal_obj, g)

    test_cases = await asyncio.gather(*[build_limited(g) for g in goldens])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None, help="only run first N goldens")
    args = parser.parse_args()

    # ONE asyncio.run for everything: the async OpenAI client and modal calls
    # must live in the same event loop
    results = asyncio.run(run(args.limit))
    global GOLDEN_LIST
    global RESULTS_PATH
    import json
    json.dump(GOLDEN_LIST, open(RESULTS_PATH, "w")) 


if __name__ == "__main__":
    main()