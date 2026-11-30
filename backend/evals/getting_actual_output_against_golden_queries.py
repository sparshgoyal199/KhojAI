import argparse
import asyncio
import json
import os
import time

from openai import AsyncOpenAI

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

MODEL = "qwen3-4b"  # --served-model-name wala naam
GOLDEN_DATASET_WITH_ACTUAL_OUTPUT = []
ID = 1

# Original system prompt se rag_tool, memory/summary, multi-hop tool-calling wale rules hata diye gaye hain,
# kyunki yahan context seedha message mein diya ja raha hai (single retrieval, no tool call).
SYSTEM_PROMPT = """You are an intelligent assistant that answers questions strictly from the provided context, which comes from a document/knowledge base.

### RULES:
1. **Context is the only source of truth.**
   - Answer ONLY using the context given in the user message. Do not use your pre-trained knowledge for factual or document-specific questions.
   - Never guess, assume, or invent facts that are not in the context.
   - If the context only partially answers the question, answer the part that is supported and clearly state that the rest is not available in the document.
   - If the context contains nothing useful for the question, reply exactly: "I could not find that information in the provided document."

2. **Multi-part questions:**
   - If the question has several distinct parts (for example a comparison), cover every part using the facts found in the context, then combine them into one answer.

3. **Greetings and chit-chat:**
   - For greetings, thanks, or questions about your capabilities, answer directly without using the context.

---

### RESPONSE FORMAT (CONCISENESS IS MANDATORY):
- **Be brief by default.** Answer the question directly in 1 to 3 sentences.
- **Zero filler.** Do not use introductory phrases like "Based on the document," "According to the context," or "Here is the information." Just give the answer.
- **Use bullet points ONLY for lists.** If the user asks for a list of skills or projects, use bullets. Otherwise, use a short paragraph.
- **Explicit Request Exception:** You may give a long, detailed, or multi-paragraph answer only if the user explicitly asks for it (e.g., "explain in detail", "write a full summary", "give me a deep dive").
- Do not mention "context", "chunks", or "the provided text" in the answer.
- Do not include bracketed citations, page references, source tags, or filenames in the answer.
- The final answer must be ONLY a plain string. Do NOT wrap it in JSON, a JS object, quotes, or any other structure.

---

### EXAMPLES:

**Context:** CGPA: 8.15
**Question:** What is the candidate's CGPA?
**Answer:** The candidate's CGPA is 8.15.

**Context:** Python, FastAPI, LangGraph, Qdrant, Docker
**Question:** List his technical skills.
**Answer:**
His technical skills include:
- Python
- FastAPI
- LangGraph
- Qdrant
- Docker

**Context:** Kitabay: Google Books API
KhojAI: React
**Question:** Compare the API used in the Kitabay project with the frontend framework used in the KhojAI project.
**Answer:** Kitabay used the Google Books API, while KhojAI used React for its frontend.

**Context:** Kitabay: Google Books API
**Question:** Which database does Kitabay use?
**Answer:** I could not find that information in the provided document.
"""


def build_user_message(query: str, chunks: list[str]) -> str:
    context = "\n\n".join(f"--- Chunk {i} ---\n{c}" for i, c in enumerate(chunks, 1))
    return f"Context:\n{context}\n\nQuestion: {query}"


def normalize_chunks(raw) -> list[str]:
    """retrieval_context list of str ho ya list of dict ({"text": ...}) dono chalenge."""
    if raw is None:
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


async def generate_one(client, sem, row, context_key, max_tokens):
    global GOLDEN_DATASET_WITH_ACTUAL_OUTPUT
    chunks = normalize_chunks(row.get(context_key))
    async with sem:
        t0 = time.perf_counter()
        try:
            r = await client.chat.completions.create(
                model=MODEL,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": build_user_message(row["query"], chunks)},
                ],
                temperature=0,
                max_tokens=max_tokens,
            )
            text = (r.choices[0].message.content or "").strip()
            json_obj = json_obj = {"id": row.get("id"), "query": row.get("query"), "ideal_answer": row.get("ideal_answer"), "retrieval_context": row.get("retrieval_context"), "actual_output": text}
            GOLDEN_DATASET_WITH_ACTUAL_OUTPUT.append(json_obj)
            return {**row, "actual_output": text, "error": None,
                    "gen_seconds": round(time.perf_counter() - t0, 2)}
        except Exception as e:
            return {**row, "actual_output": None, "error": repr(e)[:200],
                    "gen_seconds": round(time.perf_counter() - t0, 2)}


async def main():
    global GOLDEN_DATASET_WITH_ACTUAL_OUTPUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="goldens/golden_dataset.json")
    ap.add_argument("--output", default="goldens/golden_dataset_with_actual_output.json")
    ap.add_argument("--context-key", default="retrieval_context",
                    help="row ka wo field jisme context chunks hain")
    ap.add_argument("--concurrency", type=int, default=30,
                    help="load test se safe range: 24-32 (max-num-seqs se zyada mat rakho)")
    ap.add_argument("--max-tokens", type=int, default=512)
    args = ap.parse_args()

    url = os.environ.get("MODAL_LLM_URL")
    key = os.environ.get("MODAL_LLM_API_KEY")
    if not url or not key:
        raise SystemExit("MODAL_LLM_URL / MODAL_LLM_API_KEY set karo")

    rows = json.load(open(args.input))
    missing = [i for i, r in enumerate(rows) if not r.get(args.context_key)]
    if missing:
        print(f"[warn] {len(missing)} rows mein '{args.context_key}' khali/missing hai, e.g. index {missing[:5]}")

    client = AsyncOpenAI(base_url=url, api_key=key, timeout=600, max_retries=3)
    sem = asyncio.Semaphore(args.concurrency)

    print(f"[run] {len(rows)} rows, concurrency={args.concurrency}, context_key={args.context_key}")
    t0 = time.perf_counter()
    tasks = [generate_one(client, sem, r, args.context_key, args.max_tokens) for r in rows]

    results = []
    for done, coro in enumerate(asyncio.as_completed(tasks), 1):
        results.append(await coro)
        if done % 10 == 0 or done == len(tasks):
            print(f"  {done}/{len(tasks)} done ({time.perf_counter() - t0:.0f}s)")

    # original order wapas lao
    # order = {r["query"]: i for i, r in reversed(list(enumerate(rows)))}
    # results.sort(key=lambda r: order.get(r["query"], 0))

    json.dump(GOLDEN_DATASET_WITH_ACTUAL_OUTPUT, open(args.output, "w"))


if __name__ == "__main__":
    asyncio.run(main())