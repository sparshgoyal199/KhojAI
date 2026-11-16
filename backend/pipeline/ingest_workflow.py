# pipeline/ingestion.py
import asyncio
import uuid
import numpy as np
from fastapi import UploadFile
from langchain_core.messages import SystemMessage, HumanMessage

from services.document_service import parse_document
from services.chunk_service import create_chunks, k_means_summarised_chunks
from services.embedding_service import generate_embeddings
from services.retrieval_service import response_generator, creating_user_prompt
from services.vector_service import store_vectors
from services.db_service import uploading_file
from services.pdf_service import make_pdf_id_to_str
from pipeline.prompt import summary_system_prompt


async def _build_summary(
    chunks_payload: list[dict],
    embedded_chunks: list[list[float]],
) -> str | None:
    """Fan-out branch: k-means summarised chunks -> LLM summary."""
    if not embedded_chunks:
        return None

    embedded_arr = np.array(embedded_chunks)

    # k-means is CPU-bound -> keep it off the event loop
    summary_chunks = await asyncio.to_thread(
        k_means_summarised_chunks,
        total_vectors=len(embedded_chunks),
        embedded_chunks=embedded_arr,
        chunks_payload=chunks_payload,
    )

    summary_prompt = creating_user_prompt(
        summary_chunks,
        query="Summarize the above context",
        messages=None,
    )
    response = await response_generator([
        SystemMessage(content=summary_system_prompt),
        HumanMessage(content=summary_prompt),
    ])
    return response.content


async def run_ingestion_pipeline(file: UploadFile, user_id: str) -> dict:
    """End-to-end ingestion: parse -> chunk -> embed -> (store || summarize) -> persist."""
    pdf_id = make_pdf_id_to_str(uuid.uuid4().hex)

    # 1. Parse (async — presumably does its own IO/thread management internally)
    structured_doc, file_bytes = await parse_document(file)

    # 2. Chunk (CPU-bound) -> off the event loop
    chunks_payload, avg_doc_length = await asyncio.to_thread(
        create_chunks, structured_doc
    )

    # 3. Embed
    embedded_chunks = await generate_embeddings(query=None, chunks=chunks_payload)

    # 4. Fan-out: store vectors + build summary in parallel (this replaces the
    #    two edges out of `embeddings_generation` in the old graph)
    summary, _ = await asyncio.gather(
        _build_summary(chunks_payload, embedded_chunks),
        store_vectors(pdf_id, chunks_payload, embedded_chunks, avg_doc_length),
    )

    # 5. Persist metadata (fan-in)
    await uploading_file(
        pdf_id=pdf_id.replace("-", ""),
        user_id=user_id,
        filename=file.filename,
        file_bytes=file_bytes,
        summary=summary,
    )

    return {"pdf_id": pdf_id, "summary": summary}