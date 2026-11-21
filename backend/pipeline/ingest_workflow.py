import asyncio
import uuid
from fastapi import UploadFile
from langchain_core.messages import HumanMessage, SystemMessage
import numpy as np
from pipeline.prompt import summary_system_prompt
from services.chunk_service import create_chunks, k_means_summarised_chunks
from services.db_service import uploading_file, upload_storage_binary
from services.document_service import parse_document
from services.embedding_service import generate_embeddings
from services.pdf_service import make_pdf_id_to_str
from services.retrieval_service import creating_user_prompt, response_generator
from services.vector_service import store_vectors

async def _build_summary(
    chunks_payload: list[dict],
    embedded_chunks: list[list[float]],
) -> str | None:
    if not embedded_chunks:
        return None

    embedded_arr = np.array(embedded_chunks)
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
    pdf_id = make_pdf_id_to_str(uuid.uuid4().hex)

    structured_doc, file_bytes = await parse_document(file)

    storage_task = asyncio.create_task(
        upload_storage_binary(pdf_id=pdf_id, filename=file.filename, file_bytes=file_bytes)
    )

    chunks_payload, avg_doc_length = await asyncio.to_thread(
        create_chunks, structured_doc
    )

    embedded_chunks = await generate_embeddings(query=None, chunks=chunks_payload)

    summary, _ = await asyncio.gather(
        _build_summary(chunks_payload, embedded_chunks),
        store_vectors(pdf_id, chunks_payload, embedded_chunks, avg_doc_length),
    )
    storage_path = await storage_task

    await uploading_file(
        pdf_id=pdf_id.replace("-", ""),
        user_id=user_id,
        filename=file.filename,
        storage_path=storage_path,
        summary=summary,
    )

    return {"pdf_id": pdf_id, "summary": summary}
