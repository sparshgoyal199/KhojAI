import uuid
from fastapi import HTTPException
from qdrant_client import models
import asyncio
from core.qdrant import client

async def exist_collection(pdf_id: str) -> bool:
    try:
        await client.get_collection(pdf_id)
        return True
    except Exception:
        return False

async def create_collection(pdf_id: str):
    await client.create_collection(
        collection_name=pdf_id,
        vectors_config={
            "content_dense_vector": models.VectorParams(
                size=2560,
                distance=models.Distance.DOT,
                hnsw_config=models.HnswConfigDiff(
                    m=32,
                    ef_construct=64,
                    full_scan_threshold=100
                ),
                quantization_config=models.ScalarQuantization(
                    scalar=models.ScalarQuantizationConfig(
                        type=models.ScalarType.INT8,
                        always_ram=True,
                        quantile=0.99
                    )
                ),
                on_disk=True
            )
        },
        sparse_vectors_config={
            "heading_sparse_vector": models.SparseVectorParams(
                index=models.SparseIndexParams(on_disk=False),
                modifier=models.Modifier.IDF
            )
        },
    )

def build_and_upload_points(pdf_id: str, chunks_payload: list[dict], vectors: list[list[float]], avg_doc_length: float) -> list[models.PointStruct]:
    points = [
        models.PointStruct(
            id=uuid.uuid4().hex,
            vector={
                "content_dense_vector": vector,
                "heading_sparse_vector": models.Document(
                    text=payload["heading"] or "",
                    options={"language": "english", "avg_len": avg_doc_length},
                    model="Qdrant/bm25",
                ),
            },
            payload={
                "heading": payload["heading"],
                "content": payload["content"],
                "page_no": payload["page_no"],
                "filename": payload["filename"]
            },
        )
        for payload, vector in zip(chunks_payload, vectors)
    ]
    client.upload_points(
            collection_name=pdf_id,
            batch_size=64,
            parallel=4,
            points=points
    )

async def store_vectors(pdf_id: str, chunks: list[dict], vectors: list[list[float]], avg_doc_length: float):
    if not await exist_collection(pdf_id):
        await create_collection(pdf_id)
    await asyncio.to_thread(build_and_upload_points, pdf_id, chunks, vectors, avg_doc_length)

async def delete_collection(pdf_id: str):
    if await exist_collection(pdf_id):
        await client.delete_collection(pdf_id)

async def retrieve_results(pdf_id: str, prefetch: list[models.Prefetch]):
    try:
        results = await client.query_points(
            collection_name=pdf_id,
            prefetch=prefetch,
            query=models.RrfQuery(rrf=models.Rrf(weights=[1.5, 1.0])),
            search_params=models.SearchParams(
                quantization=models.QuantizationSearchParams(rescore=False)
            ),
            with_payload=True,
            limit=5,
        )
        return results
    except Exception as e:
        # If Qdrant returns 404 (collection not found)
        if "not found" in str(e).lower() or getattr(e, "status_code", None) == 404:
            raise HTTPException(
                status_code=403,
                detail=f"Session {pdf_id} not found. Please reupload the document and try again."
            )
        raise
