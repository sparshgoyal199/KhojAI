import asyncio
from datetime import datetime, timezone
import json
import traceback
from typing import Annotated
from fastapi import APIRouter, Depends, File, HTTPException, Request, UploadFile
from fastapi.responses import StreamingResponse
from dependencies import get_current_user
from models.response_models import UploadResponse
from pipeline.ingest_workflow import run_ingestion_pipeline

upload_router = APIRouter()

@upload_router.post("/upload")
async def upload_document(
    request: Request,
    file: Annotated[UploadFile, File(description="A file read as UploadFile")],
    current_user: dict = Depends(get_current_user),
    stream: bool = True,
):
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are allowed")

    is_stream = stream or (request.headers.get("accept") == "text/event-stream")

    if not is_stream:
        try:
            result = await run_ingestion_pipeline(file=file, user_id=current_user["id"])
            return {
                "id": result["pdf_id"],
                "filename": file.filename,
                "summary": result["summary"],
                "upload_date": datetime.now(timezone.utc),
            }
        except HTTPException:
            raise
        except Exception as e:
            traceback.print_exc()
            raise HTTPException(
                status_code=500,
                detail=f"Error occurred while uploading document: {e}",
            )

    queue: asyncio.Queue = asyncio.Queue()

    async def on_progress(step: str, status: str, message: str, data: dict = None):
        await queue.put({
            "step": step,
            "status": status,
            "message": message,
            "data": data,
        })

    async def pipeline_worker():
        try:
            result = await run_ingestion_pipeline(
                file=file,
                user_id=current_user["id"],
                on_progress=on_progress,
            )
            await queue.put({
                "step": "done",
                "status": "completed",
                "message": "Upload and ingestion complete!",
                "data": {
                    "id": result["pdf_id"],
                    "filename": file.filename,
                    "summary": result["summary"],
                    "upload_date": datetime.now(timezone.utc).isoformat(),
                },
            })
        except Exception as e:
            traceback.print_exc()
            await queue.put({
                "step": "error",
                "status": "failed",
                "message": str(e),
            })
        finally:
            await queue.put(None)

    worker_task = asyncio.create_task(pipeline_worker())

    async def event_stream():
        try:
            while True:
                item = await queue.get()
                if item is None:
                    break
                yield f"data: {json.dumps(item)}\n\n"
        except asyncio.CancelledError:
            worker_task.cancel()
            raise

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
