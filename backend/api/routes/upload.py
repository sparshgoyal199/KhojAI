from fastapi import APIRouter, Depends
from fastapi import UploadFile,File
from typing import Annotated
from dependencies import get_current_user
from fastapi import HTTPException
from models.response_models import UploadResponse
import traceback
from pipeline.ingest_workflow import run_ingestion_pipeline
from datetime import datetime, timezone

upload_router = APIRouter() 

@upload_router.post("/upload", response_model=UploadResponse)
async def upload_document(
    file: Annotated[UploadFile, File(description="A file read as UploadFile")],
    current_user: dict = Depends(get_current_user),
):
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are allowed")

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