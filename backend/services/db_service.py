import os
import uuid
from fastapi import HTTPException
import core.db as core_db

async def uploading_file(pdf_id: str, user_id: str, filename: str, storage_path: str, summary: str | None):
    try:
        await core_db.supabase_client.table("pdfs").insert({
            "id": pdf_id,
            "user_id": user_id,
            "filename": filename,
            "storage_path": storage_path,
            "summary": summary,
        }).execute()

        return None
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Upload failed: {e}",
        )

async def upload_storage_binary(pdf_id: str, filename: str, file_bytes: bytes):
    file_extension = os.path.splitext(filename)[1]
    unique_name = f"{uuid.uuid4().hex}{file_extension}"
    remote_path = f"uploads/{unique_name}"
    bucket_name = os.getenv("BUCKET_NAME")

    try:
        await core_db.supabase_client.storage.from_(bucket_name).upload(
            path=remote_path,
            file=file_bytes,
            file_options={"content-type": "application/pdf"},
        )
        return remote_path
    except Exception as e:
        try:
            await core_db.supabase_client.storage.from_(bucket_name).remove([remote_path])
        except Exception:
            pass

        raise HTTPException(
            status_code=500,
            detail=f"Upload failed: {e}",
        )