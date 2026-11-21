import traceback
from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse
from dependencies import get_current_user
from models.request_models import QueryRequest
from services.chat_service import generate_chat_stream, get_or_create_session
from services.pdf_service import get_owned_pdf_or_403, get_pdf_by_share_token, make_pdf_id_to_str
import asyncio

query_router = APIRouter()

@query_router.post("/pdfs/{pdf_id}/query")
async def query_document(query: QueryRequest, pdf_id: str, current_user: dict = Depends(get_current_user)):
    try:
        normalized_pdf_id = make_pdf_id_to_str(pdf_id)
        _, session = await asyncio.gather(
        get_owned_pdf_or_403(normalized_pdf_id, current_user["id"]),
        get_or_create_session(normalized_pdf_id, current_user["id"]),
    )
        stream_gen = generate_chat_stream(
            session_id=session["id"],
            thread_id=session["langgraph_thread_id"],
            pdf_id=normalized_pdf_id,
            query_text=query.query,
        )
        return StreamingResponse(stream_gen, media_type="text/event-stream")
    except HTTPException:
        raise
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Query failed: {str(e)}")

@query_router.post("/shared/{share_token}/query")
async def guest_query_document(query: QueryRequest, share_token: str):
    try:
        if not query.guest_name or not query.guest_name.strip():
            raise HTTPException(status_code=400, detail="guest_name is required")
        pdf = await get_pdf_by_share_token(share_token)
        session = await get_or_create_session(pdf["id"], user_id=None, guest_name=query.guest_name)
        stream_gen = generate_chat_stream(
            session_id=session["id"],
            thread_id=session["langgraph_thread_id"],
            pdf_id=pdf["id"],
            query_text=query.query,
        )
        return StreamingResponse(stream_gen, media_type="text/event-stream")
    except HTTPException:
        raise
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Query failed: {str(e)}")
