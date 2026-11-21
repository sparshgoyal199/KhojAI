import json
import uuid
from langchain_core.messages import AIMessage, HumanMessage
import core.db as core_db
from pipeline.retrieval_workflow import get_graph
from services.pdf_service import make_pdf_id_to_str
import asyncio

async def get_or_create_session(pdf_id: str, user_id: str | None, guest_name: str | None = None) -> dict:
    normalized_id = make_pdf_id_to_str(pdf_id)
    query = core_db.supabase_client.table("chat_sessions").select("*").eq("pdf_id", normalized_id)
    query = query.eq("user_id", user_id) if user_id else query.eq("guest_name", guest_name)
    existing = await query.execute()

    if existing.data:
        return existing.data[0]

    thread_id = str(uuid.uuid4())
    result = await core_db.supabase_client.table("chat_sessions").insert({
        "pdf_id": normalized_id,
        "user_id": user_id,
        "guest_name": guest_name,
        "langgraph_thread_id": thread_id,
    }).execute()
    return result.data[0]

async def save_message(session_id: str, role: str, content: str) -> dict:
    result = await core_db.supabase_client.table("chat_messages").insert({
        "session_id": session_id,
        "role": role,
        "content": content,
    }).execute()
    return result.data[0]

async def get_messages_for_session(session_id: str) -> list[dict]:
    result = (
        await core_db.supabase_client.table("chat_messages")
        .select("*")
        .eq("session_id", session_id)
        .order("created_at", desc=False)
        .execute()
    )
    return result.data

async def generate_chat_stream(session_id: str, thread_id: str, pdf_id: str, query_text: str):
    retrieval_workflow = get_graph()
    config = {"configurable": {"thread_id": thread_id}}
    initial_state = {"messages": [HumanMessage(query_text)], "pdf_id": pdf_id}
    save_user_task = asyncio.create_task(save_message(session_id, "user", query_text))
    full_response = ""
    async for message_chunk, _ in retrieval_workflow.astream(
        initial_state,
        config=config,
        stream_mode="messages"
    ):
        if isinstance(message_chunk, AIMessage):
            data = {"delta": message_chunk.content}
            full_response += message_chunk.content
            yield f"data: {json.dumps(data)}\n\n"

    await save_user_task
    await save_message(session_id, "assistant", full_response)
    yield 'data: {"delta":"done"}\n\n'
