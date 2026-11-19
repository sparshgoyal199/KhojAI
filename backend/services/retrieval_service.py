from qdrant_client import models
from services.vector_service import retrieve_results

def prompt_formatter(query: str, formatted_chunks: str, history_text: str | None) -> str:
    user_prompt = f"""
        Context:
        {formatted_chunks}

        Past conversation:
        {history_text}

        Question:
        {query}
        """
    return user_prompt

def format_retrieved_chunks(relevant_chunks_payload: list[dict]) -> str:
    formatted_chunks = ""
    for idx, chunk in enumerate(relevant_chunks_payload):
        formatted_chunks += f"[chunk {idx}]\n"
        formatted_chunks += f"heading: {chunk.get('heading', '')}\n"
        formatted_chunks += f"content: {chunk.get('content', '')}\n"
        formatted_chunks += f"page_no: {chunk.get('page_no', '')}\n"
        formatted_chunks += f"filename: {chunk.get('filename', '')}\n\n"
    return formatted_chunks

def get_past_messages(messages: list) -> str:
    return "\n".join(f"{msg.type}: {msg.content}" for msg in messages)

async def retrieve_llm_response(messages: list):
    from core.llm import llm
    from pipeline.retrieval_workflow import tools
    llm_with_tools = llm.bind_tools(tools=tools)
    response = await llm_with_tools.ainvoke(messages)
    return response

retrieve__llm_response = retrieve_llm_response

async def retrieve_relevant_chunks(pdf_id: str, embedded_query: list[float], original_query: str) -> list[dict]:
    result_payload = []
    prefetch = [
        models.Prefetch(
            query=embedded_query,
            using="content_dense_vector",
            limit=20,
        ),
        models.Prefetch(
            query=models.Document(text=original_query, model="Qdrant/bm25"),
            using="heading_sparse_vector",
            limit=20,
        ),
    ]

    results = await retrieve_results(pdf_id, prefetch)
    for resp in results.points:
        result_payload.append({
            "heading": resp.payload.get("heading", ""),
            "content": resp.payload.get("content", ""),
        })
    return result_payload

def creating_user_prompt(relevant_chunks_payload: list[dict], query: str, messages: list | None = None) -> str:
    formatted_chunks = format_retrieved_chunks(relevant_chunks_payload)
    history_text = get_past_messages(messages) if messages else None
    return prompt_formatter(query, formatted_chunks, history_text)

async def response_generator(messages: list):
    return await retrieve_llm_response(messages)
