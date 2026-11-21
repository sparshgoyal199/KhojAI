from typing import Annotated, TypedDict
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    RemoveMessage,
    SystemMessage,
    ToolMessage,
)
from langchain.tools import ToolRuntime, tool
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from pipeline.prompt import system_prompt
from services.embedding_service import generate_embeddings
from services.retrieval_service import (
    response_generator,
    retrieve_relevant_chunks,
)

class retrievalState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    pdf_id: str
    summary: str

@tool
async def rag_tool(query: str, runtime: ToolRuntime):
    """Search the knowledge base for passages relevant to a query.

    USE WHEN: the user asks a factual, definitional, explanatory, or
    document-specific question that cannot be answered from the conversation
    alone — e.g. "what does it say about X", "explain Y", "find the section
    on Z", "summarize the part about W".

    DO NOT USE: for greetings, thanks, chit-chat, or questions about your own
    capabilities; and not when the needed information is already present in
    earlier tool results or the conversation.

    QUERY FORMAT: this search is stateless — it does not see the conversation.
    Write `query` as one self-contained search phrase that restates the full
    intent. Resolve all pronouns and references ("it", "that method", "the
    second one") into explicit terms, and drop conversational filler. Prefer
    a few focused noun phrases over a full question sentence.
    Example — instead of "what about its limitations?", use
    "limitations of the transformer attention mechanism".

    RETURNS: a list of relevant passages. Each item has `text` (the passage
    content) and `page` (the page number it came from). Use `page` for inline
    [p. X] citations. Returns an empty list when nothing relevant is found —
    in that case do not invent an answer; either retry once with a
    reformulated query or tell the user the knowledge base has no matching
    content.
    """ 
    pdf_id = runtime.state["pdf_id"]
    embedded_query = await generate_embeddings(query=query, chunks=None)
    relevant_chunks_payload = await retrieve_relevant_chunks(pdf_id, embedded_query, query)
    return relevant_chunks_payload

tools = [rag_tool]
tool_node = ToolNode(tools)

async def chat_model(state: retrievalState):
    system_content = system_prompt
    if state.get("summary"):
        system_content += f"\n\nSummary of previous conversation:\n{state['summary']}"

    messages = [SystemMessage(content=system_content)] + state["messages"]
    response = await response_generator(messages=messages)
    return {"messages": [response]}

async def summarize_and_cleanup(state: retrievalState):
    msgs = state["messages"]
    removals = []

    for m in msgs:
        if isinstance(m, ToolMessage):
            removals.append(RemoveMessage(id=m.id))
        elif isinstance(m, AIMessage) and not m.content and m.tool_calls:
            removals.append(RemoveMessage(id=m.id))

    clean_msgs = [
        m for m in msgs
        if not isinstance(m, ToolMessage) and not (isinstance(m, AIMessage) and not m.content)
    ]
    human_indices = [i for i, m in enumerate(clean_msgs) if isinstance(m, HumanMessage)]

    new_summary = state.get("summary", "")

    if len(human_indices) >= 8:
        split_idx = human_indices[-3]
        msgs_to_summarize_and_remove = clean_msgs[:split_idx]

        history_text = ""
        for m in msgs_to_summarize_and_remove:
            if isinstance(m, HumanMessage):
                history_text += f"User: {m.content}\n"
            elif isinstance(m, AIMessage):
                history_text += f"AI: {m.content}\n"

        summary_prompt = [
            SystemMessage(
                content="Summarize the following conversation concisely, retaining key facts and context. Do not include conversational filler."
            ),
            HumanMessage(content=history_text),
        ]

        summary_res = await response_generator(messages=summary_prompt)

        if new_summary:
            new_summary = f"{new_summary}\n\n{summary_res.content}"
        else:
            new_summary = summary_res.content

        removals.extend([RemoveMessage(id=m.id) for m in msgs_to_summarize_and_remove])

    if removals or new_summary != state.get("summary", ""):
        return {
            "messages": removals,
            "summary": new_summary,
        }

    return {}

retrieval_graph = StateGraph(retrievalState)
retrieval_graph.add_node("chat_model", chat_model)
retrieval_graph.add_node("tools", tool_node)
retrieval_graph.add_node("cleanup", summarize_and_cleanup)

retrieval_graph.add_edge(START, "chat_model")
retrieval_graph.add_conditional_edges(
    "chat_model",
    tools_condition,
    {
        "tools": "tools",
        END: "cleanup",
    },
)
retrieval_graph.add_edge("tools", "chat_model")
retrieval_graph.add_edge("cleanup", END)

retrieve_garph = retrieval_graph

_graph = None

def get_graph():
    global _graph
    if _graph is None:
        from core.checkpointer import checkpointer
        _graph = retrieval_graph.compile(checkpointer=checkpointer)
    return _graph
