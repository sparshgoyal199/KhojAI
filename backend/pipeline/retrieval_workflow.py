from langgraph.graph import StateGraph, START, END
from typing import TypedDict, Literal, Optional
from langgraph.graph.message import add_messages
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage
from typing import Annotated
from services.retrieval_service import response_generator, retrieve_relevant_chunks, creating_user_prompt
from services.embedding_service import generate_embeddings
from langchain_core.messages import SystemMessage, RemoveMessage, ToolMessage
from pipeline.prompt import system_prompt
from langchain.tools import tool, ToolRuntime
from langgraph.prebuilt import ToolNode, tools_condition
from core.checkpointer import checkpointer 

class retrievalState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    pdf_id: str
    summary: str

retrieve_garph = StateGraph(retrievalState)

@tool
async def rag_tool(query: str, runtime: ToolRuntime):
    """Search the knowledge base for passages relevant to a query... (docstring omitted for brevity)"""
    pdf_id = runtime.state["pdf_id"]
    embedded_query = await generate_embeddings(query=query,chunks=None)
    relevant_chunks_payload = await retrieve_relevant_chunks(pdf_id, embedded_query, query)
    return relevant_chunks_payload

tools = [rag_tool]
tool_node = ToolNode(tools)

async def chat_model(state: retrievalState):
    print("\n" + "="*50)
    print("🤖 [NODE: CHAT_MODEL] Running...")
    
    system_content = system_prompt
    if state.get("summary"):
        print(f"🧠 [CHAT_MODEL] Injecting existing summary into System Prompt.")
        system_content += f"\n\nSummary of previous conversation:\n{state['summary']}"
        
    # Debug: Show exactly what is being sent to the LLM
    print(f"📨 [CHAT_MODEL] Sending {len(state['messages'])} messages to LLM.")
    print(f"   Message Types: {[msg.type for msg in state['messages']]}")
    
    messages = [SystemMessage(content=system_content)] + state["messages"]
    response = await response_generator(messages=messages)
    
    print(f"✅ [CHAT_MODEL] LLM replied. (Tool calls requested: {bool(response.tool_calls)})")
    return {"messages": [response]}

async def summarize_and_cleanup(state: retrievalState):
    print("\n" + "="*50)
    print("🧹 [NODE: CLEANUP] Running...")
    msgs = state["messages"]
    print(f"📥 [CLEANUP] Total messages entering node: {len(msgs)}")
    
    removals = []
    
    # --- STEP 1: ALWAYS clean up transient Tool/AI messages ---
    for m in msgs:
        if isinstance(m, ToolMessage):
            removals.append(RemoveMessage(id=m.id))
        elif isinstance(m, AIMessage) and not m.content and m.tool_calls:
            removals.append(RemoveMessage(id=m.id))
            
    if len(removals) > 0:
        print(f"🗑️ [CLEANUP] Step 1: Found {len(removals)} transient (Tool/Empty AI) messages to remove.")
    else:
        print(f"✨ [CLEANUP] Step 1: No transient messages found in this turn.")

    # --- STEP 2: Check if we need to summarize ---
    clean_msgs = [m for m in msgs if not isinstance(m, ToolMessage) and not (isinstance(m, AIMessage) and not m.content)]
    human_indices = [i for i, m in enumerate(clean_msgs) if isinstance(m, HumanMessage)]
    
    print(f"🔍 [CLEANUP] Step 2: Clean conversation length is {len(clean_msgs)}. Human turns: {len(human_indices)}")
    
    new_summary = state.get("summary", "")
    
    if len(human_indices) >= 8:
        print(f"🚨 [CLEANUP] Threshold reached (8+ turns). Triggering Summarization!")
        split_idx = human_indices[-3]
        print(f"✂️ [CLEANUP] Splitting history at index {split_idx} (Keeping last 3 turns).")
        
        msgs_to_summarize_and_remove = clean_msgs[:split_idx]
        
        history_text = ""
        for m in msgs_to_summarize_and_remove:
            if isinstance(m, HumanMessage):
                history_text += f"User: {m.content}\n"
            elif isinstance(m, AIMessage):
                history_text += f"AI: {m.content}\n"
                
        print(f"📝 [CLEANUP] Text being sent to Summarizer:\n---\n{history_text.strip()}\n---")
        
        summary_prompt = [
            SystemMessage(content="Summarize the following conversation concisely, retaining key facts and context. Do not include conversational filler."),
            HumanMessage(content=history_text)
        ]
        
        summary_res = await response_generator(messages=summary_prompt)
        print(f"📝 [CLEANUP] New Summary Generated: {summary_res.content}")
        
        if new_summary:
            new_summary = f"{new_summary}\n\n{summary_res.content}"
        else:
            new_summary = summary_res.content
            
        removals.extend([RemoveMessage(id=m.id) for m in msgs_to_summarize_and_remove])
        print(f"🗑️ [CLEANUP] Added {len(msgs_to_summarize_and_remove)} old messages to removal list.")
    else:
        print(f"⏳ [CLEANUP] Not enough turns to summarize yet (Need 8, have {len(human_indices)}).")

    # --- STEP 3: Return ---
    if removals or new_summary != state.get("summary", ""):
        print(f"🚀 [CLEANUP] Exiting. Removing {len(removals)} total messages.")
        return {
            "messages": removals,
            "summary": new_summary
        }
        
    print(f"💤 [CLEANUP] Exiting. No changes made.")
    return {}

# Graph Construction
retrieve_garph.add_node("chat_model", chat_model)
retrieve_garph.add_node("tools", tool_node)
retrieve_garph.add_node("cleanup", summarize_and_cleanup)

retrieve_garph.add_edge(START, "chat_model")

retrieve_garph.add_conditional_edges(
    "chat_model",
    tools_condition,
    {
        "tools": "tools",
        END: "cleanup" 
    }
)
retrieve_garph.add_edge('tools', 'chat_model')
retrieve_garph.add_edge("cleanup", END)

_graph = None 

def get_graph():
    global _graph
    if _graph is None:
        from core.checkpointer import checkpointer
        _graph = retrieve_garph.compile(checkpointer=checkpointer) 
    return _graph