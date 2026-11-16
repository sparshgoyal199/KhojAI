from langgraph.graph import StateGraph, START, END
from langgraph.types import interrupt, Command
from typing import TypedDict
import sqlite3
from langgraph.checkpoint.sqlite import SqliteSaver

# --- Checkpointer Setup ---
conn = sqlite3.connect("checkpoints.sqlite", check_same_thread=False)
checkpointer = SqliteSaver(conn)

# --- Subgraph Definition ---
class sub_state(TypedDict):
    Name: str

sub_builder = StateGraph(sub_state)

def name(state: sub_state):
    # 1. Pause and ask for external input
    human_name = interrupt("Please provide a name:")
    # 2. When resumed, this value becomes the node's output
    return {"Name": human_name}

sub_builder.add_node("name", name)
sub_builder.add_edge(START, "name")
sub_builder.add_edge("name", END)

# Inherited mode (None) - allows interrupts, starts fresh each run
sub_graph = sub_builder.compile(checkpointer=None)

# --- Parent Graph Definition ---
class par_state(TypedDict):
    Age: int

par_builder = StateGraph(par_state)

def age(state: par_state):
    age = state.get("Age", 0) + 1
    # The subgraph will pause here; the parent run is suspended
    sub = sub_graph.invoke({})
    print("Is it running on first turn?")
    return {"Age": age}

par_builder.add_node("age", age)
par_builder.add_edge(START, "age")
par_builder.add_edge("age", END)

par_graph = par_builder.compile(checkpointer=checkpointer)

# --- Execution ---
config = {"configurable": {"thread_id": "123"}}

# First invocation - hits the interrupt
first_run = par_graph.invoke({}, config=config)
print("Interrupt detected:", first_run.get("__interrupt__"))

# Resume the paused run with the human's response
print()
print("Resume run start from this line")
print(64 * "*")
resumed_run = par_graph.invoke(Command(resume="Sparsh"), config=config)
print("Final state:", resumed_run)