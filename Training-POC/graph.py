from typing import TypedDict
from langgraph.graph import StateGraph
from agents.chat_agent import chat_router

class ChatState(TypedDict, total=False):
    question: str
    session_id: str
    answer: str

def build_graph():
    g = StateGraph(ChatState)          # ← mandatory in recent LangGraph
    g.add_node("chat", chat_router)    # node takes/returns partial state
    g.set_entry_point("chat")
    return g.compile()

compiled_graph = build_graph()
