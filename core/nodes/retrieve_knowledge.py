from core.state import AgentState
from rag.retriever import retrieve_texts


def get_knowledge(state: AgentState) -> dict:
    result = {}
    result["context"] = retrieve_texts(state["user_query"])
    return result
