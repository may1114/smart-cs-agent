from langgraph.graph import END, StateGraph

from core.nodes.ask_for_order import ask_for_order
from core.nodes.call_tools import call_tools
from core.nodes.classify_intent import classify_intent
from core.nodes.create_need_approve import create_need_approve
from core.nodes.escalate_to_human import escalate_to_human
from core.nodes.extract_entities import extract_entities
from core.nodes.generate_reply import generate_reply
from core.nodes.issue_compensation import issue_compensation
from core.nodes.make_decision import make_decision
from core.nodes.request_approval import request_approval
from core.nodes.retrieve_knowledge import get_knowledge
from core.routers import (
    route_after_approval,
    route_after_ask,
    route_after_create_approval,
    route_after_decision,
    route_after_extract,
    route_after_issue_compensation,
)
from core.state import AgentState


def build_graph():
    workflow = StateGraph(AgentState)
    # --- 添加节点 ---
    workflow.add_node("classify_intent", classify_intent)
    workflow.add_node("extract_entities", extract_entities)
    workflow.add_node("ask_for_order", ask_for_order)
    workflow.add_node("issue_compensation", issue_compensation)
    workflow.add_node("request_approval", request_approval)
    workflow.add_node("create_approval_ticket", create_need_approve)
    workflow.add_node("call_tools", call_tools)
    workflow.add_node("retrieve_knowledge", get_knowledge)
    workflow.add_node("make_decision", make_decision)
    workflow.add_node("reply", generate_reply)
    workflow.add_node("escalate", escalate_to_human)

    # --- 设置入口 ---
    workflow.set_entry_point("classify_intent")
    # --- 添加边（顺序流转） ---
    workflow.add_edge("classify_intent", "extract_entities")
    workflow.add_conditional_edges(
        "extract_entities",
        route_after_extract,
        {
            "call_tools": "call_tools",
            "retrieve_knowledge": "retrieve_knowledge",
            "ask_for_order": "ask_for_order",
        },
    )
    workflow.add_conditional_edges(
        "ask_for_order",
        route_after_ask,
        {
            "call_tools": "call_tools",
            "ask_for_order": "ask_for_order",
        },
    )
    # --- 工具调用后进入知识库检索 ---
    workflow.add_edge("call_tools", "make_decision")
    workflow.add_edge("retrieve_knowledge", "make_decision")
    workflow.add_conditional_edges(
        "make_decision",
        route_after_decision,
        {
            "escalate": "escalate",
            "generate_reply": "reply",
            "create_approval_ticket": "create_approval_ticket",
            "issue_compensation": "issue_compensation",
        },
    )
    workflow.add_conditional_edges(
        "create_approval_ticket",
        route_after_create_approval,
        {"request_approval": "request_approval", "generate_reply": "reply"},
    )
    workflow.add_conditional_edges(
        "request_approval",
        route_after_approval,
        {
            "issue_compensation": "issue_compensation",
            "generate_reply": "reply",
        },
    )
    workflow.add_conditional_edges(
        "issue_compensation",
        route_after_issue_compensation,
        {"escalate": "escalate", "end": END},
    )
    workflow.add_edge("reply", END)
    workflow.add_edge("escalate", END)
    return workflow
