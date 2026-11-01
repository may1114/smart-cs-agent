import re

from langgraph.types import interrupt

from core.state import AgentState


def ask_for_order(state: AgentState) -> dict:
    """缺订单号时中断，等待用户补充"""
    user_reply = interrupt(
        {
            "type": "need_order_id",
            "question": "为了帮您查询，请提供您的订单号（例如：DD20231015001）",
            "user_query": state["user_query"],
        }
    )
    # 恢复时 user_reply 是用户输入的内容
    order_id = re.findall(r"DD\d+", user_reply)

    return {
        "order_id": order_id[0] if order_id else "null",
        "user_query": state["user_query"] + f" [补充订单号: {user_reply}]",
    }
