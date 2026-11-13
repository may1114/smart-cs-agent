"""
决策：这里根据inent和context,来决定下一步的动作,
1. 看是否需要补偿，要补偿的话，看补偿的类型和金额，以及补偿的理由，是否需要人工审核
2. 如果需要人工审核，则返回escalate，否则返回reply

"""

from business.compensation import CompensationEngine
from core.state import AgentState


def make_decision(state: AgentState) -> dict:
    intent = state.get("intent")
    order_info = state.get("order_info", {})
    logistics_info = state.get("logistics_info", {})
    if intent in ["order_inquiry", "refund", "logistics"]:
        engine = CompensationEngine()
        compensation = engine.evaluate(order_info, logistics_info)

        if compensation:
            auto_approve = compensation.get("auto_approve", True)
            return {
                "action": "compensate",
                "compensation": compensation,
                "needs_approval": not auto_approve,
                "needs_human": False,
            }
    return {
        "action": "reply",
        "compensation": None,
        "needs_approval": False,
        "needs_human": False,
    }
