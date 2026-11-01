"""
发补偿券
"""

from core.state import AgentState
from tools.issue_coupon_tools import issue_coupon


def issue_compensation(state: AgentState) -> dict:
    """
    执行补偿发放。所有写操作集中在这一个节点，方便审计和回滚。
    """

    comp = state.get("compensation")
    if not comp:
        return {}  # 没有补偿方案，直接跳过

    plan = comp.get("plan", {})
    order_info = state.get("order_info", {})

    result = issue_coupon.invoke(
        {
            "user_id": order_info.get("user_id", state.get("user_id", "")),
            "order_id": state.get("order_id", ""),
            "coupon_type": plan.get("type"),
            "value": plan.get("value", 0),
            "reason": f"{comp.get('trigger')}: {comp.get('detail')}",
        }
    )

    if "error" in result:
        # 发放失败 → 记录，让回复节点告知用户已转人工
        return {
            "compensation_result": result,
            "needs_human": True,
            "final_answer": None,  # 交给 generate_reply 统一生成
        }

    return {
        "compensation_result": result,
        "compensation": {**comp, "coupon_id": result.get("coupon_id"), "issued": True},
        "final_answer": f"非常抱歉给您带来不便。我们已为您发放了 {plan.get('value', 0)} 元补偿券，已直接存入您的账户钱包，请在下次购物时使用。",
    }
