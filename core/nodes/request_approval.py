from langchain_core.runnables import RunnableConfig
from langgraph.types import interrupt

from core.state import AgentState


def request_approval(state: AgentState, config: RunnableConfig) -> dict:
    """
    高风险补偿需要人工审批。此节点会 interrupt 整个图，
    直到客服后台通过 API 提交审批结果。

    幂等性注意：interrupt() 之前不能有副作用。
    审批推送通知应放在图外（见下方 4.3 的监听方案）。
    """
    comp = state.get("compensation", {})
    plan = comp.get("plan", {})
    thread_id = config.get("configurable", {}).get("thread_id")
    # ===== 图暂停在这里 =====
    # 客服后台恢复时，resume 传入审批结果 dict
    approval = interrupt(
        {
            "type": "compensation_approval",
            "thread_id": thread_id,  # 需要在入口处传入
            "order_id": state.get("order_id"),
            "user_id": state.get("order_info", {}).get("user_id"),
            "compensation": plan,
            "reason": f"{comp.get('trigger')}: {comp.get('detail')}",
            "question": f"订单 {state.get('order_id')} 申请发放{plan.get('desc')}，是否批准？",
        }
    )
    # approval 形如：{"approved": True/False, "approver": "kf_001", "note": "..."}
    # ===== 恢复后从这里继续 =====

    if approval.get("approved"):
        return {
            "compensation": {**comp, "approved_by": approval.get("approver")},
            "needs_approval": False,  # 清掉标记，避免再次进入
        }
    else:
        # 审批被拒 → 清空补偿方案，走普通回复
        return {
            "compensation": None,
            "needs_approval": False,
            "rejection_note": approval.get("note", ""),
        }
