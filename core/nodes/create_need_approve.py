from langchain_core.runnables import RunnableConfig

from core.state import AgentState
from tools.ticket_tools import create_ticket


def create_need_approve(state: AgentState, config: RunnableConfig) -> dict:
    comp = state.get("compensation", {})
    plan = comp.get("plan", {})
    thread_id = config.get("configurable", {}).get("thread_id")
    ticket = create_ticket.invoke(
        {
            "order_id": state.get("order_id"),
            "thread_id": thread_id,
            "reason": f"订单 {state.get('order_id')},因{comp.get('trigger')}: {comp.get('detail')}，申请发放{plan.get('desc')}，是否批准？",
            "amount": int(plan.get("value")),
        }
    )
    if "error" in ticket:
        return {
            "compensation": None,
            "needs_approval": False,
            "final_answer": "非常抱歉，由于系统网络波动，暂时无法为您自动提交补偿申请。我已经为您记录了问题，建议您稍后重试，或直接点击下方按钮联系人工客服为您处理。",
        }
    else:
        return {
            "compensation": {**comp, "ticket_id": ticket.get("ticket_id")},
            "needs_approval": True,
        }
