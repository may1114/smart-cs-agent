from langchain_core.runnables import RunnableConfig

from core.state import AgentState
from tools.ticket_tools import create_ticket


def escalate_to_human(state: AgentState, config: RunnableConfig) -> dict:
    thread_id = config.get("configurable", {}).get("thread_id")
    ticket = create_ticket.invoke(
        {
            "order_id": state.get("order_id"),
            "thread_id": thread_id,
            "reason": f"用户问题:{state.get('user_query')},没有解决",
            "amount": 0,
        }
    )
    if "error" in ticket:
        return {"final_answer": "抱歉，工单创建失败，请稍后再试。"}
    return {
        "final_answer": f"已为您创建工单（编号：{ticket.get('ticket_id', 'N/A')}），"
        f"客服人员将在30分钟内与您联系。"
    }
