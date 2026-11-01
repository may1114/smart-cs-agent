from core.state import AgentState
from tools.ticket_tools import create_ticket


def escalate_to_human(state: AgentState) -> dict:
    ticket = create_ticket.invoke(
        {
            "title": state.get("user_query"),
            "type": "人工客服",
            "order_id": state.get("order_id"),
            "order_info": state.get("order_info"),
        }
    )
    if "error" in ticket:
        return {"final_answer": "抱歉，工单创建失败，请稍后再试。"}
    return {
        "final_answer": f"已为您创建工单（编号：{ticket.get('ticket_id', 'N/A')}），"
        f"客服人员将在30分钟内与您联系。"
    }
