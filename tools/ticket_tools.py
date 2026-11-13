import httpx
from langchain.tools import tool

from config.settings import settings


@tool
def create_ticket(order_id: str, thread_id: str, reason: str, amount: int) -> dict:
    """
    Create a new ticket with the given details.

    Args:
        order_id: 订单ID
        thread_id: 会话ID
        reason: 工单理由
        amount: 金额

    Returns:
        A dictionary containing the ticket details
    """

    response = httpx.post(
        f"{settings.ecommerce_api_base}/tickets/",
        json={
            "order_id": order_id,
            "thread_id": thread_id,
            "reason": reason,
            "amount": amount,
            "reporter": "smart-cs-agent",
            "assignee": "auto",
        },
        headers={"Authorization": f"Bearer {settings.ecommerce_api_token}"},
        timeout=5,
    )
    if response.status_code != 201:
        return {
            "error": "Ticket system error, please try again later or contact support"
        }
    return response.json()
