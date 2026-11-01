from typing import Any

import httpx
from langchain.tools import tool

from config.settings import settings


@tool
def create_ticket(title: str, issue_type: str, **kwargs: Any) -> dict:
    """
    Create a new ticket with the given details.

    Args:
        title: The title of the ticket
        content: The content of the ticket
        priority: The priority level of the ticket
        status: The status of the ticket

    Returns:
        A dictionary containing the ticket details
    """

    order_id = kwargs.get("order_id")
    content = f"订单号：{order_id}， 订单信息：{kwargs.get('order_info')}"
    product_id = kwargs.get("product_id")
    logistics_info = kwargs.get("logistics_info")
    urgency = kwargs.get("urgency")
    if product_id:
        content += f"商品名称：{product_id}"
    if logistics_info:
        content += f"物流信息：{logistics_info}"
    priority = 0
    if urgency == "medium":
        priority = 1
    elif urgency == "low":
        priority = 2
    response = httpx.post(
        f"{settings.ecommerce_api_base}/tickets",
        json={
            "title": title,
            "order_id": order_id,
            "issue_type": issue_type,
            "content": content,
            "priority": priority,
            "reporter": "smart-cs-agent",
            "assignee": "auto",
        },
        headers={"Authorization": f"Bearer {settings.ecommerce_api_token}"},
    )
    if response.status_code != 200:
        return {
            "error": "Ticket system error, please try again later or contact support"
        }
    return response.json()
