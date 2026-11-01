import httpx
from langchain.tools import tool

from config.settings import settings


@tool
def logistics_query(order_id: str) -> dict:
    """
    物流查询工具，根据订单ID查询物流信息,
    包括：
      - 物流状态（待发货/运输中/已签收/已取消）
      - 物流公司
      - 物流单号
    """
    try:
        response = httpx.get(
            f"{settings.ecommerce_api_base}/logistics/{order_id}",
            headers={"Authorization": f"Bearer {settings.ecommerce_api_token}"},
        )
        if response.status_code != 200:
            return {"error": "物流系统错误，请稍后重试或转人工"}
    except httpx.TimeoutException:
        return {"error": "物流系统超时，请稍后重试或转人工"}
    return response.json()
