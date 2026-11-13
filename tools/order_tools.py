import httpx
from langchain.tools import tool

from config.settings import settings


@tool
def order_query(order_id: str) -> dict:
    """
    订单查询工具，根据订单ID查询订单信息,
    包括：
      - 订单状态（待付款/已付款/已发货/运输中/已签收/已取消）
      - 下单时间、支付时间、预计发货时间
      - 商品列表和金额
      - 收货地址

      参数:
          order_id: 订单的唯一标识符（通常是数字或字母数字组合）

      返回:
          包含订单详细信息的字典。

    """
    try:
        response = httpx.get(
            f"{settings.ecommerce_api_base}/orders/{order_id}/",
            headers={"Authorization": f"Bearer {settings.ecommerce_api_token}"},
        )
        if response.status_code != 200:
            return {"error": "订单系统错误，请稍后重试或转人工"}
    except httpx.TimeoutException:
        return {"error": "订单系统超时，请稍后重试或转人工"}
    return response.json()
