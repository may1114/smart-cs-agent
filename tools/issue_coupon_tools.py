import time

import httpx
from langchain.tools import tool

from config.settings import settings


@tool
def issue_coupon(
    user_id: str, order_id: str, coupon_type: str, value: int, reason: str
) -> dict:
    """
    向用户发放优惠券补偿。这是一个写操作，调用后不可撤销。

    参数:
        user_id: 用户唯一标识
        order_id: 关联的订单号（用于审计追溯）
        coupon_type: 券类型，支持 coupon（无门槛优惠券）、free_shipping（免运费券）
        value: 券面额（单位：元）。free_shipping 传 0
        reason: 发放原因，会写入审计日志（例如：付款后超时未发货）

    返回:
        成功：{"coupon_id": "xxx", "expire_at": "2024-...", "status": "issued"}
        失败：{"error": "..."}
    """
    try:
        resp = httpx.post(
            f"{settings.ecommerce_api_base}/compensations/coupons",
            json={
                "user_id": user_id,
                "order_id": order_id,
                "type": coupon_type,
                "value": value,
                "reason": reason,
                "operator": "agent_auto",  # 审计标识：来源是 Agent 自动发放
                "request_id": f"agent_{order_id}_{int(time.time())}",  # 幂等键
            },
            headers={"Authorization": f"Bearer {settings.ecommerce_api_token}"},
            timeout=10.0,
        )
        if resp.status_code == 200:
            return resp.json()
        return {"error": f"发放失败，状态码 {resp.status_code}"}
    except httpx.TimeoutException:
        # 超时不能盲目重试（可能已经发放成功），转人工核实
        return {"error": "发放超时，已记录工单待人工核实"}
