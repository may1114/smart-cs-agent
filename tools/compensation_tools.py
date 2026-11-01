from langchain.tools import tool

from business.compensation import CompensationEngine


@tool
def compensation_query(order_info: dict, logistics_info: dict):
    """
    下了订单付款后，根据订单信息和物流信息，计算补偿金额和理由
    """
    if not order_info:
        return None
    engine = CompensationEngine()
    return engine.evaluate(order_info, logistics_info)
