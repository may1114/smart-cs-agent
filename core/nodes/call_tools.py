from core.state import AgentState
from tools.order_tools import order_query
from tools.product_tools import product_query


def call_tools(state: AgentState) -> dict:
    result = {}
    order_id = state.get("order_id", "")
    q_intent = state.get("intent")
    if order_id and q_intent in ["order_inquiry", "refund", "logistics"]:
        result["order_info"] = order_query.invoke({"order_id": order_id})
        logi = result["order_info"].get("logistics")
        if logi:
            result["logistics_info"] = logi
        else:
            result["logistics_info"] = None
        # result["logistics_info"] = logistics_query.invoke({"order_id": order_id})
    product_id = state.get("product_id")
    if product_id:
        result["product_info"] = product_query.invoke({"product_id": product_id})

    return result
