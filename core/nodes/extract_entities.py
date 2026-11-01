from langchain_core.messages import HumanMessage, SystemMessage

from config.prompts import (
    EXTRACT_ENTITY_ORDER_SYS_PROMPT,
    EXTRACT_ENTITY_PRODUCT_SYS_PROMPT,
)
from core.state import AgentState
from core.structure_data import IntentType, extract_structure_llm


def extract_entities(state: AgentState) -> dict:
    """
    从用户的输入中提取订单ID，或者商品名称
    如果用户意图是订单查询、物流相关、退款相关，则提取订单ID
    如果用户意图是商品查询，则提取商品名称
    """
    intent = state.get("intent")
    if intent in [
        IntentType.order_inquiry,
        IntentType.logistics,
        IntentType.refund,
    ]:
        # 提取订单ID，如果用户输入里没有订单ID，则问用户要ID
        result = extract_structure_llm.invoke(
            [
                SystemMessage(content=EXTRACT_ENTITY_ORDER_SYS_PROMPT),
                HumanMessage(content=state["user_query"]),
            ]
        )
        if result.id in ("null", "None", "NONE", ""):
            result.id = None
        return {"order_id": result.id}
    elif intent == IntentType.product:
        # 提取商品名称，如果用户输入里没有商品名称，则问用户要名称
        result = extract_structure_llm.invoke(
            [
                SystemMessage(content=EXTRACT_ENTITY_PRODUCT_SYS_PROMPT),
                HumanMessage(content=state["user_query"]),
            ]
        )
        if result.id in ("null", "None", "NONE", ""):
            result.id = None
        return {"product_id": result.id}
    else:
        return {}
