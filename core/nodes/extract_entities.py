import re

from core.state import AgentState
from core.structure_data import IntentType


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
        # result = extract_structure_llm.invoke(
        #     [
        #         SystemMessage(content=EXTRACT_ENTITY_ORDER_SYS_PROMPT),
        #         HumanMessage(content=state["user_query"]),
        #     ]
        # )
        # if result.id in ("null", "None", "NONE", ""):
        #     result.id = None
        # return {"order_id": result.id}
        user_query = state.get("user_query", "")
        print(f"用户问题：{user_query}")
        order_id = None
        # 只有在查订单/物流/退款的意图下，才去提取订单号

        order_match = re.search(r"(DD\d+)", user_query, re.IGNORECASE)
        print(f"订单匹配结果：{order_match}")
        if order_match:
            order_id = order_match.group(1).upper()
        else:
            # 兼容用户只发了纯数字的情况（比如 "12345"）
            pure_num_match = re.search(r"\b(\d{5,15})\b", user_query)
            if pure_num_match:
                order_id = "DD" + pure_num_match.group(1)

        # 商品信息同理，如果有特定的商品编号格式可以提取
        # ...

        return {
            "order_id": order_id,
        }
    else:
        return {}
