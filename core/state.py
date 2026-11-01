import operator
from typing import Annotated, NotRequired, TypedDict


class AgentState(TypedDict):
    """
    Agent 全局状态，在 LangGraph 所有节点之间流转。
    使用 Annotated + operator.add 可以让列表类型的字段自动累加，
    而不是被覆盖 —— 这在多次工具调用时非常关键。
    """

    # 对话相关的
    message: Annotated[list, operator.add]
    user_query: str

    intent: NotRequired[str]
    urgency: NotRequired[str]  # 紧急状态：high/medium/low

    order_id: NotRequired[str]  # 订单ID
    user_id: NotRequired[str]  # 用户ID
    product_id: NotRequired[str]  # 商品ID

    # 工具调用结果（业务API）
    order_info: NotRequired[dict]  # 订单信息
    logistics_info: NotRequired[dict]  # 物流信息
    product_info: NotRequired[dict]  # 商品信息

    # RAG 检查结果
    context: NotRequired[list[str]]  # 知识库搜索的上下文

    # 决策结果
    action: NotRequired[str]  # 建议动作：reply, compensate, escalate
    compensation: NotRequired[dict]  # 补偿信息：补偿类型、补偿金额、补偿原因

    # 最终回复
    final_answer: NotRequired[str]  # 最终回复内容
    needs_human: NotRequired[bool]  # 是否需要人工介入
