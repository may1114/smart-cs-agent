"""
根据 context和compensation， 使用llm生成回复
"""

import json

from langchain.messages import HumanMessage, SystemMessage

from core.state import AgentState
from core.structure_data import llm
from feedback import trigger_evaluation


def generate_reply(state: AgentState) -> dict:
    # 构建上下文文本
    context_parts = []
    if state.get("order_info"):
        context_parts.append(
            f"订单信息: {json.dumps(state.get('order_info'), ensure_ascii=False)}"
        )
    if state.get("logistics_info"):
        context_parts.append(
            f"物流信息: {json.dumps(state.get('logistics_info'), ensure_ascii=False)}"
        )
    if state.get("product_info"):
        context_parts.append(
            f"商品信息: {json.dumps(state.get('product_info'), ensure_ascii=False)}"
        )
    if state.get("context"):
        context_parts.append(f"【知识库参考】{' '.join(state.get('context', []))}")
    if state.get("compensation"):
        context_parts.append(
            f"【补偿方案】{json.dumps(state.get('compensation'), ensure_ascii=False)}"
        )
    context_text = "\n".join(context_parts)
    system_prompt = """你是一个专业的电商客服代表。根据提供的信息，用友好、专业的语气回复用户。
    要求：
    1. 先直接回答用户的核心问题
    2. 如果有补偿方案，自然地告知用户
    3. 如果无法解决，主动建议转人工客服
    4. 不要编造信息，只使用提供的上下文
    5. 回复控制在 200 字以内"""

    response = llm.invoke(
        [
            SystemMessage(content=system_prompt),
            HumanMessage(
                content=f"用户问题：{state['user_query']}\n\n上下文信息：\n{context_text}"
            ),
        ]
    )
    # 组装返回，更新 state
    updates = {
        "final_answer": response.content,
        "messages": [response],
    }
    # 触发异步评估（不阻塞用户响应）
    # 注意：这里需要 state 里包含评估所需的所有信息，
    # 但 final_answer 还没合并到 state，所以要先合并
    eval_state = {**state, **updates}
    trigger_evaluation(eval_state)
    return updates
