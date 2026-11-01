"""
自动评估触发器。

在 generate_reply 节点生成回复后调用，异步执行评估，不阻塞用户响应。

关键设计：
- 评估通过 asyncio.create_task 在后台跑，用户立即拿到回复
- 评估结果写入 LangSmith，与主 trace 通过 run_id 关联
- 评估失败不抛异常，只打日志
"""

import asyncio
import json
import logging

from langsmith.run_helpers import get_current_run_tree

from feedback.collector import (
    FEEDBACK_KEY_FAITHFULNESS,
    FEEDBACK_KEY_RELEVANCE,
    FEEDBACK_KEY_SUFFICIENCY,
    submit_llm_feedback,
)
from feedback.evaluators import run_all_evaluators

logger = logging.getLogger(__name__)


def build_eval_context(state: dict) -> str:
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
    return "\n\n".join(context_parts) if context_parts else "（无上下文信息）"


# ============================================================
# 触发评估
# ============================================================
def trigger_evaluation(
    state: dict,
    run_id: str | None = None,
) -> None:
    """
    在回复生成后触发异步评估。

    调用方式（在 generate_reply 节点里）：
        trigger_evaluation(state)

    函数内部会：
    1. 从 LangSmith 上下文获取当前 run_id
    2. 提取评估所需的 question / context / answer
    3. 用 asyncio.create_task 异步执行评估
    4. 评估结果写入 LangSmith

    参数:
        state:  Agent 状态（包含 user_query、context、final_answer 等）
        run_id: 显式指定的 run_id；不传则从 LangSmith 上下文自动获取
    """
    # 1. 获取 run_id
    if run_id is None:
        run_tree = get_current_run_tree()
        if run_tree is None:
            logger.warning(
                "无法获取 LangSmith run_tree，跳过自动评估。"
                "可能原因：LANGSMITH_TRACING 未开启，或不在 trace 上下文中调用。"
            )
            return
        run_id = str(run_tree.id)
        # ---- 提取评估所需信息 ----
        question = state.get("user_query", "")
        answer = state.get("final_answer", "")
        context = build_eval_context(state)
        if not question or not answer:
            logger.warning("question 或 answer 为空，跳过评估")
            return
        try:
            loop = asyncio.get_running_loop()
            loop.create_task(_evaluate_and_submit(question, context, answer, run_id))
        except RuntimeError:
            # 不在事件循环中（如单测里直接调用），同步执行
            # 单测场景不需要异步，直接跑完即可
            logger.debug("不在事件循环中，同步执行评估")
            _evaluate_and_submit_sync(question, context, answer, run_id)


# ============================================================
# 异步评估 + 提交
# ============================================================
async def _evaluate_and_submit(
    question: str,
    context: str,
    answer: str,
    run_id: str,
) -> None:
    """
    异步执行评估并写入 LangSmith。

    用 asyncio.to_thread 把同步的评估器调用放到线程池，
    避免阻塞事件循环。
    """
    try:
        results = await asyncio.to_thread(run_all_evaluators, question, context, answer)
        # 逐个写入 LangSmith
        key_map = {
            "faithfulness": FEEDBACK_KEY_FAITHFULNESS,
            "answer_relevance": FEEDBACK_KEY_RELEVANCE,
            "context_sufficiency": FEEDBACK_KEY_SUFFICIENCY,
        }
        for eval_name, key in key_map.items():
            if eval_name in results:
                result = results[eval_name]
                await asyncio.to_thread(
                    submit_llm_feedback,
                    run_id,
                    key,
                    result["score"],
                    result["reason"],
                )
        logger.info(
            f"自动评估完成: run_id={run_id}, "
            f"scores={ {k: round(v['score'], 2) for k, v in results.items()} }"
        )

    except Exception as e:
        # 评估失败不能影响主流程
        logger.error(f"自动评估失败: run_id={run_id}, error={e}")


# ============================================================
# 同步评估（供单测使用）
# ============================================================
def _evaluate_and_submit_sync(
    question: str,
    context: str,
    answer: str,
    run_id: str,
) -> None:
    """同步版本的评估 + 提交，用于单测或无事件循环的场景。"""
    try:
        results = run_all_evaluators(question, context, answer)

        key_map = {
            "faithfulness": FEEDBACK_KEY_FAITHFULNESS,
            "answer_relevance": FEEDBACK_KEY_RELEVANCE,
            "context_sufficiency": FEEDBACK_KEY_SUFFICIENCY,
        }

        for eval_name, key in key_map.items():
            if eval_name in results:
                result = results[eval_name]
                submit_llm_feedback(
                    run_id,
                    key,
                    result["score"],
                    result["reason"],
                )

        logger.info(f"同步评估完成: run_id={run_id}")

    except Exception as e:
        logger.error(f"同步评估失败: {e}")
