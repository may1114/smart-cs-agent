"""
用户反馈收集。

前端点赞/点踩时，通过 api/feedback.py 调用这里，把反馈写入 LangSmith。
反馈通过 run_id 关联到具体的 trace，后续可以在 LangSmith UI 中按反馈筛选。
"""

import logging

from langsmith import Client

from config.settings import settings

logger = logging.getLogger(__name__)

# ============================================================
# LangSmith 客户端（单例）
# ============================================================
_ls_client: Client | None = None


def _get_ls_client() -> Client:
    """懒加载 LangSmith 客户端。"""
    global _ls_client
    if _ls_client is None:
        _ls_client = Client(
            api_url=settings.langsmith_endpoint,
            api_key=settings.langsmith_api_key,
        )
    assert _ls_client is not None
    return _ls_client


# ============================================================
# 反馈类型常量
# ============================================================
FEEDBACK_KEY_USER = "user_satisfaction"  # 用户满意度反馈
FEEDBACK_KEY_FAITHFULNESS = "faithfulness"  # 忠实度
FEEDBACK_KEY_RELEVANCE = "answer_relevance"  # 相关性
FEEDBACK_KEY_SUFFICIENCY = "context_sufficiency"  # 检索充分性


# ============================================================
# 用户反馈写入
# ============================================================
def submit_user_feedback(
    run_id: str,
    score: int,
    comment: str = "",
    tags: list[str] | None = None,
) -> dict:
    """
    提交用户反馈到 LangSmith。

    参数:
        run_id:  LangSmith trace 的 run_id（从 /chat 接口返回给前端）
        score:   1=点赞, -1=点踩, 0=中性
        comment: 用户评论（可选）
        tags:    标签列表，用于后续分析（如 ["slow_response", "unhelpful"]）

    返回:
        {"status": "ok"} 或 {"status": "error", "message": "..."}
    """
    if score not in (-1, 0, 1):
        return {"status": "error", "message": "score 必须是 -1, 0, 1 之一"}

    try:
        client = _get_ls_client()
        # create_feedback 是非阻塞的，SDK 内部会批量提交
        client.create_feedback(
            run_id=run_id,
            key=FEEDBACK_KEY_USER,
            score=score,
            comment=comment,
            # 反馈来源类型：user 表示用户反馈，model 表示 LLM 评估
            feedback_source_type="user",
        )

        # 如果用户带了标签，额外写一条 tag 类型的反馈
        if tags:
            for tag in tags:
                client.create_feedback(
                    run_id=run_id,
                    key="user_tag",
                    value=tag,
                    feedback_source_type="user",
                )

        logger.info(f"用户反馈已写入: run_id={run_id}, score={score}")
        return {"status": "ok"}

    except Exception as e:
        logger.error(f"用户反馈写入失败: {e}")
        return {"status": "error", "message": str(e)}


# ============================================================
# LLM 评估结果写入（供 auto_eval 使用）
# ============================================================
def submit_llm_feedback(
    run_id: str,
    key: str,
    score: float,
    reason: str = "",
) -> bool:
    """
    将 LLM-as-Judge 的评估结果写入 LangSmith。

    与用户反馈走同一个 create_feedback 接口，
    但 feedback_source_type 标为 "model"，
    在 LangSmith UI 中可以和用户反馈区分开。

    参数:
        run_id: trace 的 run_id
        key:    反馈维度 key（如 "faithfulness"）
        score:  0.0-1.0 的评分
        reason: 评估理由

    返回:
        True 写入成功，False 失败
    """
    try:
        client = _get_ls_client()
        assert client is not None
        client.create_feedback(
            run_id=run_id,
            key=key,
            score=score,
            comment=reason,
            feedback_source_type="model",
        )
        return True
    except Exception as e:
        logger.error(f"LLM 反馈写入失败: key={key}, error={e}")
        return False
