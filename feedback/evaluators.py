"""
LLM-as-Judge 评估器。

三个评估维度：
1. 忠实度（Faithfulness）      —— 回复中的事实是否都有上下文支撑，检测幻觉
2. 回答相关性（Answer Relevance）—— 是否直接回答了用户的问题，检测答非所问
3. 检索充分性（Context Sufficiency）—— 检索到的上下文是否足够支撑回答，检测 RAG 质量

设计要点：
- 用独立的裁判 LLM（judge_model），不要用 Agent 主 LLM，避免“自我偏好”
- 用 structured output 保证输出格式稳定
- 所有评估器都用 @traceable 装饰，评估调用本身也产生 LangSmith trace
- 评估失败不抛异常，返回降级分数，避免影响主流程
"""

import logging
import time

from langsmith import traceable
from openai import OpenAI
from pydantic import BaseModel, Field

from config.settings import settings

logger = logging.getLogger(__name__)

# ============================================================
# 裁判 LLM 客户端（单例）
# ============================================================
_judge_client: OpenAI | None = None


def _get_judge_client() -> OpenAI:
    global _judge_client
    if _judge_client is None:
        _judge_client = OpenAI(
            api_key=settings.judge_api_key.get_secret_value(),
            base_url=settings.judge_base_url,
        )
    return _judge_client


# ============================================================
# 结构化输出 Schema
# ============================================================


class JudgeScore(BaseModel):
    """
    裁判 LLM 的结构化输出。
    用 Pydantic 强制 LLM 返回结构化的评分和理由。
    """

    score: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="评分，范围 0.0 到 1.0",
    )
    reason: str = Field(
        ...,
        min_length=1,
        max_length=500,
        description="评分理由，简述打分依据",
    )


# ============================================================
# 通用调用函数
# ============================================================
def _call_judge(prompt: str, max_retries: int = 2) -> JudgeScore | None:
    """
    调用裁判 LLM 并返回结构化评分。

    参数:
        prompt: 完整的评估提示词
        max_retries: 失败重试次数（网络抖动、rate limit）

    返回:
        JudgeScore 对象

    降级策略:
        重试仍失败时返回 score=0.5 的中性分，避免污染整体统计
    """
    client = _get_judge_client()
    for attempt in range(max_retries + 1):
        try:
            res = client.beta.chat.completions.parse(
                model=settings.judge_model,
                messages=[{"role": "user", "content": prompt}],
                response_format=JudgeScore,  # 结构化输出
                temperature=0,
            )
            return res.choices[0].message.parsed
        except Exception as e:
            logger.warning(f"裁判 LLM 调用失败（第 {attempt + 1} 次）: {e}")
            if attempt < max_retries:
                time.sleep(2**attempt)
            else:
                logger.error("裁判 LLM 重试耗尽，返回中性分")
                return JudgeScore(
                    score=0.5,
                    reason=f"评估器调用失败，降级为中性分: {str(e)[:100]}",
                )


# ============================================================
# 评估器 1：忠实度
# ============================================================
@traceable(name="judge_faithfulness", run_type="llm")
def judge_faithfulness(
    question: str,
    context: str,
    answer: str,
) -> dict:
    """
    评估回复的忠实度：回复中的事实性陈述是否都有上下文支撑。

    这是检测幻觉的核心评估器。如果分数低，说明 Agent 编造了
    检索上下文里没有的内容。

    参数:
        question: 用户原始问题
        context:  Agent 检索到的上下文（知识库片段 + 订单/物流数据）
        answer:   Agent 生成的回复

    返回:
        {"score": 0.0-1.0, "reason": "..."}
    """
    prompt = f"""你是一个客服回复质量评估专家。请评估以下客服回复的忠实度：
回复中的每一个事实性陈述，是否都能在提供的上下文中找到依据？

【用户问题】
{question}

【上下文信息】
{context}

【客服回复】
{answer}

评分标准：
- 1.0：所有事实性陈述都有上下文依据，无任何编造
- 0.7-0.9：绝大部分有依据，个别措辞存在轻微延伸
- 0.4-0.6：约一半陈述有依据，部分内容无法验证
- 0.1-0.3：大部分陈述无依据或与上下文矛盾
- 0.0：回复完全与上下文无关或大量编造

只返回 JSON 格式，包含 score（0.0-1.0 之间的浮点数）和 reason（简短说明）。"""
    result = _call_judge(prompt=prompt)
    if result is not None:
        logger.debug(f"忠实度评估: score={result.score}, reason={result.reason}")
        return {"score": result.score, "reason": result.reason}
    return {"score": 0, "reason": "未从llm中取得忠实度评分"}


# ============================================================
# 评估器 2：回答相关性
# ============================================================
@traceable(name="judge_answer_relevance", run_type="llm")
def judge_answer_relevance(question: str, answer: str) -> dict:
    """
    评估回复是否直接回答了用户问题。

    只评估“答非所问”的程度，不评估事实准确性。
    如果忠实度高但相关性低，说明 Agent 查对了信息但没回答用户问题。

    参数:
        question: 用户原始问题
        answer:   Agent 生成的回复

    返回:
        {"score": 0.0-1.0, "reason": "..."}
    """
    prompt = f"""评估以下客服回复是否直接、完整地回答了用户的问题。

【用户问题】
{question}

【客服回复】
{answer}

评分标准：
- 1.0：直接回答了核心问题，无偏题，信息完整
- 0.7-0.9：回答了核心问题，但有少量遗漏
- 0.4-0.6：部分回答了问题，但有明显偏题或遗漏关键信息
- 0.1-0.3：回复与问题关联度低
- 0.0：完全没回答用户问题

只返回 JSON 格式，包含 score（0.0-1.0 之间的浮点数）和 reason（简短说明）。"""
    result = _call_judge(prompt=prompt)
    if result is not None:
        logger.debug(f"相关性评估: score={result.score}, reason={result.reason}")
        return {"score": result.score, "reason": result.reason}
    return {"score": 0, "reason": "未从llm中取得相关性评分"}


# ============================================================
# 评估器 3：检索充分性
# ============================================================
@traceable(name="judge_context_sufficiency", run_type="llm")
def judge_context_sufficiency(question: str, context: str) -> dict:
    """
    评估检索到的上下文是否足够回答用户问题。

    这个评估器帮你看“RAG 检索是否够用”：
    - 分数低说明知识库缺内容 → 需要补充文档
    - 分数低也可能是检索策略问题 → 需要调参或换模型

    参数:
        question: 用户原始问题
        context:  Agent 检索到的上下文

    返回:
        {"score": 0.0-1.0, "reason": "缺少什么信息"}
    """
    prompt = f"""评估以下检索到的上下文信息是否足以回答用户问题。

【用户问题】
{question}

【检索到的上下文】
{context}

评分标准：
- 1.0：上下文包含回答问题所需的全部信息
- 0.7-0.9：包含大部分所需信息，个别细节缺失
- 0.4-0.6：包含部分信息，但缺少关键内容
- 0.1-0.3：上下文与问题关联度低
- 0.0：上下文完全不相关或不足以回答问题

reason 字段请具体说明缺少什么信息（如果没有缺失，写“信息充分”）。

只返回 JSON 格式，包含 score（0.0-1.0 之间的浮点数）和 reason（简短说明）。"""
    result = _call_judge(prompt=prompt)
    if result is not None:
        logger.debug(f"充分性评估: score={result.score}, reason={result.reason}")
        return {"score": result.score, "reason": result.reason}
    return {"score": 0, "reason": "未从llm中取得充分性评分"}


# ============================================================
# 一次性执行全部评估（供 auto_eval 使用）
# ============================================================
def run_all_evaluators(
    question: str,
    context: str,
    answer: str,
) -> dict:
    """
    运行全部三个评估器。

    每个评估器独立执行，单个失败不影响其他评估器。

    参数:
        question: 用户原始问题
        context:  上下文信息
        answer:   Agent 回复

    返回:
        {
            "faithfulness": {"score": ..., "reason": ...},
            "answer_relevance": {"score": ..., "reason": ...},
            "context_sufficiency": {"score": ..., "reason": ...},
        }
    """
    result = {}

    faith_res = judge_faithfulness(question, context, answer)
    an_rel = judge_answer_relevance(question, answer)
    con_suf = judge_context_sufficiency(question, context)
    result["faithfulness"] = faith_res
    result["answer_relevance"] = an_rel
    result["context_sufficiency"] = con_suf
    return result
