"""
反馈与评估层。

对外暴露：
- 评估器：judge_faithfulness, judge_answer_relevance, judge_context_sufficiency
- 自动评估：trigger_evaluation
- 用户反馈：submit_user_feedback
- 黄金数据集：build_golden_dataset, add_user_liked_examples
"""

from feedback.auto_eval import (
    build_eval_context,
    trigger_evaluation,
)
from feedback.collector import (
    FEEDBACK_KEY_FAITHFULNESS,
    FEEDBACK_KEY_RELEVANCE,
    FEEDBACK_KEY_SUFFICIENCY,
    FEEDBACK_KEY_USER,
    submit_llm_feedback,
    submit_user_feedback,
)
from feedback.evaluators import (
    judge_answer_relevance,
    judge_context_sufficiency,
    judge_faithfulness,
    run_all_evaluators,
)
from feedback.golden_dataset import (
    add_user_liked_examples,
    build_golden_dataset,
)

__all__ = [
    "FEEDBACK_KEY_FAITHFULNESS",
    "FEEDBACK_KEY_RELEVANCE",
    "FEEDBACK_KEY_SUFFICIENCY",
    "FEEDBACK_KEY_USER",
    "add_user_liked_examples",
    "build_eval_context",
    "build_golden_dataset",
    "judge_answer_relevance",
    "judge_context_sufficiency",
    "judge_faithfulness",
    "run_all_evaluators",
    "submit_llm_feedback",
    "submit_user_feedback",
    "trigger_evaluation",
]
