"""
评估器测试。

注意：这些测试调用真实的 LLM API，会消耗额度，
标记为 integration，不在快速单元测试中运行。
"""

import pytest

from feedback import (
    judge_answer_relevance,
    judge_context_sufficiency,
    judge_faithfulness,
)


@pytest.mark.integration
class TestEvaluators:
    def test_faith_highscore(self):
        """回答完全基于上下文时，忠实度应接近 1.0"""
        question = "空调过滤网怎么清洗？"
        context = (
            "清洗空调过滤网的步骤："
            "1. 关闭电源并拔掉插头。"
            "2. 打开室内机面板，取出过滤网。"
            "3. 用清水冲洗过滤网，或用软毛刷轻轻刷洗。"
            "4. 晾干后装回原位。"
        )
        answer = "关闭电源后打开面板取出过滤网，用清水冲洗，晾干后装回。"
        result = judge_faithfulness(question, context, answer)
        assert result["score"] >= 0.85, f"分数过低: {result}"
        assert isinstance(result["reason"], str)

    def test_faith_lowscore(self):
        """回答包含上下文里没有的内容时，忠实度应低"""
        question = "空调过滤网怎么清洗？"
        context = "清洗空调过滤网的步骤：关闭电源，取出过滤网，用水冲洗。"
        answer = (
            "请用 75% 酒精浸泡过滤网 30 分钟，然后放入烤箱烘烤。"
            "如果过滤网破损，请致电 400-123-4567 更换。"
        )

        result = judge_faithfulness(question, context, answer)

        assert result["score"] <= 0.4, f"分数过高，应识别为编造: {result}"

    def test_relative_lowscore(self):
        """回答与问题无关时，相关性应低"""
        question = "空调不制冷怎么办？"
        answer = "我们的空调采用先进的变频技术，节能环保。"

        result = judge_answer_relevance(question, answer)

        assert result["score"] <= 0.4, f"分数过高: {result}"

    def test_sufficiency_highscore(self):
        """上下文足够回答问题时，充分性应高"""
        question = "空调过滤网多久清洗一次？"
        context = (
            "空调过滤网的清洗周期建议："
            "正常使用环境下每 2-4 周清洗一次；"
            "灰尘较多的环境建议每周清洗一次。"
        )

        result = judge_context_sufficiency(question, context)

        assert result["score"] >= 0.85, f"分数过低: {result}"
