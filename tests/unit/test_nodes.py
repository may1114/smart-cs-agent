from unittest.mock import MagicMock, patch

import pytest
from langchain.messages import AIMessage

from core.nodes.classify_intent import classify_intent


class TestClassifyIntent:
    @pytest.mark.unit
    @pytest.mark.parametrize(
        "llm_json,expected",
        [
            ("{'intent':'order_inquiry', 'urgency':'high'}", "order_inquiry"),
            ('{"intent":"logistics","urgency":"medium"}', "logistics"),
            ('{"intent":"refund","urgency":"high"}', "refund"),
            ('{"intent":"general","urgency":"low"}', "general"),
        ],
    )
    def test_intent(self, llm_json: str, expected: str):
        """参数化测试：验证不同 LLM 返回被正确解析"""
        with patch("core.graph.ChatOpenAI") as mock_cls:
            mock_llm = MagicMock()
            mock_llm.invoke.return_value = AIMessage(content=llm_json)
            mock_cls.return_value = mock_llm
            result = classify_intent(
                {
                    "message": [],
                    "user_query": "test",
                }
            )
            assert result["intent"] == expected

    @pytest.mark.unit
    def test_no_json(self):
        """LLM 返回非 JSON 时，应该降级为 general，不崩溃"""
        with patch("core.nodes.classify_intent.ChatOpenAI") as mock_cls:
            mock_llm = MagicMock()
            mock_llm.invoke.return_value = AIMessage(content="这不是JSON")
            mock_cls.return_value = mock_llm

            result = classify_intent({"user_query": "test", "message": []})

            assert result["intent"] == "general"
            assert result["urgency"] == "medium"
