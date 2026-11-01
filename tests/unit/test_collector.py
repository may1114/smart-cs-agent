# tests/unit/test_collector.py
"""用户反馈收集测试。Mock LangSmith Client。"""

from unittest.mock import MagicMock, patch

import pytest


class TestSubmitUserFeedback:
    @pytest.mark.unit
    def test_submit_success(self):
        with patch("feedback.collector._get_ls_client") as mock_client:
            mock_client.return_value.create_feedback = MagicMock()

            from feedback.collector import submit_user_feedback

            result = submit_user_feedback(
                run_id="test_run_123",
                score=1,
                comment="很有帮助",
            )

            assert result["status"] == "ok"
            mock_client.return_value.create_feedback.assert_called_once()

    @pytest.mark.unit
    def test_error(self):
        from feedback.collector import submit_user_feedback

        result = submit_user_feedback("test_run", score=5)
        assert result["status"] == "error"
