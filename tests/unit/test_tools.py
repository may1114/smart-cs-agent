from datetime import datetime, timedelta
from unittest.mock import MagicMock, patch

import httpx
import pytest

from tools.compensation_tools import compensation_query
from tools.order_tools import order_query


class TestOrderQuery:
    @pytest.mark.unit
    def test_success(self):
        mock_data = {"order_id": "DD001", "status": "paid", "user_id": "user_001"}
        with patch("tools.order_tools.httpx.get") as mock_get:
            mock_get.return_value = MagicMock(
                status_code=200,
                json=MagicMock(return_value=mock_data),
            )
            result = order_query.invoke({"order_id": "DD001"})
            assert result.get("order_id") == "DD001"
            assert result.get("status") == "paid"

    @pytest.mark.unit
    def test_fail(self):
        with patch("tools.order_tools.httpx.get") as mock_get:
            mock_get.return_value = MagicMock(status_code=404)
            result = order_query.invoke({"order_id": "aaaa"})
            assert "error" in result

    @pytest.mark.unit
    def test_timeout(self):
        with patch("tools.order_tools.httpx.get") as mock_get:
            mock_get.side_effect = httpx.TimeoutException("Connection timeout")
            result = order_query.invoke({"order_id": "DD001"})
            assert "error" in result
            assert "超时" in result["error"]


class TestCompensation:
    def _get_order_info(self, del_hours: int) -> dict:
        pay_time = (datetime.now() - timedelta(hours=del_hours)).isoformat()
        return {"status": "paid", "paid_at": pay_time}

    @pytest.mark.unit
    @pytest.mark.parametrize(
        "del_hours,should_compensation",
        [(24, False), (48, False), (49, True), (100, True)],
    )
    def test_paid_no_shipping(self, del_hours: int, should_compensation: bool):
        order_info = self._get_order_info(del_hours)
        compensation = compensation_query.invoke(
            {"order_info": order_info, "logistics_info": {}}
        )
        assert (compensation is not None) == should_compensation
