from datetime import datetime, timedelta

import pytest

from business.compensation import CompensationEngine


class TestCompensationEngine:
    """
    测试补偿规则
    """

    def _get_order_info(self, del_hours: int) -> dict:
        pay_time = (datetime.now() - timedelta(hours=del_hours)).isoformat()
        return {"status": "paid", "paid_at": pay_time}

    @pytest.mark.unit
    def test_noshipping_over_50hours_paid(self):
        """付款超过48小时后未发货，应返回10元券补偿，自动审批"""
        order_info = self._get_order_info(50)
        logistics_info = {}
        result = CompensationEngine().evaluate(order_info, logistics_info)

        assert result is not None
        assert result["trigger"] == "付款后超时未发货"
        assert result["plan"]["value"] == 10
        assert result["auto_approve"] is True

    @pytest.mark.unit
    def test_noshipping_over_24hours_paid(self):
        """付款超过24小时未发货，无补偿"""
        order_info = self._get_order_info(24)
        logistics_info = {}
        result = CompensationEngine().evaluate(order_info, logistics_info)
        assert result is None

    @pytest.mark.unit
    def test_logistics_stop_over_80hours(self):
        """物流80小时后，未更新，补偿20元券"""
        order_info = self._get_order_info(80)
        logistics_info = {
            "status": "shipping",
            "last_update_time": order_info["paid_at"],
        }
        order_info = {"status": "shipping"}
        result = CompensationEngine().evaluate(order_info, logistics_info)
        assert result is not None
        assert result["trigger"] == "物流更新超时"
        assert result["plan"]["value"] == 20
        assert result["auto_approve"] is False

    @pytest.mark.unit
    @pytest.mark.parametrize(
        "del_hours,should_compensation",
        [(47, False), (48, False), (49, True), (100, True)],
    )
    def test_noshipping_edge(self, del_hours: int, should_compensation: bool):
        """参数化测试：验证 48 小时边界的精确性"""
        order_info = self._get_order_info(del_hours)
        result = CompensationEngine().evaluate(order_info, {})
        print(f"result = {result}")
        assert (result is not None) == should_compensation

    @pytest.mark.unit
    def test_order_query_error(self):
        """订单系统返回错误时，不应触发补偿"""
        order_info = {"error": "未查到订单"}
        result = CompensationEngine().evaluate(order_info, {})
        assert result is None
