from datetime import datetime, timezone


class CompensationEngine:
    """
    补偿决策规则引擎。
    基于订单和物流信息，按照预设规则判断是否应该补偿以及补偿方案。
    所有规则必须由业务方确认，LLM 只负责触发查询，规则引擎负责决策。
    """

    # 可配置的补偿规则参数
    RULE = {
        "logistics_stale_hours": 72,  # 物流超过72小时没有更新，则需要补偿
        "delivery_delay_days": 3,  # 超过预计到货时间3天，则需要补偿
        "no_shipping_hours": 48,  # 付款后，超过48小时没有发货，则需要补偿
        "compensation_types": {
            "coupon_10": {"type": "coupon", "value": 10, "desc": "10元无门槛优惠券"},
            "coupon_20": {"type": "coupon", "value": 20, "desc": "20元无门槛优惠券"},
            "free_shipping": {"type": "free_shipping", "desc": "免运费券"},
        },
    }

    def make_aware(self, dt_str: str) -> datetime:
        """将时间字符串解析为带时区的 datetime 对象"""
        if not dt_str:
            return None
        dt = datetime.fromisoformat(dt_str)
        if dt.tzinfo is None:
            # 如果没有时区，默认按 UTC 处理（或者 Asia/Shanghai）
            dt = dt.replace(tzinfo=timezone.utc)
        return dt

    def evaluate(self, order_info: dict, logistics_info: dict) -> dict | None:
        """
        根据订单和物流信息，判断是否应该补偿以及补偿方案。
        返回 None 表示不需要补偿，否则返回补偿方案。
        """
        now = datetime.now(timezone.utc)
        if order_info and order_info.get("status") and order_info["status"] == "paid":
            paid_time = self.make_aware(order_info.get("paid_at", ""))
            diff_sec = int((now - paid_time).total_seconds())
            if diff_sec > self.RULE["no_shipping_hours"] * 3600:
                return {
                    "trigger": "付款后超时未发货",
                    "detail": f"付款后超过{self.RULE['no_shipping_hours']}小时未发货，需要补偿",
                    "plan": self.RULE["compensation_types"]["coupon_10"],
                    "auto_approve": True,
                }
        # 判断是否需要补偿
        if logistics_info:
            if logistics_info["status"] == "shipping":  # 运输中
                last_update = datetime.fromisoformat(logistics_info["last_update_time"])
                diff_sec = int((now - last_update).total_seconds())
                if diff_sec > self.RULE["logistics_stale_hours"] * 3600:
                    return {
                        "trigger": "物流更新超时",
                        "detail": f"物流更新超过{self.RULE['logistics_stale_hours']}小时未更新，需要补偿",
                        "plan": self.RULE["compensation_types"]["coupon_20"],
                        "auto_approve": False,
                    }
            if logistics_info["status"] == "delivered":  # 已签收
                promised = datetime.fromisoformat(order_info["promised_delivery_time"])
                delivery_time = datetime.fromisoformat(logistics_info["delivery_time"])
                if (
                    promised
                    and delivery_time
                    and (delivery_time - promised).days
                    > self.RULE["delivery_delay_days"]
                ):
                    return {
                        "trigger": "物流延迟",
                        "detail": f"物流延迟超过{self.RULE['delivery_delay_days']}天，需要补偿",
                        "plan": self.RULE["compensation_types"]["coupon_20"],
                        "auto_approve": False,
                    }
        return None
