import pytest

from core.routers import needs_human_handoff, should_call_tools
from core.structure_data import IntentType


class TestRouterAfterExtract:
    @pytest.mark.unit
    @pytest.mark.parametrize(
        "intent,order_id,expected",
        [
            (IntentType.order_inquiry, "DD001", "call_tools"),
            (IntentType.order_inquiry, None, "retrieve_knowledge"),
            (IntentType.logistics, None, "retrieve_knowledge"),
            (IntentType.logistics, "DD001", "call_tools"),
            (IntentType.refund, "DD001", "call_tools"),
            (IntentType.refund, None, "retrieve_knowledge"),
            (IntentType.product, None, "retrieve_knowledge"),
            (IntentType.general, None, "retrieve_knowledge"),
        ],
    )
    def test_router(self, intent: str, order_id: str, expected: str):
        state = {"intent": intent, "order_id": order_id}
        result = should_call_tools(state)
        assert result == expected


class TestRouteAfterDecision:
    """决策后的路由测试"""

    @pytest.mark.unit
    @pytest.mark.parametrize(
        "need_human, expected", [(True, "escalate"), (False, "generate_reply")]
    )
    def test_router(self, need_human: bool, expected: str):
        state = {"needs_human": need_human}
        result = needs_human_handoff(state)
        assert result == expected
