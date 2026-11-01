"""
LangGraph 集成测试：验证图的流转、中断(interrupt)和恢复(Command)。
"""

from datetime import datetime, timedelta
from unittest.mock import patch

import pytest
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

from core.structure_data import ExtractEntity, Intent


@pytest.fixture
def compiled_graph():
    """创建一个带内存 Checkpointer 的测试图实例"""
    from core.graph import build_graph

    # 使用 MemorySaver 避免污染真实的 Redis 数据
    return build_graph().compile(checkpointer=MemorySaver())


@pytest.mark.asyncio
@pytest.mark.integration
class TestGraphFlows:
    # ============================================================
    # 场景 1：正常流转（不需要查订单，纯知识库问答）
    # ============================================================
    async def test_normal_flow_no_order(self, compiled_graph):
        thread_id = "test_normal"
        config = {"configurable": {"thread_id": thread_id}}

        with (
            patch("core.nodes.classify_intent.classify_structure_llm") as mock_llm_cls,
            patch("core.nodes.extract_entities.extract_structure_llm") as mock_ext_cls,
            patch("core.nodes.generate_reply.llm") as mock_reply_cls,
            # 2. 👇 关键：把知识库检索也 Mock 掉，免得它去查真实的库
            patch("core.nodes.retrieve_knowledge.retrieve_texts") as mock_retrieve,
        ):
            # Mock LLM 的返回
            mock_llm_cls.invoke.return_value = Intent(intent="general", urgency="low")
            mock_ext_cls.invoke.return_value = ExtractEntity(id="null")
            # 3. 👇 关键：让检索节点“假装”查到了这段小说原文！
            # 这段文本会被放入 state["context"]，然后传给 generate_reply
            mock_retrieve.return_value = ["林薇是启明星科技公司的大数据情感分析员。"]
            mock_reply_cls.invoke.return_value = AIMessage(
                content="林薇是启明星科技公司的大数据情感分析员"
            )

            # 执行图
            result = await compiled_graph.ainvoke(
                {"user_query": "林薇的职业是什么?", "messages": []}, config=config
            )

            # 断言
            assert "大数据情感分析员" in result.get("final_answer")

            # 验证 mock 是否被真正调用了
            mock_llm_cls.invoke.assert_called_once()
            mock_retrieve.assert_called_once()
            # 确认没有被中断
            state = await compiled_graph.aget_state(config)
            assert not state.next

    # ============================================================
    # 场景 2：缺订单号 -> 中断 -> Command 恢复
    # ============================================================
    async def test_interrupt_and_resume_ask_order(self, compiled_graph):
        thread_id = "test_ask_order"
        config = {"configurable": {"thread_id": thread_id}}

        with (
            patch("core.nodes.classify_intent.classify_structure_llm") as mock_llm_cls,
            patch("core.nodes.extract_entities.extract_structure_llm") as mock_ext_cls,
            patch("core.nodes.call_tools.order_query") as mock_order,
            patch("core.nodes.call_tools.logistics_query") as mock_logi,
            patch("core.nodes.generate_reply.llm") as mock_reply_cls,
        ):
            # 1. 首次提问：没有订单号
            mock_llm_cls.invoke.return_value = Intent(
                intent="order_inquiry", urgency="high"
            )
            mock_ext_cls.invoke.return_value = ExtractEntity(id=None)

            await compiled_graph.ainvoke(
                {"user_query": "我的订单怎么还没发货", "messages": []}, config=config
            )

            # 断言：图应该停在 ask_for_order
            state = await compiled_graph.aget_state(config)
            assert state.next == ("ask_for_order",)
            interrupt_payload = state.tasks[0].interrupts[0].value
            assert interrupt_payload["type"] == "need_order_id"

            # 2. 用户补充订单号，用 Command 恢复
            pay_time = (datetime.now() - timedelta(hours=24)).isoformat()
            mock_order.invoke.return_value = {
                "status": "paid",
                "order_id": "DD001",
                "paid_at": pay_time,
            }
            mock_logi.invoke.return_value = {"status": "packing"}
            mock_reply_cls.invoke.return_value = AIMessage(content="正在打包，请稍候。")

            result = await compiled_graph.ainvoke(
                Command(resume="订单号是 DD001"), config=config
            )

            assert "正在打包" in result["final_answer"]
            mock_order.invoke.assert_called_once()

    # ============================================================
    # 场景 3 & 4：需审批的补偿 -> 中断 -> 客服批准
    # ============================================================
    async def test_issue_compensation(self, compiled_graph):
        thread_id = "test_approval_approve"
        config = {"configurable": {"thread_id": thread_id}}

        with (
            patch("core.nodes.classify_intent.classify_structure_llm") as mock_llm,
            patch("core.nodes.extract_entities.extract_structure_llm") as mock_ext,
            patch("core.nodes.call_tools.order_query") as mock_order,
            patch("core.nodes.call_tools.logistics_query") as mock_logi,
            patch("core.nodes.issue_compensation.issue_coupon") as mock_coupon,
        ):
            # Mock 数据：付款超过48 小时的情景（触发 10 元补偿，无需审批）
            mock_llm.invoke.return_value = Intent(
                intent="order_inquiry", urgency="high"
            )
            mock_ext.invoke.return_value = ExtractEntity(id="DD001")

            old_time = (datetime.now() - timedelta(hours=50)).isoformat()
            mock_order.invoke.return_value = {
                "status": "paid",
                "user_id": "u001",
                "paid_at": old_time,
            }
            mock_logi.invoke.return_value = {
                "status": "packing",
            }
            # 2. 客服批准，用 Command 恢复
            mock_coupon.invoke.return_value = {
                "coupon_id": "C123",
                "status": "issued",
            }
            # 1. 执行图，应该中断在 request_approval
            result = await compiled_graph.ainvoke(
                {"user_query": "订单DD001怎么还没发货", "messages": []}, config=config
            )

            # 断言：发券接口被调用，生成了最终回复
            mock_coupon.invoke.assert_called_once()
            assert "我们已为您发放了" in result["final_answer"]
            assert result["compensation"]["issued"] is True

    async def test_interrupt_approval_and_approve(self, compiled_graph):
        thread_id = "test_approval_approve"
        config = {"configurable": {"thread_id": thread_id}}

        with (
            patch("core.nodes.classify_intent.classify_structure_llm") as mock_llm,
            patch("core.nodes.extract_entities.extract_structure_llm") as mock_ext,
            patch("core.nodes.call_tools.order_query") as mock_order,
            patch("core.nodes.call_tools.logistics_query") as mock_logi,
            patch("core.nodes.issue_compensation.issue_coupon") as mock_coupon,
        ):
            # Mock 数据：制造物流停滞 80 小时的情景（触发 20 元补偿，需审批）
            mock_llm.invoke.return_value = Intent(
                intent="order_inquiry", urgency="high"
            )
            mock_ext.invoke.return_value = ExtractEntity(id="DD001")

            old_time = (datetime.now() - timedelta(hours=80)).isoformat()
            mock_order.invoke.return_value = {
                "status": "shipping",
                "user_id": "u001",
            }
            mock_logi.invoke.return_value = {
                "status": "shipping",
                "last_update_time": old_time,
            }

            # 1. 执行图，应该中断在 request_approval
            await compiled_graph.ainvoke(
                {"user_query": "订单DD001怎么不动了", "messages": []}, config=config
            )

            state = await compiled_graph.aget_state(config)
            assert state.next == ("request_approval",)
            assert state.tasks[0].interrupts[0].value["type"] == "compensation_approval"

            # 2. 客服批准，用 Command 恢复
            mock_coupon.invoke.return_value = {
                "coupon_id": "C123",
                "status": "issued",
            }

            result = await compiled_graph.ainvoke(
                Command(
                    resume={"approved": True, "approver": "kf_zhang", "note": "ok"}
                ),
                config=config,
            )

            # 断言：发券接口被调用，生成了最终回复
            mock_coupon.invoke.assert_called_once()
            assert "20 元" in result["final_answer"]
            assert result["compensation"]["issued"] is True

    # ============================================================
    # 场景 5：需审批的补偿 -> 中断 -> 客服拒绝 ->reply
    # ============================================================
    async def test_interrupt_approval_and_reject(self, compiled_graph):
        thread_id = "test_approval_reject"
        config = {"configurable": {"thread_id": thread_id}}

        with (
            patch("core.nodes.classify_intent.classify_structure_llm") as mock_llm,
            patch("core.nodes.extract_entities.extract_structure_llm") as mock_ext,
            patch("core.nodes.call_tools.order_query") as mock_order,
            patch("core.nodes.call_tools.logistics_query") as mock_logi,
            patch("core.nodes.issue_compensation.issue_coupon") as mock_coupon,
            patch("core.nodes.generate_reply.llm") as mock_reply,
        ):
            # 同样的数据，制造需审批的场景
            mock_llm.invoke.return_value = Intent(
                intent="order_inquiry", urgency="high"
            )
            mock_ext.invoke.return_value = ExtractEntity(id="DD001")

            old_time = (datetime.now() - timedelta(hours=80)).isoformat()
            mock_order.invoke.return_value = {"status": "shipping"}
            mock_logi.invoke.return_value = {
                "status": "shipping",
                "last_update_time": old_time,
            }
            mock_reply.invoke.return_value = AIMessage(
                content="您的订单DD001目前处于“运输中”状态，为尽快帮您查明停滞原因，建议您直接联系人工客服进行核实"
            )
            await compiled_graph.ainvoke(
                {"user_query": "订单DD001怎么不动了", "messages": []}, config=config
            )
            state = await compiled_graph.aget_state(config)
            assert state.next == ("request_approval",)
            assert state.tasks[0].interrupts[0].value["type"] == "compensation_approval"
            result = await compiled_graph.ainvoke(
                Command(
                    resume={
                        "approved": False,
                        "approver": "kf_zhang",
                        "note": "不符合规定",
                    }
                ),
                config=config,
            )

            # 断言：发券接口【绝对不】能被调用
            mock_coupon.invoke.assert_not_called()
            assert result.get("compensation") is None
            assert "人工客服进行核实" in result["final_answer"]

    async def test_interrupt_approval_and_issue_fail(self, compiled_graph):
        thread_id = "test_approval_reject"
        config = {"configurable": {"thread_id": thread_id}}

        with (
            patch("core.nodes.classify_intent.classify_structure_llm") as mock_llm,
            patch("core.nodes.extract_entities.extract_structure_llm") as mock_ext,
            patch("core.nodes.call_tools.order_query") as mock_order,
            patch("core.nodes.call_tools.logistics_query") as mock_logi,
            patch("core.nodes.issue_compensation.issue_coupon") as mock_coupon,
            patch("core.nodes.generate_reply.llm") as mock_reply,
            patch("core.nodes.escalate_to_human.create_ticket") as mock_create_ticket,
        ):
            # 同样的数据，制造需审批的场景
            mock_llm.invoke.return_value = Intent(
                intent="order_inquiry", urgency="high"
            )
            mock_ext.invoke.return_value = ExtractEntity(id="DD001")

            old_time = (datetime.now() - timedelta(hours=80)).isoformat()
            mock_order.invoke.return_value = {"status": "shipping"}
            mock_logi.invoke.return_value = {
                "status": "shipping",
                "last_update_time": old_time,
            }
            mock_create_ticket.invoke.return_value = {
                "status": "success",
                "ticket_id": "t001",
            }
            mock_coupon.invoke.return_value = {
                "error": "发放失败",
            }
            mock_reply.invoke.return_value = AIMessage(content="已为您补偿。")
            await compiled_graph.ainvoke(
                {"user_query": "订单DD001怎么不动了", "messages": []}, config=config
            )

            result = await compiled_graph.ainvoke(
                Command(
                    resume={
                        "approved": True,
                        "approver": "kf_zhang",
                        "note": "ok",
                    }
                ),
                config=config,
            )

            # 断言：发券接口【绝对不】能被调用
            mock_coupon.invoke.assert_called_once()
            assert result.get("compensation") is not None
            assert "已为您创建工单" in result["final_answer"]
