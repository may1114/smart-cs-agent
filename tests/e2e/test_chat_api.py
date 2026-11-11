"""
API 端到端测试。
验证 HTTP 接口层：参数校验、多轮会话隔离、中断状态响应、以及并发情况。
"""

from datetime import datetime, timedelta

import pytest
from langchain_core.messages import AIMessage

from core.structure_data import Intent


@pytest.mark.e2e
class TestChatAPI:
    def test_health_check(self, test_client):
        """基础健康检查"""
        resp = test_client.get("/health")
        assert resp.status_code == 200
        assert resp.json()["status"] == "ok"

    def test_invalid_request_422(self, test_client):
        """参数校验：空消息必须被 FastAPI 拦截返回 422"""
        resp = test_client.post("/chat", json={"message": ""})
        assert resp.status_code == 422

    def test_normal_chat_flow(self, test_client, mock_e2e_llms):
        """正常对话：返回 200，结构完整，包含 run_id 和 thread_id"""
        mock_e2e_llms["classify"].invoke.return_value = Intent(
            intent="general", urgency="low"
        )
        mock_e2e_llms["reply"].invoke.return_value = AIMessage(
            content="你好，有什么可以帮您？"
        )

        resp = test_client.post("/chat", json={"message": "你好"})

        assert resp.status_code == 200
        data = resp.json()
        assert data["answer"] == "你好，有什么可以帮您？"
        assert "thread_id" in data
        assert "run_id" in data
        assert data["interrupted"] is False

    def test_thread_isolation(self, test_client, mock_e2e_llms):
        """多轮隔离：不同的 thread_id 状态不能串台"""
        mock_e2e_llms["classify"].invoke.return_value = Intent(
            intent="general", urgency="low"
        )
        mock_e2e_llms["reply"].invoke.return_value = AIMessage(content="测试回复")

        resp1 = test_client.post(
            "/chat", json={"message": "问题1", "thread_id": "user_001"}
        )
        resp2 = test_client.post(
            "/chat", json={"message": "问题2", "thread_id": "user_002"}
        )

        assert resp1.status_code == 200
        assert resp2.status_code == 200
        assert resp1.json()["thread_id"] == "user_001"
        assert resp2.json()["thread_id"] == "user_002"

    def test_inquiry_order(self, test_client, mock_e2e_llms):
        """
        核心场景：用户问订单为何没有发货，问的时候给出订单号
        """
        # 模拟后续工具调用的返回
        thread_id = "e2e_interrupt_thread"
        mock_e2e_llms["classify"].invoke.return_value = Intent(
            intent="order_inquiry", urgency="high"
        )
        # mock_e2e_llms["extract"].invoke.return_value = ExtractEntity(id=None)

        resp = test_client.post(
            "/chat",
            json={"message": "我的订单DD0001怎么还没发货", "thread_id": thread_id},
        )
        pay_time = (datetime.now() - timedelta(hours=24)).isoformat()
        mock_e2e_llms["order"].invoke.return_value = {
            "status": "paid",
            "order_id": "DD001",
            "paid_at": pay_time,
        }
        mock_e2e_llms["logi"].invoke.return_value = {"status": "packing"}
        mock_e2e_llms["reply"].invoke.return_value = AIMessage(
            content="您的订单正在处理中。"
        )
        assert resp.status_code == 200
        data2 = resp.json()
        print(data2)
        assert data2["interrupted"] is False
        assert "您的订单正在处理中" in data2["answer"]

    def test_interrupt_and_resume_via_http(self, test_client, mock_e2e_llms):
        """
        核心场景：通过 HTTP 请求触发中断，再通过 HTTP 恢复。
        """
        thread_id = "e2e_interrupt_thread"

        # 1. 第一次请求：缺订单号，拦截
        mock_e2e_llms["classify"].invoke.return_value = Intent(
            intent="order_inquiry", urgency="high"
        )
        # mock_e2e_llms["extract"].invoke.return_value = ExtractEntity(id=None)

        resp1 = test_client.post(
            "/chat", json={"message": "我的订单怎么还没发货", "thread_id": thread_id}
        )

        assert resp1.status_code == 200
        data1 = resp1.json()
        assert data1["interrupted"] is True
        assert "请提供您的订单号" in data1["answer"]

        # 2. 第二次请求：补充订单号，恢复图

        # 注意：测试中我们 Mock 了 LLM 提取单号的返回（假设你在 ask_for_order 里用 LLM 提取）
        # 如果使用 `mock_e2e_llms["extract"]` 这个 mock 在里面，那就复用：
        # mock_e2e_llms["extract"].invoke.return_value = ExtractEntity(id="DD001")
        pay_time = (datetime.now() - timedelta(hours=24)).isoformat()
        # 模拟后续工具调用的返回
        mock_e2e_llms["order"].invoke.return_value = {
            "status": "paid",
            "order_id": "DD001",
            "paid_at": pay_time,
        }
        mock_e2e_llms["logi"].invoke.return_value = {"status": "packing"}
        mock_e2e_llms["reply"].invoke.return_value = AIMessage(
            content="您的订单正在处理中。"
        )

        resp2 = test_client.post(
            "/chat", json={"message": "订单号是 DD001", "thread_id": thread_id}
        )
        print("\n=== 500 报错详情 ===", resp2.json())
        assert resp2.status_code == 200
        data2 = resp2.json()
        assert data2["interrupted"] is False
        assert "您的订单正在处理中" in data2["answer"]

        # 3. 验证：工具确实被调用了
        mock_e2e_llms["order"].invoke.assert_called()
