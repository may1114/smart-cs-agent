"""
全局fixtures, mock
"""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient
from langgraph.checkpoint.memory import MemorySaver


@pytest.fixture(scope="session", autouse=True)
def verify_settings():
    from config.settings import settings

    assert settings.langsmith_project, "LANGSMITH_PROJECT 未配置"
    assert settings.llm_model, "LLM_MODEL 未配置"
    print(f"\n[Config] LangSmith 项目 {settings.langsmith_project}")
    print(f"\n[Config] LLM 模型 {settings.llm_model}")


@pytest.fixture
def mock_llm():
    with patch("core.graph.ChatOpenAI") as mock_cls:
        llm_instance = MagicMock()
        llm_instance.invoke = MagicMock()
        llm_instance.ainvoke = AsyncMock()
        mock_cls.return_value = llm_instance
        yield llm_instance


@pytest.fixture
def test_client():
    """
    创建 FastAPI 测试客户端。
    使用 with 语句可以触发 lifespan 事件，同时要把 Checkpointer 替换为内存版，
    防止真实去连 Redis。
    """
    from api.main import app

    # 强制替换图构建时的 checkpointer 为内存版
    with (
        patch("api.main.get_redis_client") as mock_get_redis,
        patch("api.main.get_checkpointer") as mock_get_checkpointer,
        patch(
            "api.chat.register_active_thread"
        ) as mock_register,  # 也可以顺手把它 Mock 掉)
        patch("api.chat._get_graph") as mock_get_graph,
        patch("api.admin._get_graph") as mock_admin_graph,
        # patch("api.main.get_redis_client") as mock_chat_get_redis,
        patch("api.admin.delete_pending_approval") as mock_delete_approval,
        patch("api.admin.list_pending_approvals") as mock_list_pending_approval,
        patch("api.admin.unregister_active_thread") as mock_unregister_active_thread,
        patch("core.nodes.retrieve_knowledge.retrieve_texts") as mock_retrieve,
    ):
        # 给 Redis Mock 一个通用的返回值
        # mock_redis = AsyncMock()
        # mock_redis.ping.return_value = True
        mock_get_redis.return_value = AsyncMock()
        mock_get_redis.return_value.ping.return_value = True
        mock_get_checkpointer.return_value = AsyncMock()
        mock_get_checkpointer.return_value.setup.return_value = True
        # mock_chat_get_redis.return_value = mock_redis
        mock_retrieve.return_value = ["林薇是启明星科技公司的大数据情感分析员。"]
        from core.graph import build_graph

        # 构建真实的图，但注入内存 Checkpointer
        test_graph = build_graph().compile(checkpointer=MemorySaver())
        mock_get_graph.return_value = test_graph
        mock_admin_graph.return_value = test_graph

        with TestClient(app) as client:
            yield client


@pytest.fixture
def mock_e2e_llms():
    """统一 Mock E2E 测试中所有的 LLM 和外部工具"""
    with (
        patch("core.nodes.classify_intent.classify_structure_llm") as mock_classify,
        patch("core.nodes.generate_reply.llm") as mock_reply,
        patch("core.nodes.call_tools.order_query") as mock_order,
        patch("core.nodes.call_tools.logistics_query") as mock_logi,
        # 不真实的发送 LangSmith 评估
        patch("core.nodes.generate_reply.trigger_evaluation") as mock_eval,
    ):
        yield {
            "classify": mock_classify,
            "reply": mock_reply,
            "order": mock_order,
            "logi": mock_logi,
        }
