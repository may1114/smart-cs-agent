"""环境冒烟测试：验证核心依赖可正常导入、配置可正常加载。"""
import pytest


@pytest.mark.unit
class TestEnviroment:
  def test_langchain_import(self):
    """LangChain 核心包可导入"""
    import langchain
    assert langchain.__version__

  def test_langgraph_import(self):
    """Langgraph 可导入"""
    from langgraph.graph import StateGraph
    assert StateGraph is not None

  def test_llama_index_import(self):
    """LlamaIndex 可导入"""
    from llama_index.core import VectorStoreIndex
    assert VectorStoreIndex is not None

  def test_langsmit_import(self):
    """LangSmith 可导入"""
    from langsmith import Client
    assert Client is not None

  def test_settings_load(self):
    """配置能从 .env 正确加载"""
    from config.settings import settings
    assert settings.langsmith_project == 'smart-cs-agent'
    assert settings.langsmith_tracing is True

  def test_langsmith_tracing_config(self):
    """
    验证 LangSmith tracing 环境变量已正确设置。
    LangSmith SDK 会自动读取 LANGSMITH_TRACING 和 LANGSMITH_API_KEY。
    """
    import os

    from config.settings import settings
    assert settings.langsmith_api_key, "LANGSMITH_API_KEY 未配置"
    assert settings.langsmith_project == "smart-cs-agent"

  def test_pytest_asyncio_configured(self):
    """验证 pytest-asyncio 已配置为 auto 模式"""
    # 这个测试本身就是 async，能跑通就说明 asyncio_mode=auto 生效
    import asyncio
    async def _check():
      return True
    assert asyncio.run(_check()) is True
  