"""
全局fixtures, mock
"""
import pytest


@pytest.fixture(scope="session", autouse=True)
def verify_settings():
  from config.settings import settings
  assert settings.langsmith_project, "LANGSMITH_PROJECT 未配置"
  assert settings.llm_model, "LLM_MODEL 未配置"
  print(f"\n[Config] LangSmith 项目 {settings.langsmith_project}")
  print(f"\n[Config] LLM 模型 {settings.llm_model}")

  