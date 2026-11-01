# config/settings.py
"""
全局配置管理。
所有配置项通过环境变量或 .env 文件注入，代码中统一通过 settings 对象访问。
"""

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """应用配置，字段名自动映射到环境变量（大小写不敏感）。"""

    # ---- LLM ----
    openai_api_key: SecretStr = SecretStr("")
    llm_model: str = "gpt-4o-mini"
    llm_base_url: str = ""

    judge_model: str = "gpt-4o"
    judge_api_key: SecretStr = SecretStr("")
    judge_base_url: str = ""

    # ---- LangSmith ----
    langsmith_tracing: bool = True
    langsmith_api_key: str = ""
    langsmith_project: str = "smart-cs-agent"
    langsmith_endpoint: str = "https://api.smith.langchain.com"

    # ---- 企业电商系统 ----
    ecommerce_api_base: str = "https://your-system.com/api/v1"
    ecommerce_api_token: str = ""

    # ---- 基础设施 ----
    redis_url: str = "redis://localhost:6379"
    qdrant_url: str = "http://localhost:6333"

    # ---- 业务参数 ----
    auto_approve_threshold: int = 10
    compensation_stale_hours: int = 72
    approval_timeout_hours: int = 24

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,  # OPENAI_API_KEY 和 openai_api_key 都能匹配
        extra="ignore",  # .env 里多出来的变量不报错
    )


# 全局单例，其他地方 from config.settings import settings 直接用
settings = Settings()
