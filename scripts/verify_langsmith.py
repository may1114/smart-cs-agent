"""
验证 LangSmith tracing 是否生效。
运行后会向 LangSmith 发送一个 trace，去 UI 里能看到。
"""

import os

from config.settings import settings

os.environ.setdefault("LANGSMITH_API_KEY", settings.langsmith_api_key)
os.environ.setdefault("LANGSMITH_TRACING", str(settings.langsmith_tracing).lower())
os.environ.setdefault("LANGSMITH_PROJECT", settings.langsmith_project)
os.environ.setdefault("LANGSMITH_ENDPOINT", settings.langsmith_endpoint)
os.environ.setdefault("OPENAI_API_KEY", settings.openai_api_key.get_secret_value())

from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI

print(
    f"model: {settings.llm_model}\napi-key:{settings.openai_api_key}\nbase_url:{settings.llm_base_url}"
)
llm = ChatOpenAI(
    model=settings.llm_model,
    api_key=settings.openai_api_key,
    base_url=settings.llm_base_url,
    temperature=0,
)
response = llm.invoke([HumanMessage(content="用一名介绍自己，不超过20个字")])

print("LLM 回复：", response.content)
print(f"\n请打开 https://smith.langchain.com 查看项目 {settings.langsmith_project}")
