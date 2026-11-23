from abc import ABC, abstractmethod

from openai import OpenAI


class BaseFileParse(ABC):
    def __init__(self, file_path, model_name, model_key, model_url):
        self.file_path = file_path
        self.model_name = model_name
        self.model_key = model_key
        self.model_url = model_url
        self.model = OpenAI(
            api_key=self.model_key,
            base_url=self.model_url,
        )

    @abstractmethod
    def parse(self):
        """原生解析"""

    @abstractmethod
    def parse_with_llm(self):
        """使用LLM解析"""
