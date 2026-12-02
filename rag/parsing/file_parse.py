from abc import ABC, abstractmethod

from .vlm_parser import VLMParser


class BaseFileParse(ABC):
    def __init__(self, file_path, vlm_parser: VLMParser):
        self.file_path = file_path
        self.vlm_parser = vlm_parser

    def _guess_hint_type(self, file_path: str) -> str:
        if (
            "sop" in file_path.lower()
            or "手册" in file_path.lower()
            or "规程" in file_path.lower()
            or "制度" in file_path.lower()
        ):
            return "sop"
        if "药品" in file_path.lower() or "粮" in file_path.lower():
            return "product"
        if "小说" in file_path.lower() or "故事" in file_path.lower():
            return "novel"
        return "unknown"

    @abstractmethod
    def parse(self):
        """原生解析"""
