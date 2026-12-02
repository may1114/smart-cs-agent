import re


class Cleaner:
    @staticmethod
    def basic_clean(text: str) -> str:
        """轻量清洗：去空白、不可见字符，保留原始结构"""
        text = text.replace("\u3000", " ").replace("\xa0", " ")
        text = re.sub(r"[\u200b-\u200f\u2028\u2029\ufeff]", "", text)
        return text.strip()

    @staticmethod
    def deep_clean(text: str) -> str:
        """重度清洗：修复硬断行等"""
        # 修复中文硬断行
        text = re.sub(r"([\u4e00-\u9fa5])\n([\u4e00-\u9fa5])", r"\1\2", text)
        return text
