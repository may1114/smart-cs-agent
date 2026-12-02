import base64
import io
import os
import re

import numpy as np
from dotenv import load_dotenv
from openai import OpenAI
from PIL import Image

load_dotenv()


class VLMParser:
    """
    Qwen-VL 文档局部解析器
    能力：复杂表格转Markdown、图片语义描述生成、文档结构重建
    对接：直接嵌入的 L3 解析层，只处理局部不合格内容
    """

    def __init__(
        self, api_key: str = None, model: str = "qwen-vl-max", base_url: str = None
    ):
        """
        初始化VLM解析器
        :param api_key:  DashScope API Key，不传则从环境变量 DASHSCOPE_API_KEY 读取
        :param model:    模型名称，可选 qwen-vl-max / qwen-vl-plus / qwen-vl-max-latest
        :param base_url: 模型地址，默认从环境变量 DASHSCOPE_BASE_URL 读取
        """
        self.api_key = api_key or os.getenv("OPEN_API_KEY")
        self.base_url = base_url or os.getenv("OPEN_API_BASE_URL")
        self.model = model
        self.client = OpenAI(
            api_key=self.api_key,
            base_url=self.base_url,
        )
        # ========== 预设提示词（针对宠物医疗文档场景优化） ==========
        # 1. 表格解析提示词：严格还原，禁止编造
        self.TABLE_PROMPT = """
        你是专业的医疗文档解析助手。请严格识别图片中的表格内容，输出标准Markdown格式表格。
        要求：
        1. 必须100%还原图片中的文字、数字、单位，不得添加、修改、脑补任何内容；
        2. 准确还原行列结构、合并单元格关系；
        3. 只输出Markdown表格本身，不要任何解释、说明、开场白；
        4. 如果图片不是表格，直接返回空字符串。
        """

        # 2. 图片语义描述提示词：针对宠物医疗操作/病理图
        self.IMAGE_CAPTION_PROMPT = """
        请用一句话精准描述这张宠物医疗相关的图片内容。
        要求：
        1. 准确说明图中的操作部位、使用工具、病理特征或知识点；
        2. 语言正式，符合兽医文档风格；
        3. 控制在50字以内，不要多余描述。
        """

        # 3. 文档结构重建提示词：给无格式文本补标题层级
        self.STRUCTURE_PROMPT = """
        请给下面的宠物医疗文本重建标题层级，输出标准Markdown格式。
        要求：
        1. 根据语义划分一级标题（#）、二级标题（##）、三级标题（###）；
        2. 保留原文所有内容，不得修改、删减文字；
        3. 只输出带标题的Markdown文本，不要其他解释。
        原文内容：
        {text}
        """

    @staticmethod
    def _image_to_base64(image_input) -> str:
        """
        统一图片输入格式，转成base64编码的data URI，供API调用
        支持三种输入：
        1. numpy数组（来自PyMuPDF渲染的页面截图，即PageUnit.page_image）
        2. 本地图片路径字符串
        3. PIL.Image对象
        """
        if isinstance(image_input, np.ndarray):
            # numpy数组 → PIL对象 → base64
            img = Image.fromarray(image_input)
        elif isinstance(image_input, str):
            # 本地文件路径
            img = Image.open(image_input)
        elif isinstance(image_input, Image.Image):
            img = image_input
        else:
            raise TypeError("不支持的图片格式，仅支持numpy数组、文件路径、PIL.Image")

        # 转成JPEG格式的base64，压缩体积，加快传输
        buffer = io.BytesIO()
        img.convert("RGB").save(buffer, format="JPEG", quality=85)
        img_bytes = buffer.getvalue()
        base64_str = base64.b64encode(img_bytes).decode("utf-8")
        return f"data:image/jpeg;base64,{base64_str}"

    # ===================== 核心能力1：复杂表格解析 =====================
    def parse_table(self, table_image) -> str:
        """
        解析表格图片，返回标准Markdown表格字符串
        :param table_image: 表格区域图片（numpy数组/路径/PIL对象）
        :return: Markdown格式表格
        """
        image_base64 = self._image_to_base64(table_image)

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": self.TABLE_PROMPT},
                            {"type": "image_url", "image_url": {"url": image_base64}},
                        ],
                    }
                ],
                temperature=0.1,  # 低温，减少幻觉，保证还原准确
                max_tokens=2000,
            )
            if response.choices[0].message.content:
                result = response.choices[0].message.content.strip()
                # 简单清洗：去掉可能的markdown代码块标记
                result = re.sub(r"^```markdown\s*", "", result)
                result = re.sub(r"\s*```$", "", result)
                return result
            else:
                return ""

        except Exception as e:
            print(f"[VLM表格解析失败] {e!s}")
            return ""

    # ===================== 核心能力2：图片语义描述生成 =====================
    def generate_image_caption(self, image_input) -> str:
        """
        给文档内嵌图片生成语义描述，拼接到文本中增强检索效果
        :param image_input: 图片
        :return: 一句话描述文本
        """
        image_base64 = self._image_to_base64(image_input)

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": self.IMAGE_CAPTION_PROMPT},
                            {"type": "image_url", "image_url": {"url": image_base64}},
                        ],
                    }
                ],
                temperature=0.3,
                max_tokens=100,
            )
            if response.choices[0].message.content:
                return response.choices[0].message.content.strip()
            else:
                return ""

        except Exception as e:
            print(f"[VLM图片描述生成失败] {e!s}")
            return ""

    # ===================== 核心能力3：无格式文档结构重建 =====================
    def rebuild_structure(self, raw_text: str) -> str:
        """
        给没有标题层级的纯文本重建Markdown标题结构
        用于：老文档、无格式Word、纯文本扫描件
        :param raw_text: 原始纯文本
        :return: 带标题层级的Markdown文本
        """
        prompt = self.STRUCTURE_PROMPT.format(text=raw_text)

        try:
            response = self.client.chat.completions.create(
                model="qwen-turbo",  # 纯文本任务用便宜的模型即可，不用VL
                messages=[{"role": "user", "content": prompt}],
                temperature=0.2,
                max_tokens=3000,
            )
            if response.choices[0].message.content:
                return response.choices[0].message.content.strip()
            else:
                return raw_text

        except Exception as e:
            print(f"[文档结构重建失败] {e!s}")
            return raw_text

    # ===================== 质量校验：防幻觉（医疗场景必备） =====================
    @staticmethod
    def hallucination_check(
        vlm_text: str, ocr_text: str, threshold: float = 0.7
    ) -> bool:
        """
        简单幻觉校验：对比VLM输出和OCR文本的字符重合率
        核心逻辑：VLM输出的核心信息，必须在OCR原文中出现过
        :param vlm_text:   VLM输出的文本
        :param ocr_text:   L2层OCR识别的原始文本
        :param threshold:  重合率阈值，低于则判定为幻觉
        :return: True=正常，False=疑似幻觉
        """

        # 提取所有中文、数字、英文，去掉标点空格
        def get_chars(text):
            return set(re.findall(r"[\u4e00-\u9fa5a-zA-Z0-9]", text))

        vlm_chars = get_chars(vlm_text)
        ocr_chars = get_chars(ocr_text)

        if not vlm_chars:
            return False

        # 计算VLM字符在OCR中的覆盖率
        overlap = vlm_chars & ocr_chars
        ratio = len(overlap) / len(vlm_chars)
        return ratio >= threshold


# ===================== 使用示例 =====================
if __name__ == "__main__":
    # 初始化解析器
    vlm_parser = VLMParser()

    # 示例1：解析表格图片（传入本地图片路径）
    # table_md = vlm_parser.parse_table("药品价目表截图.png")
    # print("解析出的表格：")
    # print(table_md)

    # 示例2：生成图片描述
    # caption = vlm_parser.generate_image_caption("拔耳毛操作图.jpg")
    # print("图片描述：", caption)

    # 示例3：重建文档结构
    # raw_text = "抗体类：国产高免血清20元/支。疫苗类：法国六联40元/支。"
    # structured = vlm_parser.rebuild_structure(raw_text)
    # print(structured)

    # 示例4：幻觉校验
    # is_safe = vlm_parser.hallucination_check("国产高免血清20元/支", "【国产高免血清】20元/支")
    # print("是否通过幻觉校验：", is_safe)
