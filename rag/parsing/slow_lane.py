"""
慢车道解析器。

适用场景：
- 复杂图文混排文档
- 含表格/公式的技术文档
- 多栏排版的学术论文
- 扫描件质量差、需要版面理解

技术栈：
- 多模态大模型（Qwen2.5-VL / DeepSeek-OCR / GPT-4o）
- 将每页渲染为图像，交给 VLM 做端到端解析

输出：
- 表格 → HTML
- 公式 → LaTeX
- 保留阅读顺序和版面结构

代价：
- 每页约 1-3 秒（取决于模型和硬件）
- 需要 GPU（本地部署）或 API 费用（云端）
"""

import base64
import logging
import time
from pathlib import Path

import fitz

from rag.parsing.schema import ParsedBlock, ParseResult

logger = logging.getLogger(__name__)

# ============================================================
# VLM 配置
# ============================================================
# 模型选择：
# - 本地部署：Qwen2.5-VL-7B（需要 ~16GB 显存）
# - 云端 API：gpt-4o / qwen-vl-max
# - 专用文档模型：DeepSeek-OCR（表格和公式精度高）
VLM_MODEL = "qwen-vl-ocr-2025-08-28"  # 默认用云端 API，本地部署改成 "local"

# 提示词：告诉 VLM 如何解析文档
DOCUMENT_PARSE_PROMPT = """请将以下文档页面解析为结构化 Markdown。

要求：
1. 按人类阅读顺序输出所有内容
2. 表格转换为 HTML 格式，保留完整的行列结构
3. 数学公式转换为 LaTeX 格式，用 $$ 包裹
4. 标题用 ## 标记
5. 图片用 [图片: 描述] 标记
6. 不要添加原文没有的内容，不要遗漏任何文字

只输出 Markdown 内容，不要添加额外说明。"""


def _render_page_to_base64(page: fitz.Page, dpi: int = 200) -> str:
    """将 PDF 页面渲染为 PNG 图像的 base64 编码。"""
    pix = page.get_pixmap(dpi=dpi)
    img_bytes = pix.tobytes("png")
    return base64.b64encode(img_bytes).decode("utf-8")


def _call_vlm_api(image_b64: str, prompt: str) -> str:
    """
    调用云端 VLM API（以 OpenAI 兼容接口为例）。

    参数:
        image_b64: 页面图像的 base64 编码
        prompt: 解析提示词

    返回:
        VLM 生成的 Markdown 文本
    """
    from openai import OpenAI

    from config.settings import Settings

    client = OpenAI(
        api_key="sk-ws-H.PRHDPLI.PfQJ.MEUCIEjD6_KdUZWyccHjoufMJbNb2WKJBwnihx9fO3uvtGQgAiEA1zugtfmr0V1ZngjI-9uqs1I0dQFIbFU1bpO4jzoZ47E",
        base_url=Settings.llm_base_url,
        # 如果用 DashScope 的 Qwen-VL，base_url 设为：
        # https://dashscope.aliyuncs.com/compatible-mode/v1
    )

    response = client.chat.completions.create(
        model=VLM_MODEL,
        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/png;base64,{image_b64}",
                            "detail": "high",  # 高分辨率模式，适合文档
                        },
                    },
                    {"type": "text", "text": prompt},
                ],
            }
        ],
        max_tokens=4096,
        temperature=0,  # 文档解析用确定性输出
    )

    return response.choices[0].message.content


def _call_vlm_local(image_b64: str, prompt: str) -> str:
    """
    调用本地部署的 VLM（以 Qwen2.5-VL 为例）。

    需要本地有 GPU 和 vLLM/Transformers 环境。
    """
    # 这里给出接口骨架，实际部署时替换为 vLLM 或 Transformers 调用
    raise NotImplementedError(
        "本地 VLM 部署请参考 Qwen2.5-VL 官方文档配置 vLLM 服务，然后通过 HTTP 调用。"
    )


def parse_slow(pdf_path: str | Path) -> ParseResult:
    """
    慢车道解析入口。

    将每页渲染为图像，调用多模态大模型做端到端解析。

    参数:
        pdf_path: PDF 文件路径

    返回:
        标准化的 ParseResult
    """
    start_time = time.time()
    pdf_path = Path(pdf_path)

    logger.info(f"[慢车道] 开始解析: {pdf_path.name}")

    result = ParseResult(
        file_name=pdf_path.name,
        file_path=str(pdf_path),
        channel="mixed",
    )

    try:
        with fitz.open(str(pdf_path)) as doc:
            result.total_pages = doc.page_count

            for page_num, page in enumerate(doc, start=1):
                logger.info(f"[慢车道] 解析第 {page_num}/{result.total_pages} 页")

                # 渲染页面为图像
                image_b64 = _render_page_to_base64(page)

                # 调用 VLM
                if VLM_MODEL == "local":
                    markdown = _call_vlm_local(image_b64, DOCUMENT_PARSE_PROMPT)
                else:
                    markdown = _call_vlm_api(image_b64, DOCUMENT_PARSE_PROMPT)

                # 将 VLM 输出的 Markdown 按块拆解
                result.blocks.append(
                    ParsedBlock(
                        block_type="text",  # 整体作为一个文本块
                        content=markdown,
                        page_num=page_num,
                        source="vlm",
                    )
                )

        logger.info(f"[慢车道] 解析完成: {result.total_pages} 页")

    except Exception as e:
        logger.error(f"[慢车道] 解析失败: {e}")
        result.error = str(e)

    result.parse_time_ms = int((time.time() - start_time) * 1000)
    return result
