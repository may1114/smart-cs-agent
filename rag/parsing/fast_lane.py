"""
快车道解析器。

适用场景：
- born-digital PDF（有原生文本层）
- 简单扫描件（无表格/公式，纯文字）

技术栈：
- PyMuPDF：提取原生文本和表格
- PaddleOCR PP-StructureV3：版面分析 + 基础 OCR

优势：
- 毫秒级响应
- 零 GPU 成本（PaddleOCR 可 CPU 运行）
- 对简单文档精度足够

限制：
- 不支持复杂表格结构还原
- 不支持公式识别
- 对多栏排版处理有限
"""

import logging
import time
from pathlib import Path

import fitz

from rag.parsing.pymupdf_extract import (
    extract_tables_native,
    extract_text_layer,
)
from rag.parsing.schema import ParsedBlock, ParseResult

logger = logging.getLogger(__name__)


def parse_fast(pdf_path: str | Path) -> ParseResult:
    """
    快车道解析入口。

    参数:
        pdf_path: PDF 文件路径

    返回:
        标准化的 ParseResult
    """
    start_time = time.time()
    pdf_path = Path(pdf_path)

    logger.info(f"[快车道] 开始解析: {pdf_path.name}")

    result = ParseResult(
        file_name=pdf_path.name,
        file_path=str(pdf_path),
        channel="digital",
    )

    try:
        # ---- Step 1: 提取原生文本 ----
        full_text, avg_chars, total_pages = extract_text_layer(pdf_path)
        result.total_pages = total_pages
        result.text_layer_coverage = min(avg_chars / 1500.0, 1.0)

        # ---- Step 2: 按页提取文本，构建 block ----
        with fitz.open(str(pdf_path)) as doc:
            for page_num, page in enumerate(doc, start=1):
                page_text = page.get_text("text").strip()
                logger.info(f"page_text: {page_text}")
                if page_text:
                    result.blocks.append(
                        ParsedBlock(
                            block_type="text",
                            content=page_text,
                            page_num=page_num,
                            source="pymupdf",
                        )
                    )

        # ---- Step 3: 提取原生表格 ----
        tables = extract_tables_native(pdf_path)
        for table in tables:
            result.blocks.append(
                ParsedBlock(
                    block_type="table",
                    content=table["html"],
                    page_num=table["page_num"],
                    bbox=table.get("bbox"),
                    source="pymupdf",
                )
            )
        result.table_density = len(tables) / max(1, total_pages)

        logger.info(
            f"[快车道] 解析完成: {len(result.blocks)} 个块, {result.total_pages} 页"
        )

    except Exception as e:
        logger.error(f"[快车道] 解析失败: {e}")
        result.error = str(e)

    result.parse_time_ms = int((time.time() - start_time) * 1000)
    return result


def parse_fast_with_ocr(pdf_path: str | Path) -> ParseResult:
    """
    快车道 + PaddleOCR（适用于无文本层的简单扫描件）。

    当 PyMuPDF 提取不到文本时，用 PaddleOCR 做基础 OCR。
    只做文字识别，不做复杂版面分析。

    注意：PaddleOCR 首次使用会下载模型，约 200MB。
    """
    start_time = time.time()
    pdf_path = Path(pdf_path)

    # 先尝试原生文本层
    result = parse_fast(pdf_path)

    # 如果文本层稀疏，补充 OCR
    if result.text_layer_coverage < 0.3:
        logger.info("[快车道] 文本层稀疏，启用 PaddleOCR")

        try:
            from paddleocr import PaddleOCR

            # 初始化 OCR（首次会下载模型）
            ocr = PaddleOCR(
                use_angle_cls=True,
                lang="ch",  # 中文
                show_log=False,
            )

            with fitz.open(str(pdf_path)) as doc:
                for page_num, page in enumerate(doc, start=1):
                    # 将页面渲染为图像
                    pix = page.get_pixmap(dpi=200)
                    img_bytes = pix.tobytes("png")

                    # 用 PaddleOCR 识别
                    ocr_result = ocr.ocr(img_bytes, cls=True)

                    if ocr_result and ocr_result[0]:
                        page_text = "\n".join(line[1][0] for line in ocr_result[0])
                        result.blocks.append(
                            ParsedBlock(
                                block_type="text",
                                content=page_text,
                                page_num=page_num,
                                source="paddleocr",
                            )
                        )

            result.channel = "scanned"

        except ImportError:
            logger.warning("PaddleOCR 未安装，跳过 OCR 补充")
        except Exception as e:
            logger.error(f"[快车道] OCR 失败: {e}")

    result.parse_time_ms = int((time.time() - start_time) * 1000)
    return result
