"""
基于 PyMuPDF 的数字文本层提取。

职责：
1. 检测 PDF 页面是否有可选文本（判断是否为扫描件）
2. 提取原生文本内容
3. 检测表格结构（PyMuPDF 原生 find_tables 对 born-digital PDF 很快）

这是复杂度研判和快车道共用的基础模块。
"""

import logging
from pathlib import Path

import fitz  # PyMuPDF

logger = logging.getLogger(__name__)

# 判定阈值：如果每页平均字符数低于这个值，认为是扫描件
SPARSE_CHARS_PER_PAGE = 40


def page_count(pdf_path: str | Path) -> int:
    """返回 PDF 总页数。"""
    with fitz.open(str(pdf_path)) as doc:
        return doc.page_count


def extract_text_layer(
    pdf_path: str | Path,
) -> tuple[str, float, int]:
    """
    提取 PDF 的数字文本层。

    参数:
        pdf_path: PDF 文件路径

    返回:
        (全文文本, 每页平均字符数, 总页数)
    """
    total_text = []
    total_pages = 0

    with fitz.open(str(pdf_path)) as doc:
        total_pages = doc.page_count
        for page in doc:
            # get_text("text") 返回页面的纯文本
            text = page.get_text("text")
            total_text.append(text)

    full_text = "\n".join(total_text)
    avg_chars = len(full_text.strip()) / max(1, total_pages)

    return full_text, avg_chars, total_pages


def has_selectable_text(
    pdf_path: str | Path,
    threshold: int = SPARSE_CHARS_PER_PAGE,
) -> bool:
    """
    判断 PDF 是否有足够的可选文本。

    返回 True 表示是 born-digital PDF（有文本层），
    返回 False 表示是扫描件或文本层稀疏。
    """
    _, avg_chars, _ = extract_text_layer(pdf_path)
    return avg_chars >= threshold


def extract_tables_native(
    pdf_path: str | Path,
) -> list[dict]:
    """
    用 PyMuPDF 原生 API 提取表格结构。

    对 born-digital PDF 来说，这比 OCR 快得多，
    而且能直接拿到单元格拓扑结构。

    参数:
        pdf_path: PDF 文件路径

    返回:
        表格列表，每个表格包含页码和 HTML 内容
    """
    tables = []

    with fitz.open(str(pdf_path)) as fData:
        for page_num, page in enumerate(fData, start=1):
            try:
                # find_tables 是 PyMuPDF 的表格检测 API
                tab_finder = page.find_tables()
                for table in tab_finder.tables:
                    # to_html() 将表格转为 HTML
                    tables.append(
                        {
                            "page_num": page_num,
                            "html": table.to_html(),
                            "bbox": list(table.bbox),
                        }
                    )
            except Exception as e:
                # 某些 PDF 可能不支持 find_tables，跳过即可
                logger.debug(f"第 {page_num} 页表格检测失败: {e}")

    return tables


def get_image_regions(
    pdf_path: str | Path,
) -> list[dict]:
    """
    检测页面中的图像区域。

    用于计算图像占比，辅助复杂度研判。

    返回:
        图像区域列表，每项包含页码和 bbox
    """
    images = []
    with fitz.open(str(pdf_path)) as doc:
        for page_num, page in enumerate(doc, start=1):
            # get_images() 返回页面上的图像列表
            img_list = page.get_images(full=True)
            if img_list:
                # 获取页面尺寸，用于计算图像占比
                rect = page.rect
                page_area = rect.width * rect.height
                images.append(
                    {
                        "page_num": page_num,
                        "count": len(img_list),
                        "page_area": page_area,
                    }
                )
    return images
