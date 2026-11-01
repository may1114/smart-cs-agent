# rag/parsing/assessor.py
"""
文档复杂度研判引擎。

职责：在解析之前，判断文档是 "simple" 还是 "hard"。

决策依据（全部基于文档内在特征，不依赖外部模型）：
1. 数字文本层覆盖率 — 扫描件一定是 hard
2. 表格密度 — 表格密集的文档走快车道容易丢结构
3. 图像占比 — 图文混排文档走快车道容易丢失版面信息
4. 公式痕迹 — 公式需要特殊处理，快车道不支持

设计原则：
- 宁可将边界情况判为 hard，也不要漏掉真正复杂的文档
- 研判本身必须快（毫秒级），不能成为瓶颈
"""

import logging
import re
from pathlib import Path

from rag.parsing.pymupdf_extract import (
    extract_tables_native,
    extract_text_layer,
    get_image_regions,
)

logger = logging.getLogger(__name__)

# ============================================================
# 研判阈值（可配置）
# ============================================================
# 文本层覆盖率阈值：低于此值判为扫描件 → hard
TEXT_COVERAGE_THRESHOLD = 0.3

# 表格密度阈值：每页平均表格数超过此值 → hard
TABLE_DENSITY_THRESHOLD = 0.5

# 图像占比阈值：图像面积占页面面积比例超过此值 → hard
IMAGE_RATIO_THRESHOLD = 0.3

# 公式检测正则：匹配常见的 LaTeX 公式片段或数学符号
FORMULA_PATTERN = re.compile(
    r"(\$.*?\$|\\\(.*?\\\)|\\begin\{equation\}|"
    r"[∑∏∫√±×÷≈≠≤≥∞∂∆∇])"
)


def assess_document(pdf_path: str | Path) -> dict:
    """
    对文档进行复杂度研判。

    参数:
        pdf_path: PDF 文件路径

    返回:
        {
            "complexity": "simple" | "hard",
            "reason": "触发 hard 的具体原因",
            "features": {
                "text_coverage": float,
                "table_density": float,
                "image_ratio": float,
                "has_formula": bool,
                "is_scanned": bool,
            }
        }
    """
    pdf_path = Path(pdf_path)
    logger.info(f"开始复杂度研判: {pdf_path.name}")

    # ---- 特征 1：文本层覆盖率 ----
    full_text, avg_chars, total_pages = extract_text_layer(pdf_path)
    # 假设每页平均 1500 字符是“完整文本层”，归一化到 0-1
    text_coverage = min(avg_chars / 1500.0, 1.0)
    is_scanned = text_coverage < TEXT_COVERAGE_THRESHOLD

    # ---- 特征 2：表格密度 ----
    tables = extract_tables_native(pdf_path)
    table_density = len(tables) / max(1, total_pages)

    # ---- 特征 3：图像占比 ----
    images = get_image_regions(pdf_path)
    total_image_area = sum(
        img["count"] * img["page_area"] * 0.1  # 粗略估算：每张图约占页面 10%
        for img in images
    )
    total_page_area = total_pages * (images[0]["page_area"] if images else 1)
    image_ratio = min(total_image_area / max(1, total_page_area), 1.0)

    # ---- 特征 4：公式痕迹 ----
    has_formula = bool(FORMULA_PATTERN.search(full_text))

    # ---- 决策 ----
    reasons = []

    if is_scanned:
        reasons.append(
            f"扫描件（文本层覆盖率 {text_coverage:.2f} < {TEXT_COVERAGE_THRESHOLD}）"
        )

    if table_density > TABLE_DENSITY_THRESHOLD:
        reasons.append(
            f"表格密集（{table_density:.2f} 表/页 > {TABLE_DENSITY_THRESHOLD}）"
        )

    if image_ratio > IMAGE_RATIO_THRESHOLD:
        reasons.append(f"图像占比高（{image_ratio:.2f} > {IMAGE_RATIO_THRESHOLD}）")

    if has_formula:
        reasons.append("包含公式，快车道不支持公式解析")

    complexity = "hard" if reasons else "simple"
    reason = "; ".join(reasons) if reasons else "页面特征简单，走快车道"

    features = {
        "text_coverage": round(text_coverage, 3),
        "table_density": round(table_density, 3),
        "image_ratio": round(image_ratio, 3),
        "has_formula": has_formula,
        "is_scanned": is_scanned,
    }

    logger.info(f"研判结果: {complexity} | {reason}")
    logger.info(f"特征指标: {features}")

    return {
        "complexity": complexity,
        "reason": reason,
        "features": features,
    }
