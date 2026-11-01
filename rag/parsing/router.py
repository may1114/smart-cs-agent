"""
任务路由层。

职责：
1. 统一接入文档解析请求
2. 调用复杂度研判引擎做路由决策
3. 调度快车道/慢车道执行解析
4. 维护任务状态和全链路追踪
5. 输出标准化的 ParseResult

对外暴露 parse_document() 一个函数，下游只调这个。
"""

import logging
import time
from pathlib import Path

from rag.parsing.assessor import assess_document
from rag.parsing.fast_lane import parse_fast
from rag.parsing.schema import ParseResult
from rag.parsing.slow_lane import parse_slow

logger = logging.getLogger(__name__)

# ============================================================
# 任务状态追踪
# ============================================================
# 简单的内存状态表，生产环境应替换为 Redis
_task_store: dict = {}


def _update_task(task_id: str, status: str, detail: str = ""):
    """更新任务状态。"""
    _task_store[task_id] = {
        "status": status,
        "detail": detail,
        "updated_at": time.time(),
    }
    logger.info(f"[任务 {task_id}] {status}: {detail}")


def get_task_status(task_id: str) -> dict | None:
    """查询任务状态。"""
    return _task_store.get(task_id)


# ============================================================
# 主入口
# ============================================================
def parse_document(
    pdf_path: str | Path,
    task_id: str = "",
    force_route: str = "",  # 可选：强制指定 simple/hard，用于测试
) -> ParseResult:
    """
    文档解析的统一入口。

    这是整个动态路由架构对外的唯一接口。下游（indexer）只需要调用这个函数，
    不需要关心文档走了哪条链路。

    参数:
        pdf_path: PDF 文件路径
        task_id: 任务 ID（用于状态追踪），不传则自动生成
        force_route: 强制路由到指定链路（"simple" / "hard"），
                     用于 A/B 测试和调试。生产环境不要用。

    返回:
        标准化的 ParseResult

    使用示例:
        result = parse_document("松下空调说明书.pdf")
        markdown = result.to_markdown()
        # 把 markdown 交给 chunking 和索引
    """
    pdf_path = Path(pdf_path)
    if not pdf_path.exists():
        raise FileNotFoundError(f"文件不存在: {pdf_path}")

    if not task_id:
        task_id = f"parse_{pdf_path.stem}_{int(time.time())}"

    _update_task(task_id, "routing", "正在研判文档复杂度")

    # ============================================================
    # Step 1: 复杂度研判
    # ============================================================
    if force_route:
        # 调试模式：强制指定路由
        assessment = {
            "complexity": force_route,
            "reason": f"强制路由: {force_route}",
            "features": {},
        }
    else:
        assessment = assess_document(pdf_path)

    complexity = assessment["complexity"]
    reason = assessment["reason"]

    _update_task(task_id, "parsing", f"路由决策: {complexity} | 原因: {reason}")

    # ============================================================
    # Step 2: 调度对应链路
    # ============================================================
    if complexity == "simple":
        # 快车道：先试原生文本，稀疏则补充 OCR
        result = parse_fast(pdf_path)
        logger.info("快车道：先试原生文本，稀疏则补充 OCR")

        # 如果原生文本层不足，自动升级到 OCR 版本
        # if result.text_layer_coverage < 0.3:
        # logger.info("[路由] 快车道文本层稀疏，自动升级到 PaddleOCR")
        # result = parse_fast_with_ocr(pdf_path)
    else:
        # 慢车道：多模态大模型端到端解析
        logger.info("慢车道：多模态大模型端到端解析")
        result = parse_slow(pdf_path)

    # ============================================================
    # Step 3: 填充路由元数据
    # ============================================================
    result.complexity = complexity
    result.route_reason = reason
    if assessment.get("features"):
        result.text_layer_coverage = assessment["features"].get(
            "text_coverage", result.text_layer_coverage
        )
        result.table_density = assessment["features"].get(
            "table_density", result.table_density
        )
        result.image_ratio = assessment["features"].get(
            "image_ratio", result.image_ratio
        )

    # ============================================================
    # Step 4: 更新任务状态
    # ============================================================
    if result.error:
        _update_task(task_id, "failed", result.error)
    else:
        _update_task(
            task_id,
            "done",
            f"解析完成: {len(result.blocks)} 个块, {result.parse_time_ms}ms",
        )

    return result


# ============================================================
# 批量解析
# ============================================================
def parse_directory(
    dir_path: str | Path,
    pattern: str = "*.pdf",
    task_id: str = "",
    force_route: str = "",  # 可选：强制指定 simple/hard，用于测试
) -> list[ParseResult]:
    """
    批量解析目录下的所有 PDF。

    对每个文件独立做路由决策。

    参数:
        dir_path: 目录路径
        pattern: 文件匹配模式

    返回:
        ParseResult 列表
    """
    dir_path = Path(dir_path)
    results = []

    pdf_files = sorted(dir_path.glob(pattern))
    logger.info(f"发现 {len(pdf_files)} 个 PDF 文件")

    for pdf_file in pdf_files:
        logger.info(f"\n{'=' * 60}")
        logger.info(f"处理: {pdf_file.name}")
        logger.info("=" * 60)

        result = parse_document(pdf_file, task_id=task_id, force_route=force_route)
        results.append(result)

    # 汇总统计
    simple_count = sum(1 for r in results if r.complexity == "simple")
    hard_count = sum(1 for r in results if r.complexity == "hard")
    total_time = sum(r.parse_time_ms for r in results)

    logger.info(f"\n{'=' * 60}")
    logger.info("批量解析完成:")
    logger.info(f"  快车道: {simple_count} 个文件")
    logger.info(f"  慢车道: {hard_count} 个文件")
    logger.info(f"  总耗时: {total_time}ms")
    logger.info("=" * 60)

    return results
