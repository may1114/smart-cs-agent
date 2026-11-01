"""
黄金数据集构建。

从 LangSmith 中筛选高评分的 trace，构建黄金数据集，
用于后续的离线评估和回归测试。

典型使用流程：
1. 线上运行 1-2 周，积累用户反馈和 LLM 评估数据
2. 运行 build_golden_dataset() 拉取高评分 trace
3. 在 tests/evals/ 里用 LangSmith evaluate 在黄金数据集上跑回归测试
"""

import logging

from langsmith import Client

from config.settings import settings

logger = logging.getLogger(__name__)

DEFAULT_DATASET_NAME = "cs_golden_dataset"


def _get_ls_client() -> Client:
    """懒加载 LangSmith 客户端。"""
    return Client(
        api_url=settings.langsmith_endpoint,
        api_key=settings.langsmith_api_key,
    )


def build_golden_dataset(
    dataset_name: str = DEFAULT_DATASET_NAME,
    max_examples: int = 100,
    min_faithfulness: float = 0.85,
    min_relevance: float = 0.9,
    include_user_liked: bool = True,
    overwrite: bool = False,
) -> dict:
    """
    从 LangSmith 拉取高评分 trace，构建黄金数据集。

    筛选条件（同时满足）：
    1. 忠实度 >= min_faithfulness
    2. 回答相关性 >= min_relevance
    3. （可选）用户点赞

    参数:
        dataset_name:        数据集名称
        max_examples:        最多拉取多少条样本
        min_faithfulness:    忠实度阈值
        min_relevance:       相关性阈值
        include_user_liked:  是否额外包含所有用户点赞的样本
        overwrite:           是否覆盖同名数据集

    返回:
        {"dataset_id": "...", "num_examples": N, "status": "ok"}
    """
    client = _get_ls_client()

    logger.info(f"开始构建黄金数据集: {dataset_name}")
    logger.info(f"筛选条件: 忠实度>={min_faithfulness}, 相关性>={min_relevance}")
    # 1. 查看数据集，无，则创建，有，看是否覆盖，是，就删除原来的，然后重建，否，则不做处理
    try:
        dataset = client.read_dataset(dataset_name=dataset_name)
        if overwrite:
            logger.warning(f"数据集 {dataset_name} 已存在，overwrite=True 将删除重建")
            client.delete_dataset(dataset_name=dataset_name)
            dataset = client.create_dataset(
                dataset_name=dataset_name,
                description="客服 Agent 黄金数据集，从高评分 trace 自动构建",
            )
        else:
            logger.info(f"数据集 {dataset_name} 已存在，overwrite=False, 追加数据")
    except Exception:
        logger.info(f"数据集 {dataset_name} 不存在，o创建")
        dataset = client.create_dataset(
            dataset_name=dataset_name,
            description="客服 Agent 黄金数据集，从高评分 trace 自动构建",
        )
        logger.info("数据集创建成功")
    # ---- Step 2: 筛选高评分 trace ----
    # 用 LangSmith 的 filter 语法筛选
    # 关键：需要在 run 上带 feedback，且 feedback 分数达标
    # 选择出来的都是忠实度>=min_faithfulness的反馈
    query = (
        f'and(eq(feedback_key,"{FEEDBACK_KEY_FAITHFULNESS}"),'
        f"gte(feedback_score,{min_faithfulness}))"
    )
    try:
        runs = list(
            client.list_runs(
                project_name=settings.langsmith_project,
                filter=query,
                limit=max_examples,
            )
        )
    except Exception as e:
        logger.error(f"查询 trace 失败: {e}")
        return {"status": "error", "message": str(e)}

    logger.info(f"筛选到 {len(runs)} 条候选 trace")
    # ---- Step 3: 逐条转为 dataset example ----
    added = 0
    skipped = 0
    for run in runs:
        try:
            # 提取输入输出
            # 输入约定：LangSmith trace 的 inputs 里通常有 user_query 或 question
            inputs = run.inputs or {}
            question = (
                inputs.get("user_query")
                or inputs.get("question")
                or inputs.get("query")
                or ""
            )
            if not question:
                logger.debug(f"跳过 run {run.id}: 无 question")
                skipped += 1
                continue
            # 提取输出
            outputs = run.outputs or {}
            answer = outputs.get("answer") or outputs.get("final_answer") or ""
            if not answer:
                logger.debug(f"跳过 RUN {run.id}:无answer")
                skipped += 1
                continue
            # 检查相关性阈值（如果该 run 有这条 feedback）
            feedbacks = list(client.list_feedback(run_ids=[run.id]))
            relevance_scores = [
                fb.score
                for fb in feedbacks
                if fb.key == FEEDBACK_KEY_RELEVANCE and fb.score is not None
            ]
            if relevance_scores and max(relevance_scores) < min_relevance:
                # 分数不达标，跳过
                logger.debug(
                    f"跳过 run {run.id}: 相关性 {max(relevance_scores)} "
                    f"< {min_relevance}"
                )
                skipped += 1
                continue

            # 都符合条件后，写入数据集
            client.create_example(
                inputs={"question": question},
                outputs={"answer": answer},
                dataset_id=dataset.id,
                metadata={
                    "run_id": str(run.id),
                    "faithfulness": next(
                        (
                            fb.score
                            for fb in feedbacks
                            if fb.key == FEEDBACK_KEY_FAITHFULNESS
                        ),
                        None,
                    ),
                    "relevance": max(relevance_scores) if relevance_scores else None,
                    "source": "auto_built_from_feedback",
                },
            )
            added += 1
        except Exception as e:
            logger.error(f"处理 run {run.id} 失败: {e}")
            skipped += 1
    logger.info(f"黄金数据集构建完成: 新增 {added} 条，跳过 {skipped} 条")

    return {
        "status": "ok",
        "dataset_id": str(dataset.id),
        "dataset_name": dataset_name,
        "num_examples": added,
        "skipped": skipped,
    }


# ============================================================
# 从用户点赞的 trace 构建
# ============================================================
def add_user_liked_examples(
    dataset_name: str = DEFAULT_DATASET_NAME,
    max_examples: int = 50,
) -> dict:
    """
    从用户点赞的 trace 中提取样本，加入黄金数据集。

    用户点赞是“人肉标注”，比 LLM 评估更可靠，
    但要小心用户误赞（比如手抖点错），所以作为补充来源。

    参数:
        dataset_name: 目标数据集
        max_examples: 最多拉取多少条

    返回:
        同 build_golden_dataset
    """
    client = _get_ls_client()

    try:
        dataset = client.read_dataset(dataset_name=dataset_name)
    except Exception:
        logger.error(f"数据集 {dataset_name} 不存在，请先调用 build_golden_dataset")
        return {"status": "error", "message": "dataset not found"}

    # 筛选用户点赞的 trace
    query = f'and(eq(feedback_key, "{FEEDBACK_KEY_USER}"), eq(feedback_score, 1))'

    runs = list(
        client.list_runs(
            project_name=settings.langsmith_project,
            filter=query,
            limit=max_examples,
        )
    )

    logger.info(f"筛选到 {len(runs)} 条用户点赞的 trace")

    added = 0
    for run in runs:
        try:
            inputs = run.inputs or {}
            outputs = run.outputs or {}

            question = (
                inputs.get("user_query")
                or inputs.get("question")
                or inputs.get("query")
                or ""
            )
            answer = outputs.get("answer") or outputs.get("final_answer") or ""

            if not question or not answer:
                continue

            client.create_example(
                inputs={"question": question},
                outputs={"answer": answer},
                dataset_id=dataset.id,
                metadata={
                    "run_id": str(run.id),
                    "source": "user_liked",
                },
            )
            added += 1
        except Exception as e:
            logger.warning(f"处理 run {run.id} 失败: {e}")

    logger.info(f"从用户点赞添加 {added} 条样本")
    return {"status": "ok", "num_examples": added}


from feedback.collector import (
    FEEDBACK_KEY_FAITHFULNESS,
    FEEDBACK_KEY_RELEVANCE,
    FEEDBACK_KEY_USER,
)
