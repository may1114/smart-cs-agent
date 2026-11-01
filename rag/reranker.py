"""
BGE Reranker 二次精排。

职责：
1. 封装 BGE Reranker 交叉编码器模型
2. 对混合检索返回的候选节点做精排
3. 返回 Top-N 最相关的节点

Reranker 与向量检索的区别：
- 向量检索：Bi-Encoder，query 和 doc 分别编码，计算余弦相似度，快但精度有限
- Reranker：Cross-Encoder，query 和 doc 拼接后一起编码，精度高但慢

所以典型做法是"粗召回 + 精排"：
- 混合检索召回 Top-20~50 候选（快）
- Reranker 从中精排选出 Top-5（准）
"""

import logging
from functools import lru_cache

from llama_index.core.schema import NodeWithScore
from llama_index.postprocessor.flag_embedding_reranker import FlagEmbeddingReranker
from openai import OpenAI

from config.settings import settings

# ============================================================
# Reranker 配置
# ============================================================
# BGE Reranker 模型选择：
# - bge-reranker-v2-m3：多语言，中文效果好，模型较大（~600MB）
# - bge-reranker-base：轻量版，速度快，效果略降
# - bge-reranker-large：效果最好，但更慢
RERANKER_MODEL_NAME = "BAAI/bge-reranker-v2-m3"

# 精排后保留的数量
RERANK_TOP_K = 5

# 精排时每个文档的 token 上限
# 太大会慢，太小会截断信息。512 对说明书文档足够
RERANK_MAX_LENGTH = 512

logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def _get_reranker() -> FlagEmbeddingReranker:
    """
    获取 Reranker 实例。
    """
    logger.info(f"加载 Reranker 模型: {RERANKER_MODEL_NAME}")
    reranker = FlagEmbeddingReranker(
        model=RERANKER_MODEL_NAME, top_n=RERANK_TOP_K, use_fp16=True
    )

    logger.info("Reranker 模型加载完成")
    return reranker


def rerank_with_qwen3(
    query: str, nodes: list[NodeWithScore], top_k: int = RERANK_TOP_K
) -> list[NodeWithScore]:
    client = OpenAI(
        api_key=settings.openai_api_key.get_secret_value(),
        base_url="https://ws-90br14ibtdafewrm.cn-beijing.maas.aliyuncs.com/compatible-api/v1",
    )

    # 提取候选文档文本
    documents = [node.get_content() for node in nodes]
    results = client.post(
        "/reranks",
        body={
            "model": "qwen3-rerank",
            "query": query,
            "documents": documents,
            "top_n": top_k,
        },
        cast_to=object,
    )
    # 根据 API 返回的索引，重新排序原始 nodes
    ranked_indices = [item["index"] for item in results["results"]]
    reranked = [nodes[i] for i in ranked_indices]
    for i, node in enumerate(reranked[:top_k], 1):
        preview = node.get_content()[:80].replace("\n", " ")
        logger.debug(f"  [{i}] score={node.score:.4f} | {preview}...")
    return reranked[:top_k]


def rerank(
    query: str, nodes: list[NodeWithScore], top_k: int = RERANK_TOP_K
) -> list[NodeWithScore]:
    """
    对混合检索返回的候选节点做精排。

    参数:
        query: 用户原始查询
        nodes: 混合检索返回的候选节点列表
        top_k: 精排后保留的数量

    返回:
        精排后的节点列表，按相关性从高到低排序

    使用示例:
        from rag.retriever import retrieve
        from rag.reranker import rerank

        candidates = retrieve("空调不制冷怎么办")  # 粗召回 8 条
        final = rerank("空调不制冷怎么办", candidates)  # 精排到 5 条
    """
    if not nodes:
        logger.warning("rerank 收到空节点列表，直接返回")
        return []
    logger.info(f"开始精排: {len(nodes)} 条候选 → Top-{top_k}")
    reranker = _get_reranker()
    result = reranker.postprocess_nodes(query_str=query, nodes=nodes)
    top_result = result[:top_k]
    logger.info(f"精排完成，最终返回 {len(top_result)} 条")
    for i, node in enumerate(top_result, 1):
        preview = node.get_content()[:80].replace("\n", " ")
        logger.debug(f"  [{i}] score={node.score:.4f} | {preview}...")

    return top_result


# ============================================================
# 完整检索链路（粗召回 + 精排）
# ============================================================
def retrieve_and_rerank(query: str) -> list[NodeWithScore]:
    """
    完整的检索链路：混合检索 → Reranker 精排。

    这是 Agent 应该调用的顶层函数。

    参数:
        query: 用户查询

    返回:
        精排后的 Top-5 节点
    """
    from rag.retriever import retrieve

    candidates = retrieve(query)
    return rerank(query, candidates)


def retrieve_and_rerank_text(query: str) -> list[str]:
    result = retrieve_and_rerank(query)
    return [node.get_content() for node in result]


# ============================================================
# 本地调试：对比粗召回 vs 精排的效果
# ============================================================
if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )

    from rag.retriever import retrieve

    test_query = "空调室外机安装需要注意什么"

    print(f"\n{'=' * 60}")
    print(f"查询: {test_query}")
    print("=" * 60)

    # 粗召回结果
    print("\n--- 混合检索粗召回（Top-8）---")
    candidates = retrieve(test_query)
    for i, node in enumerate(candidates, 1):
        preview = node.get_content()[:100].replace("\n", " ")
        print(f"  [{i}] score={node.score:.4f} | {preview}...")

    # 精排结果
    print("\n--- Reranker 精排后（Top-5）---")
    final = rerank(test_query, candidates)
    for i, node in enumerate(final, 1):
        preview = node.get_content()[:100].replace("\n", " ")
        print(f"  [{i}] score={node.score:.4f} | {preview}...")
