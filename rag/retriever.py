import logging
from functools import lru_cache

import jieba
from chromadb.api.models.Collection import Collection
from llama_index.core import Settings, VectorStoreIndex
from llama_index.core.retrievers import (
    QueryFusionRetriever,
    VectorIndexRetriever,
)
from llama_index.core.retrievers.fusion_retriever import FUSION_MODES
from llama_index.core.schema import NodeWithScore, TextNode
from llama_index.embeddings.openai import OpenAIEmbedding
from llama_index.llms.openai_like import OpenAILike
from llama_index.retrievers.bm25 import BM25Retriever
from llama_index.vector_stores.chroma import ChromaVectorStore

from config.settings import settings

# ============================================================
# 检索参数
# ============================================================
# 每个检索器各自召回的候选数量
VECTOR_TOP_K = 8  # 向量检索召回 8 条
BM25_TOP_K = 8  # BM25 召回 8 条

# RRF 融合后最终保留的数量
# 融合后取 Top-8 交给 Reranker 精排
FUSED_TOP_K = 8

logger = logging.getLogger(__name__)


def chinese_tokenizer(text: str | list[str]) -> list[str]:
    """
    BM25Retriver的tokenizer是按空格来分词的，这个对中文无效
    所以引入jieba来对中文分词
    中文分词器，使用jieba进行分词并去除空格
    参数:
        text: 待分词的文本

    返回:
        分词后的 token 列表
    """
    if isinstance(text, list):
        return text
    return [token for token in jieba.cut(text) if token.strip()]


@lru_cache(maxsize=1)
def _load_index() -> tuple[VectorStoreIndex, Collection]:
    """
    从 ChromaDB 加载已持久化的向量索引。

    用 lru_cache 保证只加载一次，后续调用直接返回缓存的索引对象。
    这在 FastAPI 服务中很重要——每次请求都重新加载索引会非常慢。

    返回:
        LlamaIndex 的 VectorStoreIndex 实例
    """
    logger.info("首次加载向量索引...")
    import chromadb

    from rag.indexer import CHROME_COLLECTION_NAME, CHROME_DB_DIR

    Settings.embed_model = OpenAIEmbedding(
        model_name="text-embedding-v4",
        api_key=settings.openai_api_key.get_secret_value(),
        api_base=settings.llm_base_url,
        embed_batch_size=10,
    )
    Settings.llm = OpenAILike(
        model="qwen3.7-plus",  # 你的百炼大模型
        api_key=settings.openai_api_key.get_secret_value(),
        api_base=settings.llm_base_url,
        is_chat_model=True,
        context_window=32000,
    )
    chroma_db = chromadb.PersistentClient(CHROME_DB_DIR)
    chroma_collection = chroma_db.get_collection(CHROME_COLLECTION_NAME)
    chroma_vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
    index = VectorStoreIndex.from_vector_store(
        vector_store=chroma_vector_store, embed_model=Settings.embed_model
    )
    logger.info(f"索引加载完成，集合中共 {chroma_collection.count()} 条记录")
    return index, chroma_collection


@lru_cache(maxsize=1)
def _get_fusion_retriever() -> QueryFusionRetriever:
    """
    构建混合检索器（向量 + BM25）。

    用 lru_cache 保证只构建一次。
    BM25 需要从索引的 docstore 中取出所有节点文本来构建倒排索引，
    这个过程有一定开销，缓存起来避免重复构建。

    返回:
        配置好的 QueryFusionRetriever 实例
    """
    logger.info("构建混合检索器...")
    index, collection = _load_index()
    # ---读取chroma中的数据
    data = collection.get(include=["documents", "metadatas"])
    all_nodes = []
    if data and data["documents"]:
        for node_id, text, meta in zip(
            data["ids"], data["documents"], data["metadatas"]
        ):
            if text:  # 过滤空文本
                all_nodes.append(TextNode(id_=node_id, text=text, metadata=meta or {}))

    if not all_nodes:
        raise ValueError(
            "ChromaDB 中没有提取到任何文档，无法构建 BM25！请检查 indexer.py 是否成功写入了数据。"
        )

    logger.info(f"成功从 ChromaDB 提取 {len(all_nodes)} 个节点用于 BM25")
    # ---- 检索器 1：向量检索（语义匹配）----
    vector_retriver = VectorIndexRetriever(index=index, similarity_top_k=VECTOR_TOP_K)
    # ---- 检索器 2：BM25 检索（关键词精确匹配）----
    # 从索引的 docstore 中取出所有节点，构建 BM25 倒排索引
    # all_nodes = list(index.docstore.docs.values())
    bm25_retriver = BM25Retriever.from_defaults(
        nodes=all_nodes,
        similarity_top_k=BM25_TOP_K,
        stemmer=chinese_tokenizer,
    )
    # ---- 融合器：RRF（融合召回）----
    retriever = QueryFusionRetriever(
        retrievers=[vector_retriver, bm25_retriver],
        mode=FUSION_MODES.RECIPROCAL_RANK,
        num_queries=1,
        similarity_top_k=FUSED_TOP_K,
        use_async=False,
        verbose=True,
    )
    logger.info("混合检索器构建完成")
    return retriever


def retrieve(query: str) -> list[NodeWithScore]:
    """
    对查询执行混合检索。

    这是 Agent 的 retrieve_knowledge 节点调用的入口。

    参数:
        query: 用户查询（如"空调不制冷怎么办"）

    返回:
        按相关性排序的节点列表，每个节点包含文本内容和元数据
    """
    retriever = _get_fusion_retriever()
    nodes = retriever.retrieve(query)
    logger.info(f"检索完成: query='{query}'，返回 {len(nodes)} 条结果")
    return nodes


def retrieve_texts(query: str, top_k: int = 5) -> list[str]:
    """
    检索并返回纯文本列表（方便 Agent 节点直接使用）。

    参数:
        query: 用户查询
        top_k: 返回前 k 条

    返回:
        文本片段列表
    """
    nodes = retrieve(query)
    return [node.get_content() for node in nodes[:top_k]]


# ============================================================
# 本地调试：直接运行此文件可测试检索效果
# ============================================================
if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )

    # 几个典型查询，覆盖使用、保养、安装、维修四类问题
    test_queries = [
        "林薇在分析 “心灵花园” 社区时，看到了哪些异常数据？",  # 实体+事件查询
        "林薇的职业是什么？",  # 动机查询
        "“觉醒俱乐部” 是谁向林晓宇介绍的？",  # 外貌描述（通常涉及大段文本）
        "林薇来到废弃待拆迁楼房，空气中能够闻到什么气味？",  # 跨段落的状态变化
    ]
    for q in test_queries:
        print(f"\n{'=' * 60}")
        print(f"查询: {q}")
        print("=" * 60)
        results = retrieve(q)
        for i, node in enumerate(results[:3], 1):
            content = node.get_content()[:120].replace("\n", " ")
            source = node.metadata.get("file_name", "unknown")
            print(f"  [{i}] score={node.score:.4f} | {source}")
            print(f"      {content}...")
