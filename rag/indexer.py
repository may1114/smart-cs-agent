"""
知识库索引构建脚本。
职责：
1. 加载PDF文档；
2.按语义边界分块；
3.用BEG中文embedding模型进行向量化
4.持久化到ChromeDB中
"""

import logging
from pathlib import Path

from llama_index.core import (
    Settings,
    StorageContext,
    VectorStoreIndex,
)
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.schema import BaseNode, Document
from llama_index.embeddings.openai import OpenAIEmbedding
from llama_index.vector_stores.chroma import ChromaVectorStore

from config.settings import settings

logger = logging.getLogger(__name__)
# 配置路径
# 知识库文档目录
KNOWLEDGE_BASE_DIR = Path(__file__).parent / "knowledge_base"
# ChromaDB 持久化目录（索引数据存在这里）
CHROME_DB_DIR = Path(__file__).parent / "chrome_db"
# ChromaDB 集合名称（表名）
CHROME_COLLECTION_NAME = "panasonic_ac_knowledge"

# 模型配置
EMBED_MODEL_NAME = "BAAI/bge-small-zh-v1.5"

CHUNK_SIZE = 512
CHUNK_OVERLAP = 64

import string


def is_garbage_text(text: str) -> bool:
    """检测文本是否包含大量乱码/非自然语言字符"""
    if not text.strip():
        return True

    # 统计正常字符（中英文、数字、标点）的比例
    valid_chars = set(string.printable + string.punctuation + "，。！？：；（）“”‘’、")
    normal_char_count = 0
    for char in text:
        # 如果是中文，或者英文/数字/常规标点，算作正常
        if "\u4e00" <= char <= "\u9fff" or char in valid_chars:
            normal_char_count += 1

    # 如果正常字符比例低于 70%，判定为乱码
    if (normal_char_count / len(text)) < 0.7:
        return True
    return False


def build_index():
    """
    构建知识库索引。
    """
    logger.info("=" * 60)
    logger.info("开始构建知识库索引...")
    logger.info("=" * 60)
    # 加载PDF文档
    if not KNOWLEDGE_BASE_DIR.exists():
        logger.error(f"知识库文档目录不存在：{KNOWLEDGE_BASE_DIR}")
        raise FileNotFoundError(f"知识库文档目录不存在：{KNOWLEDGE_BASE_DIR}")

    pdf_files = list(KNOWLEDGE_BASE_DIR.glob("*.pdf"))
    if not pdf_files:
        logger.error(f"知识库文档目录下没有PDF文档：{KNOWLEDGE_BASE_DIR}")
        raise FileNotFoundError(f"知识库文档目录下没有PDF文档：{KNOWLEDGE_BASE_DIR}")
    for file in pdf_files:
        logger.info(f"PDF文档：{file.name}")
    from rag.parsing.router import parse_document

    documents = []
    for pdf_path in pdf_files:
        logger.info(f"\n解析: {pdf_path.name}")

        # 调用动态路由解析
        parse_result = parse_document(pdf_path)
        # parse_result = parse_document(pdf_path, force_route="simple")

        if parse_result.error:
            logger.error(f"解析失败，跳过: {parse_result.error}")
            continue

        # 转为 Markdown 文本
        markdown_text = parse_result.to_markdown()

        # 包装为 LlamaIndex Document
        # 元数据保留路由决策信息，方便后续追溯
        doc = Document(
            text=markdown_text,
            metadata={
                "file_name": parse_result.file_name,
                "complexity": parse_result.complexity,
                "route_reason": parse_result.route_reason,
                "channel": parse_result.channel,
                "parse_time_ms": parse_result.parse_time_ms,
                "total_pages": parse_result.total_pages,
            },
        )
        documents.append(doc)

        logger.info(
            f"  路由: {parse_result.complexity} | "
            f"块数: {len(parse_result.blocks)} | "
            f"耗时: {parse_result.parse_time_ms}ms"
        )

    if not documents:
        raise RuntimeError("所有文档解析失败，无法构建索引")

    return _split_doc(documents)


def _split_doc(documents: list[Document]):
    # 设置全局embedding模型  qwen3.7-text-embedding  text-embedding-v4

    Settings.embed_model = OpenAIEmbedding(
        model_name="text-embedding-v4",
        api_key=settings.openai_api_key.get_secret_value(),
        api_base=settings.llm_base_url,
        embed_batch_size=10,
    )

    # Settings.embed_model = HuggingFaceEmbedding(
    #     model_name=EMBED_MODEL_NAME, max_length=CHUNK_SIZE
    # )
    logger.info(f"设置embedding模型完成，模型名称：{Settings.embed_model.model_name}")

    # 分块
    spliters = SentenceSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        include_metadata=True,
        paragraph_separator="\n\n",
        secondary_chunking_regex="[^,.;。？！]+[,.;。？！]?",
    )
    clean_nodes = []
    nodes = spliters.get_nodes_from_documents(documents)
    for node in nodes:
        if not is_garbage_text(node.get_content()):
            clean_nodes.append(node)
        else:
            logger.warning(f"过滤掉疑似乱码块: {node.get_content()[:50]}...")
    logger.info(f"分块完成，共{len(nodes)}个节点, 过滤后{len(clean_nodes)}个节点")
    logger.info("=" * 60)
    logger.info(f"节点总数: {len(clean_nodes)}")
    # _logger_nodes(nodes)
    logger.info("=" * 60)
    return _embedding_doc(clean_nodes)

    for i in [0, 1, 100, 500]:
        if i < len(nodes):
            content = nodes[i].get_content()
            logger.info(f"\n--- 节点 {i} ---")
            logger.info(f"类型: {type(content)}")
            logger.info(f"长度: {len(content)}")
            logger.info(f"前 100 字符: {content!r}")  # !r 显示原始转义
            # logger.info(f"前 100 字节: {content[:100].encode('utf-8', errors='replace')}")


def _embedding_doc(node_list: list[BaseNode]):
    # embedding 并持久化
    import chromadb

    chroma_client = chromadb.PersistentClient(CHROME_DB_DIR)
    chroma_collections = chroma_client.get_or_create_collection(
        CHROME_COLLECTION_NAME, metadata={"hnsw:space": "cosine"}
    )
    vetor_store = ChromaVectorStore(chroma_collection=chroma_collections)
    storage_context = StorageContext.from_defaults(vector_store=vetor_store)
    index = VectorStoreIndex(
        nodes=node_list, storage_context=storage_context, show_progress=True
    )
    logger.info("知识库索引构建完成")
    node_storage_dir = CHROME_DB_DIR / "nodes"
    node_storage_dir.mkdir(parents=True, exist_ok=True)
    index.storage_context.persist(persist_dir=str(node_storage_dir))
    logger.info(f"索引已持久化到: {CHROME_DB_DIR}")
    logger.info(f"知识库索引持久化完成，保存路径：{node_storage_dir}")
    logger.info("=" * 60)
    logger.info("索引构建完成")
    logger.info("=" * 60)
    return index


def clear_db():
    import chromadb

    client = chromadb.PersistentClient(CHROME_DB_DIR)
    try:
        # 直接删除整个集合（也就是清空所有向量数据）
        client.delete_collection(name=CHROME_COLLECTION_NAME)
        print("✅ 脏数据已全部清空！")
    except Exception as e:
        print(f"清空失败: {e}")


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )
    # clear_db()
    build_index()
