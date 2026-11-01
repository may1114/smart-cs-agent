import logging

from rag.reranker import rerank_with_qwen3
from rag.retriever import retrieve

logging.basicConfig(level=logging.INFO, format="%(message)s")
test_queries = [
    "林薇在分析 “心灵花园” 社区时，看到了哪些异常数据？",  # 实体+事件查询
    "林薇的职业是什么？",  # 动机查询
    "“觉醒俱乐部” 是谁向林晓宇介绍的？",  # 外貌描述（通常涉及大段文本）
    "林薇来到废弃待拆迁楼房，空气中能够闻到什么气味？",  # 跨段落的状态变化
]
for query in test_queries:
    print(f"\n{'=' * 50}")
    print(f"用户提问: {query}")
    print("=" * 50)

    # 1. 粗召回（混合检索）
    candidates = retrieve(query)
    for i, node in enumerate(candidates, 1):
        print(f"\n--- Top {i} (Score: {node.score:.4f}) ---")
        # 打印前 300 个字符，看看是不是你要的内容
        content = node.get_content().replace("\n", " ")
        print(f"内容预览: {content[:300]}...")
        print(f"来源文件: {node.metadata.get('file_name', '未知')}")

    print("=" * 60)
    print("开始精排")
    print("=" * 60)
    # 2. 精排（Reranker）
    final_nodes = rerank_with_qwen3(query, candidates)

    # 3. 打印精排后的前 3 条
    for i, node in enumerate(final_nodes, 1):
        print(f"\n--- Top {i} (Score: {node.score:.4f}) ---")
        # 打印前 300 个字符，看看是不是你要的内容
        content = node.get_content().replace("\n", " ")
        print(f"内容预览: {content[:300]}...")
        print(f"来源文件: {node.metadata.get('file_name', '未知')}")
