import json

from rag.reranker import rerank_with_qwen3
from rag.retriever import retrieve


def evaluate_retrieval(test_file_path, top_k=5):
    with open(test_file_path, "r", encoding="utf-8") as f:
        test_cases = json.load(f)

    hits = 0
    reciprocal_ranks = []

    for case in test_cases:
        query = case["query"]
        keywords = case["expected_keywords"]

        print(f"\n评估问题: {query}")

        # 获取 Top-K 结果
        candidates = retrieve(query)
        print("=" * 60)
        print("----retrieve nodes----")
        for i, node in enumerate(candidates):
            print(f"第{i + 1}node content: {node.get_content()}, keywords:{keywords}")
        print("=" * 60)
        print("开始精排----")
        final_nodes = rerank_with_qwen3(query, candidates)[:top_k]
        print("=" * 60)
        print("---rerank nodes---")
        for i, node in enumerate(final_nodes):
            print(f"第{i + 1}node content: {node.get_content()}, keywords:{keywords}")
        print("=" * 60)
        # 拼接前 K 个节点的文本
        combined_text = " ".join([node.get_content() for node in final_nodes])

        # 检查命中了多少个关键词（只要命中 1 个就算这个块相关）
        hit_count = sum(1 for kw in keywords if kw in combined_text)

        if hit_count > 0:
            hits += 1
            # 找到第一个命中的位置，计算倒数排名
            rank = next(
                i
                for i, node in enumerate(final_nodes, 1)
                if any(kw in node.get_content() for kw in keywords)
            )
            reciprocal_ranks.append(1.0 / rank)
            print(f"✅ 命中! 命中词数: {hit_count}/{len(keywords)}，所在排名: {rank}")
        else:
            reciprocal_ranks.append(0.0)
            print(f"❌ 未命中。Top-1 内容: {final_nodes[0].get_content()[:100]}...")

    recall_at_k = hits / len(test_cases)
    mrr = sum(reciprocal_ranks) / len(test_cases)

    print(f"\n{'=' * 40}")
    print(f"总计测试数: {len(test_cases)}")
    print(f"Recall@{top_k}: {recall_at_k:.2%}")
    print(f"MRR@{top_k}: {mrr:.4f}")


if __name__ == "__main__":
    evaluate_retrieval("tests/evals/rag_test_set.json", top_k=5)
