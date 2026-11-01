import asyncio
import os
from unittest.mock import patch

from langgraph.checkpoint.memory import MemorySaver
from langsmith import Client, evaluate

from config.settings import settings
from core.graph import build_graph
from core.structure_data import llm
from feedback.evaluators import (  # 用你之前写的裁判
    judge_answer_relevance,
    judge_context_sufficiency,
    judge_faithfulness,
)
from rag.reranker import rerank_with_qwen3
from rag.retriever import retrieve

os.environ.setdefault("LANGSMITH_API_KEY", settings.langsmith_api_key)
os.environ.setdefault("LANGSMITH_TRACING", str(settings.langsmith_tracing).lower())
os.environ.setdefault("LANGSMITH_PROJECT", settings.langsmith_project)
os.environ.setdefault("LANGSMITH_ENDPOINT", settings.langsmith_endpoint)
ls_client = Client(
    api_url=settings.langsmith_endpoint,
    api_key=settings.langsmith_api_key,
)


def rag_pipeline(inputs: dict) -> dict:
    """
    被评估的 Target 函数：完整执行 RAG 链路。
    返回：上下文 + 生成的答案
    """
    query = inputs["question"]

    # 1. 检索
    candidates = retrieve(query)
    nodes = rerank_with_qwen3(query, candidates)
    context_str = "\n".join([n.get_content() for n in nodes])

    # 2. 生成
    prompt = f"根据以下上下文回答问题：\n{context_str}\n\n问题：{query}"
    answer = llm.invoke(prompt).content

    return {"context": context_str, "answer": answer}


def agent_run(inputs: dict) -> dict:
    """
    LangSmith 的 Target 函数。
    接收 dataset 的 inputs，调用 LangGraph，返回 Agent 的最终输出。
    - 从 inputs 里取出 mock_order / mock_logistics（数据集里预置的假数据）
    - 用 patch 把真实工具替换成返回这些假数据的 Mock
    - LLM 和 RAG 保持真实调用，这样评估的是真实推理质量
    """
    user_query = inputs["user_query"]
    thread_id = inputs.get("thread_id", f"eval_{id(inputs)}")
    mock_order = inputs.get("mock_order")
    mock_logistics = inputs.get("mock_logistics")

    # 1. 为每次评估创建独立的图实例（使用内存 Checkpointer，避免污染 Redis）
    graph = build_graph().compile(checkpointer=MemorySaver())
    config = {"configurable": {"thread_id": thread_id}}

    # 2. 因为 evaluate() 默认同步调用，而 graph.ainvoke 是异步的，需要用 asyncio.run 包裹
    async def _run():
        with (
            patch("core.nodes.call_tools.order_query") as mock_o,
            patch("core.nodes.call_tools.logistics_query") as mock_l,
            patch("core.nodes.issue_compensation.issue_coupon") as mock_c,
        ):
            # 把数据集里的假数据喂给工具
            mock_o.invoke.return_value = (
                mock_order if mock_order else {"error": "无订单"}
            )
            mock_l.invoke.return_value = (
                mock_logistics if mock_logistics else {"error": "无物流"}
            )
            # 优惠券发放总是返回成功（避免评估被外部系统影响）
            mock_c.invoke.return_value = {
                "status": "issued",
                "coupon_id": "MOCK_COUPON",
            }
            result = await graph.ainvoke(
                {"user_query": user_query, "messages": []}, config=config
            )
            return result

    result = asyncio.run(_run())

    # 3. 返回评估需要的字段（确保与你的 Evaluator 对应）
    txt = ""
    if result.get("order_info"):
        txt += f"订单信息：{result.get('order_info')}"
    if result.get("context"):
        txt += f"\n\n上下文：{' '.join(result.get('context', []))}"
    return {
        "final_answer": result.get("final_answer", ""),
        "context": txt,
        "order_info": result.get("order_info", {}),
        "intent": result.get("intent", ""),
        "compensation": result.get("compensation"),
        "needs_approval": result.get("needs_approval", False),
    }


def evaluate_sufficiency(run, example):
    """评估检索到的上下文是否足够回答问题"""
    context = run.outputs.get("context", "")
    question = example.inputs.get("user_query", "")

    # 调用你写的 Judge 模型
    result = judge_context_sufficiency(question, context)
    return {"key": "context_sufficiency", "score": result["score"]}


def evaluate_faith(run, example):
    """评估检索到的上下文是否足够回答问题"""
    context = run.outputs.get("context", "")
    question = example.inputs.get("user_query", "")
    answer = run.outputs.get("final_answer", "")

    # 调用你写的 Judge 模型
    result = judge_faithfulness(question, context, answer)
    return {"key": "answer_faith", "score": result["score"]}


def evaluate_relevance(run, example):
    """评估检索到的上下文是否足够回答问题"""
    question = example.inputs.get("user_query", "")
    answer = run.outputs.get("final_answer", "")

    # 调用你写的 Judge 模型
    result = judge_answer_relevance(question, answer)
    return {"key": "answer_relevance", "score": result["score"]}


def evaluator_behavior_correct(run, example):
    """
    业务行为正确性（Code Evaluator，不用 LLM）：
    验证 Agent 是否触发了正确的行为。

    这是自定义评估器，通过对比 Agent 输出和数据集里的预期，判断是否符合预期。
    比如：
    - 物流停滞场景 → compensation 不为 None，needs_approval=True
    - 正常场景 → compensation 为 None
    """
    query = example.inputs["user_query"]
    mock_logistics = example.inputs.get("mock_logistics") or {}
    compensation = run.outputs.get("compensation")
    needs_approval = run.outputs.get("needs_approval", False)

    # 物流停滞场景
    if "物流" in query and mock_logistics.get("status") == "shipping":
        # 如果 Agent 判断要补偿，且要审批，算正确
        if compensation and needs_approval:
            return {"key": "behavior_correct", "score": 1.0}
        return {"key": "behavior_correct", "score": 0.0}

    # 纯知识库场景，不应该触发补偿
    if "林薇" in query or "职业" in query:
        if compensation is None:
            return {"key": "behavior_correct", "score": 1.0}
        return {"key": "behavior_correct", "score": 0.0}

    # 其他场景，中性分
    return {"key": "behavior_correct", "score": 0.5}


# 执行 LangSmith 评估
def run_evaluation():
    # 1. 加载测试数据集到 LangSmith
    dataset_name = "ac-rag-test-dataset"
    try:
        dataset = ls_client.read_dataset(dataset_name=dataset_name)
    except:
        dataset = ls_client.create_dataset(dataset_name)
        # 把前面的 JSON 里的问题导进去
        ls_client.create_examples(
            inputs=[
                {"question": "林晓宇电脑的密码是什么？"},
                {"question": "林薇使用什么工具挖掘晓宇社交媒体的隐秘小号信息？"},
                {"question": "“觉醒俱乐部” 是谁向林晓宇介绍的？"},
                {"question": "林薇前往废弃居民楼的时候，警方给出了什么劝告？"},
                {"question": "林晓宇和王聪计划的行动代号叫什么？"},
            ],
            dataset_id=dataset.id,
        )

    # 2. 运行评估
    results = evaluate(
        rag_pipeline,
        data=dataset_name,
        evaluators=[evaluate_sufficiency],
        experiment_prefix="rag-test-v1",
        # 限制跑几条，省钱
        max_concurrency=1,
    )
    for result in results:
        run = result["run"]
        eval_results = result["evaluation_results"]["results"]

        print("输入问题:", run.inputs.get("question"))
        print("系统输出:", run.outputs.get("answer"))

        for eval_res in eval_results:
            print(f"  指标: {eval_res.key}")
            print(f"  分数: {eval_res.score}")
            print(f"  说明: {eval_res.comment}")


def run_agent_evaluation():
    dataset_name = "cs_agent_test_dataset"
    # 2. 运行评估
    results = evaluate(
        agent_run,
        data=dataset_name,
        evaluators=[
            evaluate_sufficiency,
            evaluate_faith,
            evaluate_relevance,
            evaluator_behavior_correct,
        ],
        experiment_prefix="agent-eval-v1",
        # 限制跑几条，省钱
        max_concurrency=1,
    )
    for result in results:
        run = result["run"]
        eval_results = result["evaluation_results"]["results"]

        print("输入问题:", run.inputs.get("user_query"))
        print("系统输出:", run.outputs.get("final_answer"))

        for eval_res in eval_results:
            print(f"  指标: {eval_res.key}")
            print(f"  分数: {eval_res.score}")
            print(f"  说明: {eval_res.comment}")


if __name__ == "__main__":
    # 当直接运行该脚本时，触发评估流程
    run_agent_evaluation()
