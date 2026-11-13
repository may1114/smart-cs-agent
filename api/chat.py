"""
用户对话接口。

核心逻辑：
1. 首次调用：生成 thread_id，调用 graph.ainvoke 执行完整流程
2. 多轮调用：检测 thread 是否处于 interrupt 状态
   - 是 → 用 Command(resume=...) 恢复执行
   - 否 → 正常调用 graph.ainvoke
3. 从 LangSmith 上下文提取 run_id，返回给前端用于反馈
"""

import logging
import uuid

from fastapi import APIRouter, HTTPException
from langgraph.types import Command
from langsmith.run_helpers import get_current_run_tree, traceable

from api.schemas import ChatRequest, ChatResponse
from core.graph import build_graph
from memory.checkpointer import get_checkpointer

logger = logging.getLogger(__name__)

router = APIRouter(tags=["chat"])

# ============================================================
# 全局图实例（单例）
# ============================================================
_graph = None


def _get_graph():
    """
    懒加载编译好的图实例。
    用 checkpointer 保证 interrupt 状态能跨请求持久化。
    """
    global _graph
    if _graph is None:
        checkpointer = get_checkpointer()

        _graph = build_graph().compile(checkpointer=checkpointer)
    return _graph


# ============================================================
# 内部执行函数（用 @traceable 包裹，方便拿 run_id）
# ============================================================
@traceable(name="chat_endpoint", run_type="chain")
async def _run_graph(
    message: str,
    thread_id: str,
    is_resume: bool,
) -> dict:
    """
    执行或恢复图。

    参数:
        message: 用户消息（首次调用是问题，恢复调用是补充信息）
        thread_id: 会话 ID
        is_resume: 是否是恢复调用（True 时用 Command(resume=...)）

    返回:
        图执行的最终 state
    """
    graph = _get_graph()
    config = {"configurable": {"thread_id": thread_id}}
    # 从当前 LangSmith trace 获取根 run_id
    run_tree = get_current_run_tree()
    root_run_id = str(run_tree.id) if run_tree else ""
    if is_resume:
        # 恢复被中断的图：用 Command(resume=...)
        result = await graph.ainvoke(
            Command(resume=message),
            config=config,
        )
    else:
        # 全新对话：传初始 state
        result = await graph.ainvoke(
            {
                "user_query": message,
                "messages": [],
                "thread_id": thread_id,
                "run_id": root_run_id,  # 传给后续节点，用于评估
            },
            config=config,
        )

    return result


def _get_interrupt_type(state) -> str | None:
    """
    从 LangGraph state 中提取中断类型。

    中断 payload 的结构约定：
    - ask_for_order:       {"type": "need_order_id", "question": "..."}
    - request_approval:    {"type": "compensation_approval", ...}
    """
    if not state.tasks:
        return None
    for task in state.tasks:
        for intr in task.interrupts:
            payload = intr.value
            if isinstance(payload, dict):
                return payload.get("type")
    return None


def _get_interrupt_question(state) -> str:
    """从中断 payload 中取出要展示给用户的追问文本。"""
    for task in state.tasks:
        for intr in task.interrupts:
            payload = intr.value
            if isinstance(payload, dict) and "question" in payload:
                return payload["question"]
    return "请补充相关信息。"


# ============================================================
# /chat 接口
# ============================================================
@router.post("/chat", response_model=ChatResponse)
async def chat_endpoint(req: ChatRequest):
    """
    用户对话接口。

    首次对话不传 thread_id，服务端生成并返回。
    后续多轮对话必须带相同的 thread_id。

    如果图处于 interrupt 状态（等待用户补充信息），
    会自动用 Command(resume=...) 恢复执行。
    """
    thread_id = req.thread_id or str(uuid.uuid4())
    logger.info(f"收到对话请求: thread_id={thread_id}, message={req.message[:50]}")

    graph = _get_graph()
    config = {"configurable": {"thread_id": thread_id}}
    # ---- Step 1: 检测当前状态 ----

    # ---- 判断是否是恢复调用 ----
    is_resume = False
    try:
        state = await graph.aget_state(config)
        # state.next 非空 → 图之前被 interrupt 中断，需要恢复
        if state.next and any(task.interrupts for task in state.tasks):
            is_resume = True
            logger.info(f"检测到中断状态，使用 Command(resume) 恢复: {state.next}")
    except Exception as e:
        # aget_state 对不存在的 thread 也可能抛异常，忽略，当作新对话处理
        logger.debug(f"获取 state 失败（可能是新对话）: {e}")

    # ---- 注册活跃会话（供 notifier 监听）----
    # await register_active_thread(thread_id)

    # ---- 执行图 ----
    try:
        result = await _run_graph(req.message, thread_id, is_resume)
    except Exception as e:
        logger.error(f"图执行失败: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"处理失败: {e!s}")

    # ---- 从 LangSmith 上下文获取 run_id ----
    run_tree = get_current_run_tree()
    run_id = str(run_tree.id) if run_tree else ""

    # ---- 判断图是否又进入了新的中断 ---
    # 如果是 interrupt，answer 用追问 payload 里的 question
    if result.get("__interrupt__"):
        # 提取中断的 payload
        interrupt_obj = result["__interrupt__"][0]
        payload = (
            interrupt_obj.value if hasattr(interrupt_obj, "value") else interrupt_obj
        )
        if isinstance(payload, dict):
            interrupt_type = payload.get("type")
            if interrupt_type == "need_order_id":
                question = payload.get("question", "请提供您的订单号。")
                wait_for = "user_input"
            elif interrupt_type == "compensation_approval":
                question = (
                    "您的补偿申请需要人工审核，系统已提交工单，请耐心等待客服处理。"
                )
                wait_for = "admin_approve"
            else:
                question = "系统正在处理中，请稍候。"
                wait_for = "other_error"
            return ChatResponse(
                answer=question,
                thread_id=thread_id,
                run_id=run_id,
                needs_human=False,
                interrupted=True,
                wait_for=wait_for,
            )

    return ChatResponse(
        answer=result.get("final_answer", "抱歉，我暂时无法处理您的问题。"),
        thread_id=thread_id,
        run_id=run_id,
        needs_human=result.get("needs_human", False),
        interrupted=False,
        wait_for="",
    )
