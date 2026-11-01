# api/admin.py
"""
客服后台接口。

包含：
- GET  /admin/pending-approvals        查询待审批列表
- POST /admin/approve/{thread_id}      提交审批结果

鉴权：
生产环境必须加鉴权（JWT / Session / IP 白名单），
否则任何人拿到 thread_id 就能批准补偿。
"""

import logging

from fastapi import APIRouter, Depends, Header, HTTPException
from langgraph.types import Command

from api.chat import _get_graph
from api.schemas import (
    ApprovalDecision,
    ApprovalResponse,
    PendingApprovalItem,
    PendingApprovalListResponse,
)
from memory.checkpointer import (
    delete_pending_approval,
    list_pending_approvals,
    unregister_active_thread,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/admin", tags=["admin"])

ADMIN_SECRET_TOKEN = "your-super-secret-admin-token"


async def verify_admin(x_admin_token: str = Header(default=None)):
    """
    校验请求头中的 X-Admin-Token。
    如果不合法，直接抛出 401/403，阻断请求。
    """
    if not x_admin_token:
        # 401 Unauthorized：表示你没有提供身份凭证
        raise HTTPException(status_code=401, detail="缺少鉴权凭证 X-Admin-Token")

    if x_admin_token != ADMIN_SECRET_TOKEN:
        # 403 Forbidden：表示你提供了凭证，但没权限
        raise HTTPException(status_code=403, detail="鉴权失败，无权限操作")

    return True


# ============================================================
# 待审批列表
# ============================================================
@router.get("/pending-approvals", response_model=PendingApprovalListResponse)
async def list_pending():
    """
    查询所有待审批的补偿申请。

    客服后台轮询这个接口展示待办列表。
    """
    items = list_pending_approvals()

    pending_items = []
    for item in items:
        try:
            pending_items.append(
                PendingApprovalItem(
                    thread_id=item.get("thread_id", ""),
                    order_id=item.get("order_id", ""),
                    user_id=item.get("user_id"),
                    compensation=item.get("compensation", {}),
                    reason=item.get("reason", ""),
                    urgency=item.get("urgency", "medium"),
                )
            )
        except Exception as e:
            logger.warning(f"跳过格式错误的待办项: {e}")

    return PendingApprovalListResponse(
        pending=pending_items,
        count=len(pending_items),
    )


# ============================================================
# 提交审批结果
# ============================================================
@router.post("/approve/{thread_id}", response_model=ApprovalResponse)
async def approve(
    thread_id: str, decision: ApprovalDecision, is_admin: bool = Depends(verify_admin)
):
    """
    提交审批结果，恢复被中断的图。

    流程：
    1. 校验该 thread 是否真的处于等待审批状态
    2. 用 Command(resume=审批结果) 恢复图执行
    3. 图会继续走 issue_compensation 或 generate_reply
    4. 清理待办表

    参数:
        thread_id: 会话 ID（从待办列表里拿）
        decision: 审批决策（批准/拒绝 + 审批人 + 备注）
    """
    logger.info(
        f"收到审批结果: thread_id={thread_id}, "
        f"approved={decision.approved}, approver={decision.approver}"
    )

    graph = _get_graph()
    config = {"configurable": {"thread_id": thread_id}}

    # ---- Step 1: 校验该 thread 是否在等待审批 ----
    try:
        state = await graph.aget_state(config)
    except Exception:
        raise HTTPException(404, f"会话不存在: {thread_id}")

    if not state.next:
        raise HTTPException(400, "该会话不在等待审批状态")

    # 检查 interrupt 类型是否是补偿审批
    is_approval_interrupt = False
    try:
        for task in state.tasks:
            for intr in task.interrupts:
                payload = intr.value
                if (
                    isinstance(payload, dict)
                    and payload.get("type") == "compensation_approval"
                ):
                    is_approval_interrupt = True
                    break
    except Exception:
        pass

    if not is_approval_interrupt:
        raise HTTPException(400, "该会话的中断不是补偿审批类型")

    # ---- Step 2: 恢复执行 ----
    try:
        result = await graph.ainvoke(
            Command(
                resume={
                    "approved": decision.approved,
                    "approver": decision.approver,
                    "note": decision.note,
                }
            ),
            config=config,
        )
    except Exception as e:
        logger.error(f"恢复图执行失败: {e}", exc_info=True)
        raise HTTPException(500, f"审批处理失败: {e!s}")

    # ---- Step 3: 清理待办表和活跃会话 ----
    delete_pending_approval(thread_id)
    unregister_active_thread(thread_id)

    return ApprovalResponse(
        status="ok",
        final_answer=result.get("final_answer"),
        compensation_result=result.get("compensation_result"),
        message=f"审批{'通过' if decision.approved else '拒绝'}，已处理完成",
    )
