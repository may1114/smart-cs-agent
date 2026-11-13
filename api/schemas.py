# api/schemas.py
"""
API 层的请求/响应模型。

所有出入参都在这里定义，好处：
1. FastAPI 自动做参数校验，非法请求在入口就被拦下
2. OpenAPI 文档自动生成
3. IDE 里有类型提示
"""

from datetime import datetime

from pydantic import BaseModel, Field


# ============================================================
# 用户对话接口
# ============================================================
class ChatRequest(BaseModel):
    """POST /chat 请求体。"""

    message: str = Field(
        ...,
        min_length=1,
        max_length=2000,
        description="用户消息，1-2000 字符",
    )
    thread_id: str | None = Field(
        None,
        description="会话 ID。首次调用可不传，服务端会生成一个返回给你。"
        "后续多轮对话必须传相同的 thread_id 才能延续上下文。",
    )


class ChatResponse(BaseModel):
    """POST /chat 响应体。"""

    answer: str = Field(..., description="Agent 的回复文本")
    thread_id: str = Field(..., description="会话 ID，前端需保存")
    run_id: str = Field(
        "",
        description="LangSmith trace 的 run_id，前端提交反馈时需要带上",
    )
    needs_human: bool = Field(
        False,
        description="是否已转人工。前端可以据此展示‘客服已介入’提示",
    )
    interrupted: bool = Field(
        False,
        description="是否被中断（等待用户补充信息或等待审批）。"
        "为 True 时 answer 里是追问内容。",
    )
    wait_for: str = Field(
        ..., description="中断，是需要用户还是管理员审核恢复，或是别的问题"
    )


# ============================================================
# 用户反馈接口
# ============================================================
class FeedbackRequest(BaseModel):
    """POST /feedback 请求体。"""

    run_id: str = Field(..., description="LangSmith trace 的 run_id")
    score: int = Field(
        ...,
        ge=-1,
        le=1,
        description="1=赞, -1=踩, 0=中性",
    )
    comment: str = Field("", max_length=500, description="用户补充评论")
    tags: list[str] = Field(
        default_factory=list,
        description="反馈标签，如 ['slow_response', 'unhelpful']",
    )


class FeedbackResponse(BaseModel):
    """POST /feedback 响应体。"""

    status: str = Field(..., description="ok 或 error")
    message: str = Field("", description="附加信息")


# ============================================================
# 客服后台接口
# ============================================================
class PendingApprovalItem(BaseModel):
    """待审批项。"""

    thread_id: str
    order_id: str
    user_id: str | None = None
    compensation: dict = Field(..., description="补偿方案")
    reason: str = Field("", description="触发补偿的原因")
    created_at: datetime | None = None
    urgency: str = Field("medium", description="紧急程度")


class PendingApprovalListResponse(BaseModel):
    """GET /admin/pending-approvals 响应体。"""

    pending: list[PendingApprovalItem]
    count: int


class ApprovalDecision(BaseModel):
    """POST /admin/approve/{thread_id} 请求体。"""

    approved: bool = Field(..., description="是否批准")
    approver: str = Field(..., min_length=1, description="审批人标识（工号/姓名）")
    note: str = Field("", max_length=500, description="审批备注")


class ApprovalResponse(BaseModel):
    """POST /admin/approve/{thread_id} 响应体。"""

    status: str
    final_answer: str | None = None
    compensation_result: dict | None = None
    message: str = ""


# ============================================================
# 健康检查
# ============================================================
class HealthResponse(BaseModel):
    status: str
    version: str = "0.1.0"
    timestamp: datetime = Field(default_factory=datetime.now)
