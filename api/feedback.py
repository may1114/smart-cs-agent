from fastapi import APIRouter

from api.schemas import FeedbackRequest, FeedbackResponse
from feedback import submit_user_feedback

feedback_app = APIRouter(tags=["feedback"])


# class UserFeedback(BaseModel):
#     run_id: str = Field(..., description="LangSmith trace 的 run_id")
#     score: int = Field(..., ge=-1, le=1, description="1=赞, -1=踩, 0=中性")
#     comment: str = Field("", description="用户补充评论")
#     tags: list[str] = Field(default_factory=list, description="反馈标签")


@feedback_app.post("/feedback", response_model=FeedbackResponse)
async def submit(fb: FeedbackRequest):
    """接收用户反馈，写入 LangSmith。"""
    result = submit_user_feedback(
        run_id=fb.run_id,
        score=fb.score,
        comment=fb.comment,
        tags=fb.tags,
    )
    if result["status"] != "ok":
        return FeedbackResponse(
            status="error",
            message=result.get("message", "写入失败"),
        )
    return FeedbackResponse(status="ok", message="感谢您的反馈")
