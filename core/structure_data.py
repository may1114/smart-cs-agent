from enum import Enum

from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

from config.settings import settings


class Intent(BaseModel):
    intent: str = Field(description="客户问题的意图")
    urgency: str = Field(description="客户问题的紧急程度")


class ExtractEntity(BaseModel):
    id: str | None


class Order(BaseModel):
    order_id: str = Field(description="订单ID")
    status: str = Field(description="订单状态")
    amount: float = Field(description="订单金额")


class IntentType(str, Enum):
    product = "product"
    order_inquiry = "order_inquiry"
    refund = "refund"
    logistics = "logistics"
    general = "general"


llm = ChatOpenAI(
    model=settings.llm_model,
    api_key=settings.openai_api_key,
    base_url=settings.llm_base_url,
    temperature=0,
)
classify_structure_llm = llm.with_structured_output(Intent)
extract_structure_llm = llm.with_structured_output(ExtractEntity)
