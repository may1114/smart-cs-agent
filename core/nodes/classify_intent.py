from langchain_core.messages import HumanMessage, SystemMessage

from config.prompts import CLASSIFY_SYS_PROMPT
from core.state import AgentState
from core.structure_data import classify_structure_llm


def classify_intent(state: AgentState) -> dict:
    """
    根据用户输入，判断用户意图。
    返回意图类型和意图参数。
    """

    response = classify_structure_llm.invoke(
        [
            SystemMessage(content=CLASSIFY_SYS_PROMPT),
            HumanMessage(content=state["user_query"]),
        ]
    )

    return {
        "intent": response.intent,
        "urgency": response.urgency,
        "messages": [response],
        "order_id": None,
        "product_id": None,
        "user_id": None,
        "order_info": None,
        "logistics_info": None,
        "product_info": None,
        "context": None,
        "action": None,
        "compensation": None,
        "final_answer": None,
        "needs_human": False,
    }
