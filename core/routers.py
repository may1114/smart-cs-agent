# ============================================================
# 条件路由函数
# ============================================================


def should_retrieve_knowledge(state: dict) -> str:
    """判断是否需要知识库检索"""
    # 几乎所有意图都可能有知识库需求
    return "retrieve_knowledge"


def needs_human_handoff(state: dict) -> str:
    """判断是否需要转人工"""
    if state.get("needs_human"):
        return "escalate"
    return "generate_reply"


def route_after_extract(state):
    intent = state.get("intent")
    order_id = state.get("order_id")
    # 需要订单的意图
    if intent in ("order_inquiry", "logistics", "refund"):
        if not order_id:
            return "ask_for_order"
        else:
            return "call_tools"
    return "retrieve_knowledge"


def route_after_ask(state):
    order_id = state.get("order_id")
    if not order_id:
        return "ask_for_order"
    else:
        return "call_tools"


def route_after_approval(state: dict) -> str:
    """审批之后的路由"""
    if state.get("compensation"):
        return "issue_compensation"
    return "generate_reply"


def route_after_create_approval(state: dict) -> str:
    """创建工单之后的路由"""
    if state.get("compensation"):
        return "request_approval"
    return "generate_reply"


def route_after_decision(state: dict) -> str:
    """
    make_decision 之后的路由：
    - needs_human=True → 转人工坐席（创建工单）
    - needs_approval=True → request_approval（中断等待审批）
    - 有补偿且自动审批 → issue_compensation（直接发放）
    - 无补偿 → generate_reply
    """
    if state.get("needs_human"):
        return "escalate"
    if state.get("needs_approval"):
        return "create_approval_ticket"
    if state.get("compensation"):
        return "issue_compensation"
    return "generate_reply"


def route_after_issue_compensation(state: dict) -> str:
    """
    issue_compensation之后的路由：
    need_human → 转人工坐席（创建工单）
    发放成功 → END
    """
    if state.get("needs_human"):
        return "escalate"
    return "end"
