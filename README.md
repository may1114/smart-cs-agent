# smart-cs-agent

#### 介绍
基于 LangGraph 与 LlamaIndex 构建的 Agentic RAG 智能客服系统。支持多工具路由、Human-in-the-Loop 人工审批中断恢复、混合检索重排及 LangSmith 全链路评估。
# 🤖 智能客服与技术支持 Agentic RAG 系统

> **工程化 Demo 演示项目**
> 本项目旨在解决传统 RAG 只能“查文档”而无法“办业务”的痛点，利用 LangGraph 编排具备多步推理、工具调用和人工审批中断恢复能力的智能客服 Agent。

## 📌 1. 项目背景与核心痛点
传统客服 RAG 系统通常只能进行简单的 FAQ 问答。当用户询问“我的订单为什么还没发货？”时，系统无法实时查询订单和物流状态，更无法主动给出补偿方案。本项目通过引入 **Agentic 工作流**，实现了从**意图识别 -> 实体提取 -> 工具调用 -> 决策判断 -> 知识检索 -> 生成回复**的完整业务闭环。

## ✨ 2. 核心技术亮点

*   **🧠 复杂状态机编排 (LangGraph)**：摒弃了线性的 Chain，采用图（Graph）结构编排 Agent。支持根据用户输入动态路由（如查订单走工具节点，查保养走 RAG 检索节点）。
*   **⏸️ 人机协同 (Human-in-the-Loop)**：基于 LangGraph 的 `interrupt` 和 `Command(resume)` 机制，实现了**缺参数追问**（如缺订单号）和**高风险财务审批**（如发放 20 元补偿券需人工审核）的异步中断与恢复。
*   **🔍 工程化 RAG (LlamaIndex)**：整合 BM25 与向量检索，结合 `qwen3-rerank` 进行二次精排，提升知识库的召回与准确率。
*   **📊 可观测性与质量评估 (LangSmith)**：接入 LangSmith 进行全链路 Trace 追踪；构建私有黄金测试集，采用 **LLM-as-Judge**（裁判模型）自动化评估忠实度、相关性及检索充分性。
*   **🛡️ 严谨的测试覆盖**：基于 `pytest` 编写了单元测试（规则引擎）、集成测试（Graph 中断/恢复流转）与 E2E 测试（FastAPI 接口鉴权与多轮会话），Mock 外部依赖，确保核心逻辑的健壮性。

## 🗺️ 3. 业务流图与架构图

### 1. 核心业务流转图 (Business Flow)
系统自动拆解用户问题，判断是走“直接问答”还是“业务查询”。当遇到复杂操作（如补发大额优惠券）时，自动拉起人工审批流。

```mermaid
sequenceDiagram
    participant U as 用户
    participant A as FastAPI 接口
    participant G as LangGraph 引擎
    participant API as 外部业务系统
    participant H as 客服后台

    U->>A: "订单为什么没发货？"
    A->>G: 触发 Agent 工作流
    G->>G: 意图分类(查订单) & 实体提取
    alt 缺少订单号
        G-->>U: 中断 (Interrupt): 请提供订单号
        U->>A: "订单号是DD001"
        A->>G: Command(resume="DD001") 恢复执行
    end
    G->>API: 查询订单/物流状态
    API-->>G: 返回(已付款, 停滞80小时)
    G->>G: 触发业务规则(需补偿20元券)
    
    alt 高风险操作 (>10元)
        G-->>G: 挂起 (Interrupt): 等待人工审批
        G-->>H: 写入 Redis 待办 (Webhook通知)
        H->>G: /admin/approve (人工批准)
        G->>G: Command(resume={approved: true}) 恢复
    end
    
    G-->>U: 生成最终回复 (告知补偿结果)
```
### 2. LangGraph 核心架构图 (Architecture)
```mermaid
graph TD
    Start((开始)) --> Classify[意图分类节点]
    Classify --> Extract[实体提取节点]
    
    Extract --> Route1{路由判断}
    Route1 -->|需查订单 & 无单号| AskOrder[追问节点]
    AskOrder -.->|Interrupt/Resume| Extract
    
    Route1 -->|有单号| CallTools[业务工具调用]
    Route1 -->|纯知识问答| Retrieve[知识库检索节点]
    
    CallTools --> Retrieve
    Retrieve --> Decision[决策规则引擎]
    
    Decision --> Route2{是否需要补偿?}
    Route2 -->|无需补偿| Reply[生成回复节点]
    Route2 -->|自动补偿| Issue[发券节点]
    Route2 -->|大额补偿需审批| Approve[人工审批节点]
    
    Approve -.->|Interrupt/Resume| Issue
    Issue --> Reply
    
    Reply --> Eval((异步触发 LangSmith 评估))
    Reply --> End((结束))

```
### 3. RAG 与 Agent 评估体系 (Evaluation)
借助 **LangSmith** 平台， 本项目搭建了完整的自动化评估与回归测试体系。测试集（Dataset）覆盖了常规问答、业务查询、多轮对话等多种场景，目前通过裁判大模型（LLM-as-Judge）主要评估以下指标：
*   **Faithfulness (忠实度)**：回答是否严格基于上下文，有无幻觉。
*   **Answer Relevance (相关性)**：回答是否正面回应用户的诉求，回答与问题的相关性。
*   **Context Sufficiency (检索充分性)**：召回的文档是否足以支撑回答。

![LangSmith 评估指标](images/langsmith_eval.png)

**📝 当前基线实验分析与优化路线**：
*   **数据分析**：从 LangSmith 实验看板可见，当前基线版本的 `context_sufficiency` 得分约为 0.5，且延迟（Latency）集中在 20s 左右。
*   **痛点定位**：通过追踪单条 Trace 发现，部分长文本切分过碎（Chunk=512），且还有脏数据，导致核心语义被截断，拉低了充分性得分。
*   **后续优化**：
    1. 清除脏数据，并引入语义切分（Semantic Chunking）替代固定长度切分。
    2. 评估并接入 BGE-Reranker 进行二次精排。
    3. 优化 Prompt 以降低生成延迟。

> *注：评估与回归测试已通过 `pytest -m eval` 固化在 CI 流程中，每次修改 Prompt 或检索策略，均会自动触发 LangSmith 跑分，阻断指标下降的合并请求。*

## 🚀 4. 快速开始 (Quick Start)

### 4.1 环境准备
*   Python 3.10+
*   （可选）Redis：用于持久化 Agent 中断状态，未安装时可通过 Mock 测试核心流程。

### 4.2 安装依赖
```bash
# 1. 创建并激活虚拟环境
python -m venv .venv
source .venv/bin/activate  # Windows 使用 .venv\Scripts\activate

# 2. 安装生产与测试依赖
pip install -r requirements.txt
pip install -r requirements-test.txt

## 5. 模拟操作视频
<video src="https://gitee.com/may-11th-a-day-to-remember/smart-cs-agent/blob/main/video/%E6%A8%A1%E6%8B%9F%E7%A4%BA%E4%BE%8B.mp4"></video>


