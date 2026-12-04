# smart-cs-agent

<div align="center">

[![lang-English-blue](https://img.shields.io/badge/lang-English-blue.svg)](./README.en.md)
[![lang-中文-red](https://img.shields.io/badge/lang-中文-red.svg)](./README.md)

</div>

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

## 🚀 4. 模拟操作视频

### 4.1 视频操作链接
视频链接在项目video文件夹下,视频里内容是用户问订单的问题(smart-cs-agent在后称为Agent)：
1. 用户提问，没给出订单号，agent会问用户要订单号，并挂起
![用户询问订单问题](images/ask_for_order.png)
2. 用户给出订单号DD002后，agent恢复，并调用mock ERP API查询订单信息，该订单付款后48小时没发货，按补偿规则补10元券，且不需要人工审核
![用户给出订单号DD002](images/order_DD002.png)
3. 用户再次询问订单DD001的信息，该订单已发货，但物流信息超过72小时未更新，按补偿规则需要补20元券，该金额需要人工审核，Agent调用ERP管理后台的API创建待审核的工单。
![用户询问订单DD001](images/order_DD001.png)
4. 到ERP管理后台，找到待审核的工单，审核批准后，ERP管理后台会调用 Agent approve接口，让agent恢复，并调用mock ERP API发券,同时通过前端的websocket连接通知AI助手，告知用户20券已发放。
![ERP后台批准](images/ERP_approve.png)
![AI助手收到agent提醒消息](images/approve_notify_AI_Front.png)

> *注：前端AI助手，只有在有需要等待人工审核的工单时，才会与smart-cs-agent建立socket链接，当AI助手收到信息后，会断开socket链接。*

### 4.2 提问RAG知识库
1. 原来RAG本应该是商品信息，用户可以咨询商品问题，但因模拟没有商品信息，我使用的是一段小说PDF，只有一章小说文字。
2. 读取PDF时，考虑到PDF的格式不同，有全文字的，有带表格的，有扫描的PDF文档，因此我做了一个路由，先用pymupdf读取PDF文档，然后根据文档格式，调用不同的PDF解析工具，解析PDF文档，得到文档的文字内容。如果只是简单的文字，直接用pymupdf读取，如果复杂，就用大模型来读取或才llamaParese来读取。
3. 用户提问“林薇的职业是什么？”
![RAG知识库](images/rag_ask.png)
![RAG知识库回复](images/RAG_reply.png)


## 🗺️ 5. 连调AI助手、Smart-cs-agent和mock ERP管理后台遇到的问题
(AI助手：使用react+next.js构建，Smart-cs-agent:使用fastapi+ langgraph构建，mock ERP管理后台：使用Django)
1. 原来的smart-cs-agent,由于没有引入独立的业务后台，我通过 Redis 配合后台轮询进程（Notifier），来实现待办事项的暂存和通知。但在实现Mock ERP管理后台，我将业务操作转移到ERP管理后台中，让 Agent 在遇到高风险中断时，主动调用 ERP 系统的 API 生成业务工单。这样，任务管理、状态持久化和人工通知完全交还给了已有的ERP业务系统，Redis 只专注做 LangGraph 的状态机缓存。这大大降低了 AI 系统的耦合度，真正实现了‘AI 作为业务调度中心’的微服务理念。现在smart-cs-agent只负责 AI 的推理、工具调用和断点状态（Checkpoint）的保存,ERP 接管了所有关于“订单”、“物流”以及“审批工单”的持久化存储和后台管理。
2. smart-cs-agent中删除notifyer.py中的逻辑后，需要调用ERP管理后台生成需要审核的工单，因此我在graph中增加了一个node，用于调用API生成工单，而不是加在原有的interrupt的节点里，因为恢复后，会从节点开头执行，如果调用API的代码写在这里，会再次生成待审核的工单。在新增加的调用API的节点中，生成工单成功后，会进入原来要中断的节点，如果失败，则直接回复。这里使用了Fail-fast（快速失败）机制。如果 HTTP 接口超时或报错，我绝对不允许 Agent 执行 interrupt 挂起，否则会导致系统死锁。当调用API失败后，系统会自动触发降级策略（Fallback），并生成标准化的安抚话术，引导用户转人工。这是为了体现 AI Agent 在商业落地时，安全与合规永远是第一位的。
4. 在实现 Human-in-the-loop（人工审批）的闭环时，当ERP管理后台审核了工单（选择已批准），会调用smart-cs-agent中的approve接口，让agent恢复，但是前端AI助手并不知道，为了保证实时性并降低服务器压力，我将其重构为 WebSocket 全双工通信。在前端AI助手页面中，当有需要人工审核的挂起时，前端会请求smart-cs-agent建立websocket连接，当Agent的approve接口被调用后，就会向AI助手发送消息，AI助手收到消息后，会将收到的信息发给用户。
5. 在接入 WebSocket 长连接时，我处理了两个核心的工程问题：
  a. 第一是前端刷新导致的僵尸连接。由于 React 生命周期的异步性，刷新瞬间旧连接可能还没完全关闭新连接就建立了。我在后端连接池中加了覆盖清理机制（Eviction），一旦检测到新连接，立即主动 close 掉旧连接。
  b. 第二是断网或代理超时导致的死连接。我在前端引入了 30秒的心跳机制（Heartbeat），配合后端的异常捕获，确保了连接池的健康，避免了内存泄漏。

## 🚀 6. 快速开始 (Quick Start)

### 6.1 环境准备
*   Python 3.10+
*   （可选）Redis：用于持久化 Agent 中断状态，未安装时可通过 Mock 测试核心流程。

### 6.2 安装依赖
```bash
# 1. 创建并激活虚拟环境
python -m venv .venv
source .venv/bin/activate  # Windows 使用 .venv\Scripts\activate

# 2. 安装生产与测试依赖
pip install -r requirements.txt
pip install -r requirements-test.txt


