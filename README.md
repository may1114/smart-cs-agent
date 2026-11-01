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
*   **⏸️ 人机协同 (Human-in-the-Loop)**：基于 LangGraph 的 `interrupt` 和 Checkpointer 机制，实现了**缺参数追问**（如缺订单号）和**高风险操作审批**（如发放 20 元补偿券需人工审核）的异步中断与恢复。
*   **🔍 工程化 RAG (LlamaIndex)**：采用 `Chroma` + `BM25` 的混合检索策略，结合 `qwen3-rerank` 进行二次精排，提升知识库的召回与准确率。
*   **📊 可观测性与质量评估 (LangSmith)**：接入 LangSmith 进行全链路 Trace 追踪；构建私有黄金测试集，采用 **LLM-as-Judge**（裁判模型）自动化评估忠实度、相关性及检索充分性。
*   **🛡️ 严谨的测试覆盖**：基于 `pytest` 编写了单元测试（规则引擎）、集成测试（Graph 中断/恢复流转）与 E2E 测试（FastAPI 接口鉴权与多轮会话），Mock 外部依赖，确保核心逻辑的健壮性。

## 🗺️ 3. 系统架构

```mermaid
graph TD
    User((用户)) --> |HTTP| API[FastAPI 接口层]
    API --> |身份校验 & 状态恢复| Graph[LangGraph 状态机]
    
    subgraph Agent 工作流
        Graph --> Intent[意图分类]
        Intent --> Extract[实体提取]
        Extract --> |无订单号，但意图与订单相关| AskOrder[追问中断]，｜若与订单无关｜RAG[知识检索]
        Extract --> |有订单号| CallTools[工具调用]
        AskOrder --> |Command Resume| CallTools
        
        CallTools --> |订单/物流 API| 
        RAG --> Decision[决策引擎]
        
        Decision --> |触发生效| Compensate[发放补偿]
        Decision --> |需人工审核| Approval[审批中断]
        Approval --> |Command Resume| Compensate
        Reject  --> Reply
        
        Compensate --> Issue Compensate
        Decision --> |无需补偿| Reply
    end
    
    Graph -.-> |全链路 Trace & 评估| LangSmith[LangSmith]
    Graph -.-> |状态持久化| Checkpointer[(内存/Redis)]
    API --> |异步监听| Notifier[通知服务]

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


