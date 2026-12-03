# smart-cs-agent

<div align="center">

[![lang-中文-red](https://img.shields.io/badge/lang-中文-red.svg)](./README.md)
[![lang-English-blue](https://img.shields.io/badge/lang-English-blue.svg)](./README.en.md)

</div>

> **An Agentic RAG System with Asynchronous Workflows & Human-in-the-Loop**
> This project elevates traditional RAG from merely "retrieving documents" to "executing business logic". Built with LangGraph and LlamaIndex, it orchestrates a complex customer service agent capable of multi-step reasoning, dynamic tool calling, and asynchronous human approval interruption/resumption.

## 📌 1. Background & Core Pain Points
Traditional RAG systems are limited to simple FAQ retrieval. They cannot fetch real-time order status or proactively offer compensation when a user asks, "Why hasn't my order shipped?".
This project implements an **Agentic Workflow** that completes the full business loop: **Intent Recognition -> Entity Extraction -> Tool Calling -> Decision Making -> Knowledge Retrieval -> Response Generation**. It incorporates rigorous **Evaluation (Evals)** and **Fail-fast Fallback** mechanisms to ensure production-grade reliability.

## ✨ 2. Core Features & Engineering Highlights

*   **🏗️ Cascading Fallback RAG Pipeline (Cost-Efficient & Anti-Hallucination)**:
    *  Designed a tiered document parsing architecture to balance cost and quality.
    *  **Level 1**: Native extraction with a **Quality Gate** (filtering via character noise rate/length).
    *  **Level 2**: Page-level fallback to OCR with confidence scoring.
    *  **Level 3**: Selective VLM parsing only for <5% of "hard bone" pages.
    *  **Anti-Hallucination Guard**: Implemented post-VLM validation (regex entity matching, length constraints). Flagged for human review rather than polluting the vector DB, achieving 100% coverage with near-zero hallucination.
*   **🧠 Complex State Machine Orchestration (LangGraph)**: Abandoned linear chains in favor of a Graph-based structure. Supports dynamic routing based on user input (e.g., routing to a Tool Node for order queries, or a RAG Node for maintenance knowledge).
*   **⏸️ Human-in-the-Loop (HITL)**: Utilized LangGraph's `interrupt` and `Command(resume)` mechanisms to enable asynchronous interruption and resumption for **missing parameters** (e.g., missing order ID) and **high-risk financial approvals** (e.g., issuing >$10 compensation vouchers).
*   **🔍 Advanced RAG (LlamaIndex)**: Integrated **BM25 + Vector Hybrid Search**, combined with `qwen3-rerank` for secondary re-ranking, significantly improving recall and accuracy.
*   **📊 Observability & Evals (LangSmith)**: Integrated LangSmith for end-to-end tracing. Built a private golden dataset and utilized **LLM-as-Judge** to automatically evaluate Faithfulness, Answer Relevance, and Context Sufficiency.
*   **🛡️ Rigorous Testing Coverage**: Wrote Unit tests (Rule Engine), Integration tests (Graph Interrupt/Resume flow), and E2E tests (FastAPI Auth & Multi-turn sessions) using `pytest` + Mock. Core logic is strictly validated.

## 🗺️ 3. Architecture & Business Flow

### 1. Core Business Flow
The system automatically decomposes user queries to decide between "Direct Q&A" or "Business Query". Complex operations (like issuing large refunds) trigger an asynchronous human approval flow.

```mermaid
sequenceDiagram
    participant U as User
    participant A as FastAPI 
    participant G as LangGraph Engine
    participant API as External ERP API
    participant H as Admin Dashboard

    U->>A: "Why hasn't my order shipped?"
    A->>G: Trigger Agent Workflow
    G->>G: Intent Classification & Entity Extraction
    alt Missing Order ID
        G-->>U: Interrupt: Please provide Order ID
        U->>A: "Order ID is DD001"
        A->>G: Command(resume="DD001")
    end
    G->>API: Query Order/Logistics Status
    API-->>G: Return (Paid, Stagnant for 80 hours)
    G->>G: Trigger Business Rule (Needs $10 coupon)
    
    alt High-Risk Operation (e.g., >$10)
        G-->>G: Interrupt: Awaiting Human Approval
        G-->>H: Write to ERP DB (Webhook Notify)
        H->>G: /admin/approve (Manual Approval)
        G->>G: Command(resume={approved: true})
    end
    
    G-->>U: Generate Final Response
```
### 2. LangGraph Architecture
```mermaid
graph TD
    Start((Start)) --> Classify[Intent Classify]
    Classify --> Extract[Entity Extract]
    
    Extract --> Route1{Routing}
    Route1 -->|Need Order & No ID| AskOrder[Ask for Order]
    AskOrder -.->|Interrupt/Resume| Extract
    
    Route1 -->|Has ID| CallTools[Tool Calling]
    Route1 -->|Pure Q&A| Retrieve[RAG Retrieval]
    
    CallTools --> Retrieve
    Retrieve --> Decision[Decision Engine]
    
    Decision --> Route2{Compensation?}
    Route2 -->|No| Reply[Generate Reply]
    Route2 -->|Auto| Issue[Issue Coupon]
    Route2 -->|High-Risk| Approve[Human Approval]
    
    Approve -.->|Interrupt/Resume| Issue
    Issue --> Reply
    
    Reply --> Eval((Async LangSmith Eval))
    Reply --> End((End))

```
### 3. Evals & Benchmarks
Using **LangSmith**, this project established a complete automated evaluation and regression testing pipeline. The dataset covers Q&A, business queries, and multi-turn dialogues. Evaluated metrics:
*   **Faithfulness**:Is the answer strictly based on context? (No hallucinations)
*   **Answer Relevance**:Does it directly address the user's intent?
*   **Context Sufficiency**: Is the retrieved context enough to support the answer?

![LangSmith evaluation metrics](images/langsmith_eval.png)

**📝 Baseline Analysis & Optimization Roadmap**:
*   **Data Analysis**:Baseline `context_sufficiency` score is ~0.5, with latency around 20s.
*   **Bottleneck**:Fixed-length chunking (Chunk=512) truncates semantic meaning, and dirty data lowers sufficiency.
*   **Optimizations**:
    1. Removed dirty data and implemented **Semantic Chunking**.
    2. Integrated `BGE-Reranker` for secondary re-ranking.
    3. Optimized Prompts to reduce generation latency.

> *Note: Evals are integrated into the CI pipeline via `pytest -m eval`. Any PR that drops quality metrics is automatically blocked.*

## 🚀 4. Demo Video & RAG Interaction

### 4.1 视频操作链接
The video is located in the project's video folder. The content of the video features a user inquiring about order issues (hereinafter referred to as "Agent" for smart-cs-agent):
1. User asks about an order without providing an ID. Agent interrupts and asks for the ID.
![User inquires about order issues](images/ask_for_order.png)
2. User provides `DD002`. Agent resumes, calls Mock ERP API, finds a 48h delay, and issues an automatic $10 coupon.
![User provides odrder No. DD002](images/order_DD002.png)
3. User asks about `DD001`. Logistics stagnant for 72h. Agent triggers Mock ERP API to create a pending approval ticket for a $20 coupon.
![用户询问订单DD001](images/order_DD001.png)
4. Admin approves in ERP. ERP calls the Agent `/approve` webhook. The Agent resumes, issues the coupon, and pushes a WebSocket notification to the frontend AI assistant.
![ERP approve](images/ERP_approve.png)
![Front-end AI assistant got agent approved message](images/approve_notify_AI_Front.png)

> *Note: The front-end AI assistant establishes a socket connection with the smart-cs-agent only when there are tickets awaiting manual review. Upon receiving the information, the AI assistant disconnects the socket connection.*


## 🗺️ 5. Engineering Challenges & Solutions
(This section demonstrates deep microservice integration and architectural decoupling)
1. **Microservice Decoupling**: Initially, the Agent used Redis and a polling notifier for tasks. I refactored it to **delegate business state and persistence to the Mock ERP system**. The Agent only handles AI reasoning, tool calling, and Checkpoint saving. The ERP handles orders, logistics, and approval tickets. This achieves true "AI as a scheduling center" microservice philosophy.
2. **Fail-fast & Fallback (Deadlock Prevention)**: When calling the ERP API to generate an approval ticket, if the HTTP request times out, the Agent **must not** execute `interrupt` and suspend. Doing so causes a deadlock. I implemented a **Fail-fast** mechanism: if the API fails, it triggers a Fallback strategy, generates a standardized soothing message, and routes to a human agent. Safety and compliance come first in commercial AI.
3. **WebSocket Reliability & Eviction**:
    * **Zombie Connections**: Due to React's asynchronous lifecycle, refreshing the page might create a new connection before the old one closes. I implemented **Connection Pool Eviction**: the backend immediately kills the old connection if a new one is detected for the same user.

    * **Heartbeat**: Implemented a 30s heartbeat mechanism combined with backend exception capturing to clean up dead connections caused by network drops, preventing memory leaks.

## 🚀 6. Quick Start

### 6.1 Prerequisites
*   Python 3.10+
*   (Optional) Redis: For checkpoint persistence.

### 6.2 Installation
```bash
# 1. 1. Create and activate virtual environment
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt
pip install -r requirements-test.txt


