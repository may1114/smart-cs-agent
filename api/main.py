# api/main.py
"""
FastAPI 主应用。

职责：
1. 组装所有路由（chat / feedback / admin）
2. 配置中间件（CORS、日志、异常处理）
3. 生命周期管理（启动/关闭时的资源清理）
4. 把 pydantic-settings 读到的配置写入 os.environ，
   让 LangSmith SDK 和 LangChain 能读取到
"""

import logging
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from langgraph.checkpoint.redis.aio import AsyncRedisSaver

from api.ws_manager import connect_websocket, disconnect_websocket
from config.settings import settings
from memory.checkpointer import get_checkpointer, get_redis_client

# ============================================================
# 关键：把配置写入 os.environ
# ============================================================
# LangSmith SDK 和 LangChain tracing 依赖 os.environ 中的
# LANGSMITH_* 变量。pydantic-settings 读 .env 后不会自动写回 os.environ，
# 所以必须在应用启动时手动同步。
os.environ["LANGSMITH_TRACING"] = str(settings.langsmith_tracing).lower()
os.environ["LANGSMITH_API_KEY"] = settings.langsmith_api_key
os.environ["LANGSMITH_PROJECT"] = settings.langsmith_project
os.environ["LANGSMITH_ENDPOINT"] = settings.langsmith_endpoint
os.environ["OPENAI_API_KEY"] = settings.openai_api_key.get_secret_value()

# 日志
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


# ============================================================
# 生命周期管理
# ============================================================
@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    应用生命周期钩子。
    启动时预热资源，关闭时清理。
    """
    logger.info("=" * 60)
    logger.info("客服 Agent 服务启动中...")
    logger.info(f"  LangSmith 项目: {settings.langsmith_project}")
    logger.info(f"  LLM 模型: {settings.llm_model}")
    logger.info(f"  Judge 模型: {settings.judge_model}")
    logger.info("=" * 60)

    # 预热：初始化 Redis 连接（避免首个请求慢）
    try:
        client = get_redis_client()
        await client.ping()
        logger.info("Redist client ping....")
        checkpointer = get_checkpointer()
        if isinstance(checkpointer, AsyncRedisSaver):
            await checkpointer.setup()

        logger.info("Redis 连接预热完成")
    except Exception as e:
        logger.error(f"Redis 连接失败: {e}")

    # 预热：编译图实例（首次编译有开销）
    try:
        from api.chat import _get_graph

        _get_graph()
        logger.info("Graph 编译完成")
    except Exception as e:
        logger.error(f"Graph 编译失败: {e}")

    logger.info("服务启动完成")

    yield  # ← 应用运行期间

    logger.info("服务正在关闭，清理资源...")
    # 关闭时的清理（如需要）
    try:
        from memory.checkpointer import get_redis_client

        # 关闭你自定义的 redis 连接池
        client = get_redis_client()
        if hasattr(client, "close"):
            await client.close()
            await client.wait_closed()
        logger.info("✅ Redis 连接池已关闭")
    except Exception as e:
        logger.error(f"关闭 Redis 出错: {e}")

    try:
        from memory.checkpointer import get_checkpointer

        checkpointer = get_checkpointer()
        # 关闭 LangGraph 的 AsyncRedisSaver 连接
        if hasattr(checkpointer, "_redis") and checkpointer._redis:
            await checkpointer._redis.close()
        logger.info("✅ LangGraph Checkpointer 已关闭")
    except Exception:
        pass


# ============================================================
# 创建应用
# ============================================================
app = FastAPI(
    title="智能客服 Agent API",
    description="基于 Agentic RAG 的智能客服系统",
    version="0.1.0",
    lifespan=lifespan,
)


# ============================================================
# CORS 中间件
# ============================================================
# 生产环境应把 allow_origins 改成具体的前端域名
app.add_middleware(
    CORSMiddleware,
    # 允许的源：本地开发用 localhost:3000
    allow_origins=["http://localhost:3000", "http://127.0.0.1:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============================================================
# 全局异常处理
# ============================================================
@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    """
    全局异常兜底。
    避免未捕获的异常把堆栈信息泄露给用户。
    """
    logger.error(f"未处理异常: {request.method} {request.url} - {exc}", exc_info=True)
    return JSONResponse(
        status_code=500,
        content={"detail": "服务内部错误，请稍后重试"},
    )


# ============================================================
# 挂载路由
# ============================================================
from api.admin import router as admin_router
from api.chat import router as chat_router
from api.feedback import feedback_app as feedback_router

app.include_router(chat_router)
app.include_router(feedback_router)
app.include_router(admin_router)


# ============================================================
# 健康检查
# ============================================================
@app.get("/health")
async def health():
    """健康检查接口，供 K8s liveness probe 使用。"""
    return {"status": "ok", "version": "0.1.0"}


@app.get("/ready")
async def ready():
    """
    就绪检查，供 K8s readiness probe 使用。
    检查关键依赖（Redis）是否可用。
    """

    try:
        await get_redis_client().ping()
        return {"status": "ready"}
    except Exception as e:
        return JSONResponse(
            status_code=503,
            content={"status": "not ready", "error": str(e)},
        )


@app.websocket("/ws/{thread_id}")
async def websocket_endpoint(websocket: WebSocket, thread_id: str):
    await connect_websocket(websocket, thread_id)
    try:
        # 保持连接不断开，直到客户端主动断开
        while True:
            msg = await websocket.receive_text()
            if msg == "ping":
                await websocket.send_json({"type": "tong"})
    except WebSocketDisconnect:
        # 客户端断开，清理连接
        disconnect_websocket(websocket, thread_id)
    except Exception as e:
        disconnect_websocket(websocket, thread_id)
        print(f"⚠️ 异常断开清理: {thread_id}, {e}")
