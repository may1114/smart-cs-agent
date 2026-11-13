"""
Redis Checkpointer 封装。

职责：
1. 提供 LangGraph 的 checkpointer 实例（用于 interrupt 状态持久化）
2. 提供 Redis 原生客户端（用于 notifier 写待办表）
3. 统一管理连接生命周期

"""

import logging
from functools import lru_cache

import fakeredis.aioredis
import redis.asyncio as aioredis
from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.redis.aio import AsyncRedisSaver

from config.settings import settings

logger = logging.getLogger(__name__)


# ============================================================
# Redis 原生客户端（供 notifier 等模块使用）
# ============================================================
@lru_cache(maxsize=1)
def get_redis_client() -> aioredis.Redis:
    """
    获取 Redis 原生客户端（单例）。

    用于：
    - notifier 写待办表
    - 缓存简单的键值数据
    - 分布式锁

    返回:
        redis.Redis 实例（decode_responses=True 让返回值是 str 而非 bytes）
    """
    logger.info(f"拿环境变量：{settings.use_fake_redis}")
    if settings.use_fake_redis:
        logger.info("fakeRedis======")
        client = fakeredis.aioredis.FakeRedis(decode_responses=True)
    else:
        client = aioredis.from_url(
            settings.redis_url,
            decode_responses=True,
            socket_timeout=5,
            socket_connect_timeout=5,
        )

    logger.info("Redis 连接成功")
    return client


# ============================================================
# 待办表操作（供 notifier 和 admin API 共用）
# ============================================================
# 待办表的 Redis key 前缀
PENDING_APPROVAL_PREFIX = "pending_approval:"
ACTIVE_THREADS_SET = "active_threads"


async def register_active_thread(thread_id: str) -> None:
    """
    注册一个活跃会话。

    notifier 通过遍历这个集合来发现需要监控的 thread。
    当 thread 进入 interrupt 状态时，notifier 会写入待办表并推送通知。

    参数:
        thread_id: 会话 ID
    """
    client = get_redis_client()
    await client.sadd(ACTIVE_THREADS_SET, thread_id)
    logger.debug(f"注册活跃会话: {thread_id}")


async def unregister_active_thread(thread_id: str) -> None:
    """注销会话（对话结束或审批完成后调用）。"""
    client = get_redis_client()
    await client.srem(ACTIVE_THREADS_SET, thread_id)
    await client.delete(f"{PENDING_APPROVAL_PREFIX}{thread_id}")
    logger.debug(f"注销活跃会话: {thread_id}")


async def list_active_threads() -> list[str] | None:
    """列出所有活跃会话。"""
    client = get_redis_client()
    results = await client.smembers(ACTIVE_THREADS_SET)
    if results:
        return [res.decode() if isinstance(res, bytes) else res for res in results]
    return None


async def write_pending_approval(
    thread_id: str,
    payload: dict,
    ttl_seconds: int = 86400,
) -> None:
    """
    写入待审批记录。

    参数:
        thread_id: 会话 ID
        payload: 待审批信息（订单号、补偿方案、原因等）
        ttl_seconds: 过期时间，默认 24 小时（与审批超时一致）
    """
    import json

    client = get_redis_client()
    key = f"{PENDING_APPROVAL_PREFIX}{thread_id}"
    await client.setex(key, ttl_seconds, json.dumps(payload, ensure_ascii=False))
    logger.info(f"写入待审批: thread_id={thread_id}")


async def read_pending_approval(thread_id: str) -> dict | None:
    """读取待审批记录。"""
    import json

    client = get_redis_client()
    key = f"{PENDING_APPROVAL_PREFIX}{thread_id}"
    data = await client.get(key)
    if data:
        return json.loads(data)
    return None


async def list_pending_approvals() -> list[dict]:
    """
    列出所有待审批记录。

    实现方式：用 scan_iter 而非 keys，避免阻塞 Redis。
    生产环境建议用专门的待办表（Postgres）或 Redis Stream。
    """
    import json

    client = get_redis_client()
    result = []
    async for key in client.scan_iter(match=f"{PENDING_APPROVAL_PREFIX}*"):
        data = await client.get(key)
        if data:
            item = json.loads(data)
            item["thread_id"] = key.replace(PENDING_APPROVAL_PREFIX, "")
            result.append(item)
    return result


async def delete_pending_approval(thread_id: str) -> None:
    """删除待审批记录（审批完成后调用）。"""
    client = get_redis_client()
    await client.delete(f"{PENDING_APPROVAL_PREFIX}{thread_id}")
    logger.debug(f"删除待审批: thread_id={thread_id}")


# ============================================================
# 清理函数（供测试使用）
# ============================================================
async def clear_all_checkpoints() -> None:
    """
    清空所有 Checkpoint 数据。
    仅供测试使用，生产环境禁止调用。
    """
    client = get_redis_client()
    async for key in client.scan_iter(match="checkpoint*"):
        await client.delete(key)
    client.delete(ACTIVE_THREADS_SET)
    async for key in client.scan_iter(match=f"{PENDING_APPROVAL_PREFIX}*"):
        await client.delete(key)
    logger.warning("已清空所有 Checkpoint 数据")


# ============================================================
# LangGraph Checkpointer（用于 interrupt 状态持久化）
# ============================================================
@lru_cache(maxsize=1)
def get_checkpointer():
    """
    获取 LangGraph 的 Redis Checkpointer（单例）。

    RedisSaver 是 LangGraph 官方提供的 Redis 持久化后端，
    支持 interrupt 状态的保存和恢复。

    返回:
        RedisSaver 实例
    """
    logger.info("初始化 Redis Checkpointer")
    if settings.use_fake_redis:
        return MemorySaver()
    else:
        return AsyncRedisSaver(settings.redis_url)
