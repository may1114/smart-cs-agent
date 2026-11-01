"""
Redis Checkpointer 封装。

职责：
1. 提供 LangGraph 的 checkpointer 实例（用于 interrupt 状态持久化）
2. 提供 Redis 原生客户端（用于 notifier 写待办表）
3. 统一管理连接生命周期

为什么用 Redis 而不是内存 Checkpointer？
- interrupt 可能跨越用户多次请求，间隔几分钟到几小时
- 内存 Checkpointer 进程重启就丢失
- Redis 提供持久化、TTL、多实例共享

为什么不用 Postgres？
- Redis 写入延迟更低（微秒级 vs 毫秒级）
- 客服场景对状态一致性要求不高（丢失后重开对话即可）
- Redis 天然支持 TTL，可以给 interrupt 状态设置过期时间
"""

import logging
from functools import lru_cache

import redis
from langgraph.checkpoint.redis import RedisSaver

from config.settings import settings

logger = logging.getLogger(__name__)


# ============================================================
# Redis 原生客户端（供 notifier 等模块使用）
# ============================================================
@lru_cache(maxsize=1)
def get_redis_client() -> redis.Redis:
    """
    获取 Redis 原生客户端（单例）。

    用于：
    - notifier 写待办表
    - 缓存简单的键值数据
    - 分布式锁

    返回:
        redis.Redis 实例（decode_responses=True 让返回值是 str 而非 bytes）
    """
    logger.info(f"连接 Redis: {settings.redis_url}")
    client = redis.from_url(
        url=settings.redis_url,
        decode_responses=True,  # 连接池配置
        socket_timeout=5,
        socket_connect_timeout=5,
        health_check_interval=30,
    )
    client.ping()
    logger.info("Redis 连接成功")
    return client


# ============================================================
# 待办表操作（供 notifier 和 admin API 共用）
# ============================================================
# 待办表的 Redis key 前缀
PENDING_APPROVAL_PREFIX = "pending_approval:"
ACTIVE_THREADS_SET = "active_threads"


def register_active_thread(thread_id: str) -> None:
    """
    注册一个活跃会话。

    notifier 通过遍历这个集合来发现需要监控的 thread。
    当 thread 进入 interrupt 状态时，notifier 会写入待办表并推送通知。

    参数:
        thread_id: 会话 ID
    """
    client = get_redis_client()
    client.sadd(ACTIVE_THREADS_SET, thread_id)
    logger.debug(f"注册活跃会话: {thread_id}")


def unregister_active_thread(thread_id: str) -> None:
    """注销会话（对话结束或审批完成后调用）。"""
    client = get_redis_client()
    client.srem(ACTIVE_THREADS_SET, thread_id)
    client.delete(f"{PENDING_APPROVAL_PREFIX}{thread_id}")
    logger.debug(f"注销活跃会话: {thread_id}")


def list_active_threads() -> list[str] | None:
    """列出所有活跃会话。"""
    client = get_redis_client()
    results = client.smembers(ACTIVE_THREADS_SET)
    if results:
        return [res.decode() if isinstance(res, bytes) else res for res in results]
    return None


def write_pending_approval(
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
    client.setex(key, ttl_seconds, json.dumps(payload, ensure_ascii=False))
    logger.info(f"写入待审批: thread_id={thread_id}")


def read_pending_approval(thread_id: str) -> dict | None:
    """读取待审批记录。"""
    import json

    client = get_redis_client()
    key = f"{PENDING_APPROVAL_PREFIX}{thread_id}"
    data = client.get(key)
    if data:
        return json.loads(data)
    return None


def list_pending_approvals() -> list[dict]:
    """
    列出所有待审批记录。

    实现方式：用 scan_iter 而非 keys，避免阻塞 Redis。
    生产环境建议用专门的待办表（Postgres）或 Redis Stream。
    """
    import json

    client = get_redis_client()
    result = []
    for key in client.scan_iter(match=f"{PENDING_APPROVAL_PREFIX}*"):
        data = client.get(key)
        if data:
            item = json.loads(data)
            item["thread_id"] = key.replace(PENDING_APPROVAL_PREFIX, "")
            result.append(item)
    return result


def delete_pending_approval(thread_id: str) -> None:
    """删除待审批记录（审批完成后调用）。"""
    client = get_redis_client()
    client.delete(f"{PENDING_APPROVAL_PREFIX}{thread_id}")
    logger.debug(f"删除待审批: thread_id={thread_id}")


# ============================================================
# 清理函数（供测试使用）
# ============================================================
def clear_all_checkpoints() -> None:
    """
    清空所有 Checkpoint 数据。
    仅供测试使用，生产环境禁止调用。
    """
    client = get_redis_client()
    for key in client.scan_iter(match="checkpoint*"):
        client.delete(key)
    client.delete(ACTIVE_THREADS_SET)
    for key in client.scan_iter(match=f"{PENDING_APPROVAL_PREFIX}*"):
        client.delete(key)
    logger.warning("已清空所有 Checkpoint 数据")


# ============================================================
# LangGraph Checkpointer（用于 interrupt 状态持久化）
# ============================================================
@lru_cache(maxsize=1)
def get_checkpointer() -> RedisSaver:
    """
    获取 LangGraph 的 Redis Checkpointer（单例）。

    RedisSaver 是 LangGraph 官方提供的 Redis 持久化后端，
    支持 interrupt 状态的保存和恢复。

    返回:
        RedisSaver 实例
    """
    logger.info("初始化 Redis Checkpointer")
    checkpointer = RedisSaver(settings.redis_url)
    # 初始化 Redis 中的索引结构（LangGraph 需要建一些索引）
    # 首次运行时执行，之后是幂等的

    logger.info("Checkpointer 初始化完成")
    return checkpointer
