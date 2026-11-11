"""
中断事件监听器（独立进程）。

职责：
1. 轮询所有活跃会话，检测新进入 interrupt 状态的图
2. 将中断信息写入 Redis 待办表
3. 推送通知给客服（企业微信/钉钉/邮件）

为什么必须独立进程？
- 轮询所有活跃会话是有状态操作，和 API 的无状态设计冲突
- 轮询有延迟，如果放在 API 里会影响请求响应时间
- 独立进程可以设置自己的重启策略（挂了不影响主服务）

运行方式：
    python -m memory.notifier

生产部署：
    作为独立的 K8s Deployment 或 systemd service 运行。
    可以水平扩展，多个实例通过 Redis 锁避免重复处理。
"""

import asyncio
import logging
import signal
import time

from langgraph.checkpoint.redis.aio import AsyncRedisSaver

from memory.checkpointer import (
    list_active_threads,
    unregister_active_thread,
    write_pending_approval,
)

logger = logging.getLogger(__name__)


# ============================================================
# 通知渠道（示例：企业微信机器人）
# ============================================================
def send_wecom_notification(payload: dict) -> bool:
    """
    推送通知到企业微信机器人。

    生产环境建议把这里改成你实际的 IM 通道：
    - 企业微信：webhook 推送 markdown
    - 钉钉：机器人 webhook
    - 邮件：SMTP
    - 短信：第三方服务 API

    参数:
        payload: 待审批信息

    返回:
        True 推送成功，False 失败
    """
    # 这里先实现一个打印版本，实际接入时替换
    order_id = payload.get("order_id", "unknown")
    compensation = payload.get("compensation", {})
    reason = payload.get("reason", "")
    message = (
        f"【待审批】\n"
        f"订单号: {order_id}\n"
        f"补偿方案: {compensation.get('desc', '未知')}\n"
        f"触发原因: {reason}\n"
        f"请登录客服后台处理。"
    )
    # 实际接入示例（注释掉，需要时启用）：
    # import httpx
    # webhook_url = settings.wecom_webhook_url
    # httpx.post(webhook_url, json={
    #     "msgtype": "text",
    #     "text": {"content": message}
    # })

    logger.info(f"[通知] {message}")
    return True


# ============================================================
# 轮询器主类
# ============================================================
class InterruptNotifier:
    """
    中断事件监听器。

    使用方式：
        notifier = InterruptNotifier()
        notifier.start()   # 阻塞运行，收到 SIGINT/SIGTERM 时优雅退出
    """

    def __init__(self, poll_interval: float = 2.0):
        """
        参数:
            poll_interval: 轮询间隔（秒）。2 秒是延迟和负载的平衡点。
        """
        self.poll_interval = poll_interval
        self.running = False
        # 已处理过的 thread_id 集合，避免重复推送
        self._seen_threads: set[str] = set()
        # LangGraph 的 checkpointer（用于读取图状态）
        self._checkpointer: AsyncRedisSaver | None = None

    def _init_checkpointer(self):
        """初始化 Checkpointer（延迟加载）。"""
        from memory.checkpointer import get_checkpointer

        self._checkpointer = get_checkpointer()

    async def _check_thread_interrupts(self, thread_id: str) -> None:
        """
        检查单个会话是否有新的 interrupt。

        从 Checkpointer 读取该 thread 的最新状态：
        - 如果 state.next 非空 → 有未完成的节点（可能是 interrupt）
        - 遍历 interrupts，找到审批类型的，写入待办表

        参数:
            thread_id: 会话 ID
        """
        try:
            config = {"configurable": {"thread_id": thread_id}}
            if isinstance(self._checkpointer, AsyncRedisSaver):
                state = await self._checkpointer.aget_tuple(config)
                if state is None:
                    # thread 已不存在（被清理），从活跃列表移除
                    await unregister_active_thread(thread_id)
                    return
                # state.next 是接下来要执行的节点列表
                # 非空表示图处于"暂停"状态（通常是 interrupt）
                if not state and state.next:
                    return
                # 遍历所有 pending task 的 interrupt
                pending_tasks = getattr(state, "pending_writes", []) or []
                for task in pending_tasks:
                    # task 可能是 tuple 或对象，兼容不同版本
                    interrupts = getattr(task, "interrupts", []) or []
                    for intr in interrupts:
                        payload = intr.value if hasattr(intr, "value") else intr
                        if not isinstance(payload, dict):
                            continue
                        # 只处理补偿审批类型的中断
                        if payload.get("type") != "compensation_approval":
                            continue
                        # 生成待办记录
                        pending_data = {
                            "order_id": payload.get("order_id"),
                            "user_id": payload.get("user_id"),
                            "compensation": payload.get("compensation", {}),
                            "reason": payload.get("reason", ""),
                            "created_at": time.time(),
                        }

                        # 写入待办表
                        await write_pending_approval(thread_id, pending_data)

                        # 推送通知
                        send_wecom_notification(pending_data)

                        # 标记已处理，避免重复推送
                        self._seen_threads.add(thread_id)

        except Exception as e:
            logger.exception(f"检查会话 {thread_id} 时出错: {e}")

    async def _poll_once(self) -> None:
        """
        单次轮询：检查所有活跃会话。
        """
        threads = await list_active_threads()
        if threads is not None:
            for thread_id in threads:
                # 已处理过且仍在 interrupt 状态，跳过
                # 注意：审批完成后要 unregister，否则会一直跳过
                if thread_id in self._seen_threads:
                    continue

                await self._check_thread_interrupts(thread_id)

    def start(self) -> None:
        """
        启动轮询循环（阻塞）。
        收到 SIGINT/SIGTERM 时优雅退出。
        """
        self.running = True
        logger.info(f"Notifier 启动，轮询间隔 {self.poll_interval}s")
        # 注册信号处理
        signal.signal(signal.SIGINT, self._handle_signal)
        signal.signal(signal.SIGTERM, self._handle_signal)
        self._init_checkpointer()
        while self.running:
            try:
                asyncio.run(self._poll_once())
            except Exception as e:
                logger.error(f"轮询异常: {e}", exc_info=True)

            time.sleep(self.poll_interval)

        logger.info("Notifier 已停止")

    def _handle_signal(self, signum, frame):
        """信号处理：优雅退出。"""
        logger.info(f"收到信号 {signum}，准备停止...")
        self.running = False

    def stop(self) -> None:
        """停止轮询。"""
        self.running = False


# ============================================================
# 入口
# ============================================================
def main():
    """独立进程入口。"""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    notifier = InterruptNotifier(poll_interval=2.0)
    notifier.start()


if __name__ == "__main__":
    main()
