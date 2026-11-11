import ssl
from pathlib import Path

import chromadb
import redis

from config.settings import settings

CHROME_DB_DIR = Path(__file__).parent.parent / "rag" / "chrome_db"
# ChromaDB 集合名称（表名）
CHROME_COLLECTION_NAME = "panasonic_ac_knowledge"

client = chromadb.PersistentClient(CHROME_DB_DIR)
try:
    # 直接删除整个集合（也就是清空所有向量数据）
    client.delete_collection(name=CHROME_COLLECTION_NAME)
    print("✅ 脏数据已全部清空！")
except Exception as e:
    print(f"清空失败: {e}")

redis_url = settings.redis_url
if not redis_url.startswith("rediss://"):
    raise ValueError("Upstash 必须使用 rediss:// 加密连接")

# 使用连接池，并开启 socket 保活与健康检查
pool = redis.ConnectionPool.from_url(
    redis_url,
    socket_keepalive=True,  # 开启 TCP 保活，防止连接被路由中间件断开
    health_check_interval=30,  # 每 30 秒在空闲时自动 PING 一次，避免被 Upstash 判定为空闲
    decode_responses=True,
    ssl_cert_reqs=ssl.CERT_NONE,
)

client = redis.Redis(connection_pool=pool)

# 使用 pipeline 批量删除，减少网络往返次数，降低连接中断风险
deleted_count = 0
try:
    # scan_iter 默认每次只取少量 key，这里可以调大 count
    for key in client.scan_iter("checkpoint:*", count=100):
        client.delete(key)
        deleted_count += 1
    print(f"✅ 已成功清理 {deleted_count} 个 Checkpoint 数据")
except redis.ConnectionError as e:
    print(f"❌ 连接在清理过程中断开，已清理 {deleted_count} 个，请重试。错误信息: {e}")
