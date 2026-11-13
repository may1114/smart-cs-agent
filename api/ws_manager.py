from fastapi import WebSocket

active_websockets: dict[str, WebSocket] = {}


async def connect_websocket(websocket: WebSocket, thread_id: str):
    await websocket.accept()
    if thread_id in active_websockets:
        old_ws = active_websockets[thread_id]
        try:
            await old_ws.close(code=1000, reason="新的连接已建立")
            print("关掉旧的长链接")
        except Exception as e:
            print(f"关掉旧的长链接失败: {e}")

    active_websockets[thread_id] = websocket


def disconnect_websocket(websocket: WebSocket, thread_id: str):
    if thread_id in active_websockets and active_websockets[thread_id] == websocket:
        active_websockets.pop(thread_id, None)


async def send_to_client(thread_id: str, message: dict):
    """向特定用户推送消息"""
    if thread_id in active_websockets:
        ws = active_websockets[thread_id]
        await ws.send_json(message)
