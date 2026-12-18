import asyncio
import logging

from fastapi import WebSocket


logger = logging.getLogger(__name__)
NOTIFY_TIMEOUT = 1.0


async def _notify(websocket: WebSocket, message: dict) -> None:
    try:
        await asyncio.wait_for(websocket.send_json(message), timeout=NOTIFY_TIMEOUT)
    except Exception:
        # Socket errors can contain private data. Log only the failure.
        logger.warning("WebSocket notification delivery failed")


class ConnectionManager:
    def __init__(self):
        self.active_connections: dict[str, WebSocket] = {}

    async def connect(
        self,
        connection_id: str,
        websocket: WebSocket,
    ):
        await websocket.accept()

        self.active_connections[connection_id] = websocket

        print(f"CONNECTED: {connection_id}")

    def disconnect(self, connection_id: str):
        self.active_connections.pop(connection_id, None)

        print(f"DISCONNECTED: {connection_id}")

    async def send_personal_message(
        self,
        message: dict,
        connection_id: str,
    ):
        websocket = self.active_connections.get(connection_id)

        if websocket:
            await websocket.send_json(message)

    async def send_to_session(
        self,
        message: dict,
        session_id: str,
        exclude_connection: str | None = None,
        *,
        best_effort: bool = False,
    ):
        prefix = f"session:{session_id}:"
        recipients = [
            websocket for connection_id, websocket in self.active_connections.items()
            if connection_id.startswith(prefix) and connection_id != exclude_connection
        ]
        if best_effort:
            await asyncio.gather(*(_notify(ws, message) for ws in recipients))
            return
        for websocket in recipients:
            await websocket.send_json(message)

    async def send_to_user(
        self,
        message: dict,
        session_id: str,
        user_id: str,
    ):
        connection_id = (
            f"session:{session_id}:user:{user_id}"
        )

        await self.send_personal_message(
            message,
            connection_id,
        )

    async def send_to_operator(
        self,
        message: dict,
        session_id: str,
        operator_id: str,
    ):
        connection_id = (
            f"session:{session_id}:operator:{operator_id}"
        )

        await self.send_personal_message(
            message,
            connection_id,
        )

    async def send_to_control_room(self, message: dict, *, best_effort: bool = False) -> None:
        recipients = [
            websocket
            for connection_id, websocket in self.active_connections.items()
            if connection_id.startswith("control_room:")
        ]
        if not best_effort:
            for websocket in recipients:
                await websocket.send_json(message)
            return

        await asyncio.gather(*(_notify(ws, message) for ws in recipients))


manager = ConnectionManager()
