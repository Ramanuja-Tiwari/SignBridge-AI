
from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from app.api.websocket.connection_manager import manager

router = APIRouter()


@router.websocket("/ws/control-room/{operator_id}")
async def control_room_websocket(
    websocket: WebSocket,
    operator_id: str,
):
    connection_id = f"control_room:{operator_id}"

    await manager.connect(connection_id, websocket)

    try:
        await websocket.send_json({
            "type": "connection",
            "message": "Connected to control-room notifications",
            "operator_id": operator_id,
        })

        while True:
            # Keep the connection alive and detect disconnections.
            await websocket.receive_text()

    except WebSocketDisconnect:
        manager.disconnect(connection_id)
