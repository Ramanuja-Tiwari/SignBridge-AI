from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from app.api.websocket.connection_manager import manager


router = APIRouter()


@router.websocket("/ws/operator/{session_id}/{operator_id}")
async def operator_websocket(
    websocket: WebSocket,
    session_id: str,
    operator_id: str,
):
    connection_id = (
        f"session:{session_id}:operator:{operator_id}"
    )

    await manager.connect(
        connection_id,
        websocket,
    )

    try:
        await websocket.send_json({
            "type": "connection",
            "message": "Connected as operator",
            "session_id": session_id,
            "operator_id": operator_id,
        })

        while True:
            data = await websocket.receive_json()

            print(
                f"OPERATOR {operator_id} [{session_id}]:",
                data,
            )

            await manager.send_to_session(
                {
                    "type": "operator_message",
                    "operator_id": operator_id,
                    "data": data,
                },
                session_id,
                exclude_connection=connection_id,
            )

    except WebSocketDisconnect:
        manager.disconnect(connection_id)