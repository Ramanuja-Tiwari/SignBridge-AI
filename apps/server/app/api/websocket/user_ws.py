from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from app.api.websocket.connection_manager import manager


router = APIRouter()


@router.websocket("/ws/user/{session_id}/{user_id}")
async def user_websocket(
    websocket: WebSocket,
    session_id: str,
    user_id: str,
):
    connection_id = (
        f"session:{session_id}:user:{user_id}"
    )

    await manager.connect(
        connection_id,
        websocket,
    )

    try:
        await websocket.send_json({
            "type": "connection",
            "message": "Connected as citizen",
            "session_id": session_id,
            "user_id": user_id,
        })

        while True:
            data = await websocket.receive_json()

            print(
                f"CITIZEN {user_id} [{session_id}]:",
                data,
            )

            await manager.send_to_session(
                {
                    "type": "citizen_message",
                    "user_id": user_id,
                    "data": data,
                },
                session_id,
                exclude_connection=connection_id,
            )

    except WebSocketDisconnect:
        manager.disconnect(connection_id)