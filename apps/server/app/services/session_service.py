from app.api.websocket.connection_manager import manager
from datetime import datetime, timezone
from uuid import uuid4

from app.models.sessions import EmergencySession

from app.repositories.session_repository import (
    create_session,
    get_session,
    update_session,
    end_session,
    get_waiting_sessions,
    get_active_sessions,
)





async def start_emergency_session(
    citizen_id: str,
    initial_message: str = "",
) -> dict:
    session = EmergencySession(
        session_id=str(uuid4()),
        citizen_id=citizen_id,
        initial_message=initial_message.strip() or None,
        status="waiting",
    )

    created_session = await create_session(session)

    await manager.send_to_control_room({
        "type": "emergency_created",
        "session_id": created_session["session_id"],
        "citizen_id": citizen_id,
        "status": "waiting",
        "message": "A new emergency request is waiting.",
    })

    # Also notify clients already connected to this session.
    await manager.send_to_session(
        {
            "type": "emergency_created",
            "session_id": created_session["session_id"],
            "citizen_id": citizen_id,
            "status": "waiting",
            "message": "A new emergency session has been created.",
        },
        created_session["session_id"],
    )

    return created_session




async def activate_session(
    session_id: str,
    operator_id: str,
) -> dict | None:
    existing = await get_session(session_id)

    if existing is None or existing["status"] != "waiting":
        return None

    updated = await update_session(
        session_id,
        {
            "operator_id": operator_id,
            "status": "active",
            "connected_at": datetime.now(timezone.utc).isoformat(),
        },
    )

    if not updated:
        return None

    return await get_session(session_id)



async def finish_emergency_session(session_id: str) -> bool:
    existing = await get_session(session_id)

    if existing is None or existing["status"] == "ended":
        return False

    ended = await end_session(session_id)

    if not ended:
        return False

    await manager.send_to_session(
        {
            "type": "emergency_ended",
            "session_id": session_id,
            "status": "ended",
            "message": "The emergency session has ended.",
        },
        session_id,
    )

    return True



async def fetch_session(session_id: str) -> dict | None:
    return await get_session(session_id)


async def fetch_waiting_sessions() -> list[dict]:
    return await get_waiting_sessions()

async def fetch_active_sessions() -> list[dict]:
    return await get_active_sessions()