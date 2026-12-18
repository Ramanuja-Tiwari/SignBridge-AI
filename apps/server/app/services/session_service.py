import asyncio
import logging
from datetime import datetime, timezone
from uuid import UUID, uuid4

from app.api.websocket.connection_manager import manager
from app.models.sessions import EmergencySession
from app.repositories.session_repository import (
    IdempotencyConflict,
    create_session,
    insert_session,
    get_session,
    claim_waiting_session,
    end_open_session,
    get_waiting_sessions,
    get_active_sessions,
)

logger = logging.getLogger(__name__)
CREATION_NOTIFY_TIMEOUT = 1.5


async def start_emergency_session(
    citizen_id: str,
    initial_message: str = "",
) -> dict:
    row, _ = await submit_emergency_session(citizen_id, initial_message)
    return row


async def submit_emergency_session(
    citizen_id: str, initial_message: str = "", key: UUID | None = None,
) -> tuple[dict, bool]:
    session = EmergencySession(
        session_id=str(uuid4()),
        citizen_id=citizen_id,
        initial_message=initial_message.strip() or None,
        status="waiting",
    )

    if key is None:
        row = await create_session(session)
    else:
        row, created = await insert_session(session, key)
        if not created:
            return row, False

    # Persistence is authoritative even when either broadcast stalls or fails.
    event = {
        "type": "emergency_created", "session_id": row["session_id"],
        "citizen_id": row["citizen_id"], "status": "waiting",
    }
    broadcasts = (
        manager.send_to_control_room(
            {**event, "message": "A new emergency request is waiting."}, best_effort=True,
        ),
        manager.send_to_session(
            {**event, "message": "A new emergency session has been created."},
            row["session_id"], best_effort=True,
        ),
    )
    results = await asyncio.gather(
        *(asyncio.wait_for(call, CREATION_NOTIFY_TIMEOUT) for call in broadcasts),
        return_exceptions=True,
    )
    for destination, result in zip(("control room", "session"), results):
        if isinstance(result, BaseException):
            logger.warning("Creation notification failed for %s", destination)
    return row, True




async def activate_session(
    session_id: str,
    operator_id: str,
) -> dict | None:
    activated = await claim_waiting_session(
        session_id,
        operator_id,
        datetime.now(timezone.utc).isoformat(),
    )
    if activated is None:
        return None

    event = {
        "type": "emergency_accepted",
        "session_id": activated["session_id"],
        "operator_id": activated["operator_id"],
        "status": activated["status"],
    }
    # The claim is committed. Delivery failures must not turn it into a conflict.
    results = await asyncio.gather(
        manager.send_to_user(
            {**event, "message": "An operator accepted your emergency."},
            activated["session_id"],
            activated["citizen_id"],
        ),
        manager.send_to_control_room(
            {**event, "message": "An operator accepted an emergency."},
            best_effort=True,
        ),
        return_exceptions=True,
    )
    for destination, result in zip(("citizen", "control room"), results):
        if isinstance(result, Exception):
            logger.warning("Acceptance notification failed for %s", destination)

    return activated



async def finish_emergency_session(session_id: str) -> bool:
    ended = await end_open_session(session_id, datetime.now(timezone.utc).isoformat())
    if ended is None:
        return False

    confirmed_id = ended["session_id"]
    event = {
        "type": "emergency_ended",
        "session_id": confirmed_id,
        "status": "ended",
        "message": "The emergency session has ended.",
    }
    deliveries = {
        "citizen": manager.send_to_user(event, confirmed_id, ended["citizen_id"]),
        "control room": manager.send_to_control_room(event, best_effort=True),
    }
    operator_id = ended.get("operator_id")
    if operator_id:
        deliveries["operator"] = manager.send_to_operator(event, confirmed_id, operator_id)

    results = await asyncio.gather(*deliveries.values(), return_exceptions=True)
    for destination, result in zip(deliveries, results):
        if isinstance(result, Exception):
            logger.warning("Termination notification failed for %s", destination)

    return True



async def fetch_session(session_id: str) -> dict | None:
    return await get_session(session_id)


async def fetch_waiting_sessions() -> list[dict]:
    return await get_waiting_sessions()

async def fetch_active_sessions() -> list[dict]:
    return await get_active_sessions()
