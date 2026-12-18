
from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Header, HTTPException, Response, status
from pymongo.errors import PyMongoError
from pydantic import BaseModel

from app.services.session_service import (
    IdempotencyConflict,
    submit_emergency_session,
    activate_session,
    finish_emergency_session,
    fetch_session,
    fetch_waiting_sessions,
    fetch_active_sessions,
)

router = APIRouter(prefix="/sessions", tags=["Emergency Sessions"])


class StartSessionRequest(BaseModel):
    citizen_id: str
    initial_message: str = ""


class ActivateSessionRequest(BaseModel):
    operator_id: str


def parse_key(values: list[str] | None) -> UUID | None:
    if values is None:
        return None
    if len(values) == 1 and len(values[0]) == 36:
        try:
            key = UUID(values[0])
            if key.version == 4 and str(key) == values[0].lower():
                return key
        except ValueError:
            pass
    raise HTTPException(422, "Supply a single hyphenated UUIDv4 Idempotency-Key")


@router.post("/", status_code=status.HTTP_201_CREATED, responses={
    200: {"description": "Previously saved session"},
    409: {"description": "Request content conflicts with this key"},
    503: {"description": "Request status unknown"},
})
async def create_emergency_session(
    request: StartSessionRequest,
    response: Response,
    keys: Annotated[list[str] | None, Header(alias="Idempotency-Key")] = None,
):
    if not request.citizen_id.strip():
        raise HTTPException(status_code=400, detail="citizen_id is required")

    key = parse_key(keys)
    if len(request.initial_message.strip()) > 1000:
        raise HTTPException(422, "Description exceeds 1000 characters")
    try:
        session, created = await submit_emergency_session(
            request.citizen_id.strip() if key else request.citizen_id,
            request.initial_message, key,
        )
    except IdempotencyConflict:
        raise HTTPException(409, "This request key already has different content") from None
    except PyMongoError:
        raise HTTPException(503, "Request status unknown") from None
    if not created:
        response.status_code = status.HTTP_200_OK
    return session


@router.get("/waiting")
async def list_waiting_emergencies():
    sessions = await fetch_waiting_sessions()

    return {
        "count": len(sessions),
        "sessions": sessions,
    }

@router.get("/active")
async def list_active_emergencies():
    sessions = await fetch_active_sessions()
    return {"count": len(sessions), "sessions": sessions}

@router.get("/{session_id}")
async def get_emergency_session(session_id: str):
    session = await fetch_session(session_id)

    if session is None:
        raise HTTPException(status_code=404, detail="Session not found")

    return session




@router.post("/{session_id}/activate")
async def accept_emergency_session(
    session_id: str,
    request: ActivateSessionRequest,
):
    if not request.operator_id.strip():
        raise HTTPException(status_code=400, detail="operator_id is required")

    session = await activate_session(session_id, request.operator_id)

    if session is None:
        raise HTTPException(
            status_code=409,
            detail="Session not found or is not waiting",
        )

    return session


@router.post("/{session_id}/end")
async def close_emergency_session(session_id: str):
    ended = await finish_emergency_session(session_id)

    if not ended:
        raise HTTPException(
            status_code=404,
            detail="Session not found or already ended",
        )

    return {"message": "Emergency session ended", "session_id": session_id}
