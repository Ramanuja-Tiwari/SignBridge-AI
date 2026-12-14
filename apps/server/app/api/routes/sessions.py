
from fastapi import APIRouter, HTTPException, status
from pydantic import BaseModel

from app.services.session_service import (
    start_emergency_session,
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


@router.post("/", status_code=status.HTTP_201_CREATED)
async def create_emergency_session(request: StartSessionRequest):
    if not request.citizen_id.strip():
        raise HTTPException(status_code=400, detail="citizen_id is required")

    session = await start_emergency_session(
    citizen_id=request.citizen_id,
    initial_message=request.initial_message,
)

    print("DEBUG SESSION TYPE:", type(session))
    print("DEBUG SESSION DATA:", repr(session))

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
