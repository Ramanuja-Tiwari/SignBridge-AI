
from datetime import datetime, timezone
from typing import Optional

from pydantic import BaseModel, Field


class EmergencySession(BaseModel):
    session_id: str

    citizen_id: str

    operator_id: Optional[str] = None

    # Citizen's optional message submitted when creating the emergency.
    initial_message: Optional[str] = Field(
        default=None,
        max_length=1000,
    )

    status: str = "waiting"

    created_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )

    connected_at: Optional[datetime] = None

    ended_at: Optional[datetime] = None
