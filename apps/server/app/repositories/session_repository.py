
from hashlib import sha256
import json
from uuid import UUID

from pymongo import ReturnDocument
from pymongo.errors import DuplicateKeyError, PyMongoError

from app.core.database import mongodb
from app.models.sessions import EmergencySession


def get_sessions_collection():
    if mongodb.database is None:
        raise RuntimeError(
            "MongoDB is not connected. Start the backend first."
        )

    return mongodb.database["emergency_sessions"]




class IdempotencyConflict(Exception):
    """The scoped key already names a different request."""


def creation_id(identity: str, key: UUID) -> str:
    # Demo scope only. Replace the claimed ID with the authenticated subject
    # before use with real identities. The key itself grants no access.
    scope = json.dumps(["POST /sessions/", identity, str(key)], separators=(",", ":"))
    return "sos:v1:" + sha256(scope.encode("utf-8")).hexdigest()


async def insert_session(session: EmergencySession, key: UUID | None) -> tuple[dict, bool]:
    """Insert once. Only the winner of a keyed insert should notify subscribers."""
    collection = get_sessions_collection()
    public = session.model_dump(mode="json")
    document = public.copy()  # The driver may add an ObjectId to unkeyed inserts.
    if key is not None:
        document["_id"] = creation_id(session.citizen_id, key)

    try:
        result = await collection.insert_one(document)
    except DuplicateKeyError as exc:
        if key is None:
            raise
        details = exc.details or {}
        if "keyPattern" in details and details["keyPattern"] != {"_id": 1}:
            raise
        if "keyValue" in details and details["keyValue"] != {"_id": document["_id"]}:
            raise
        # Never resolve by public session ID, description or most recent request.
        existing = await collection.find_one({
            "_id": document["_id"], "citizen_id": session.citizen_id,
        })
        if (
            not existing
            or existing.get("_id") != document["_id"]
            or existing.get("citizen_id") != session.citizen_id
            or not existing.get("session_id")
            or existing.get("status") not in ("waiting", "active", "ended")
            or not public.keys() <= existing.keys()
        ):
            raise
        if existing.get("initial_message") != session.initial_message:
            raise IdempotencyConflict() from None
        # Return the current lifecycle state without writing or reactivating it.
        return {name: existing[name] for name in public}, False

    if not result.acknowledged:
        raise PyMongoError("Session write unconfirmed")
    return public, True


async def create_session(session: EmergencySession) -> dict:
    row, _ = await insert_session(session, None)
    return row




async def get_session(session_id: str) -> dict | None:
    collection = get_sessions_collection()

    return await collection.find_one(
        {"session_id": session_id},
        {"_id": 0},
    )


async def claim_waiting_session(
    session_id: str,
    operator_id: str,
    connected_at: str,
) -> dict | None:
    """Assign the operator only if this document is still waiting at write time."""
    collection = get_sessions_collection()
    return await collection.find_one_and_update(
        {"session_id": session_id, "status": "waiting"},
        {
            "$set": {
                "operator_id": operator_id,
                "status": "active",
                "connected_at": connected_at,
            },
        },
        projection={"_id": 0},
        return_document=ReturnDocument.AFTER,
    )


async def update_session(session_id: str, updates: dict) -> bool:
    collection = get_sessions_collection()

    result = await collection.update_one(
        {"session_id": session_id},
        {"$set": updates},
    )

    return result.modified_count > 0


async def end_open_session(session_id: str, ended_at: str) -> dict | None:
    """Return the ended document only to the request that closed it."""
    collection = get_sessions_collection()
    return await collection.find_one_and_update(
        {"session_id": session_id, "status": {"$in": ["waiting", "active"]}},
        {"$set": {"status": "ended", "ended_at": ended_at}},
        projection={"_id": 0},
        return_document=ReturnDocument.AFTER,
    )


async def end_session(session_id: str) -> bool:
    """Preserve the boolean repository interface for existing callers."""
    from datetime import datetime, timezone

    ended = await end_open_session(session_id, datetime.now(timezone.utc).isoformat())
    return ended is not None


async def get_waiting_sessions() -> list[dict]:
    collection = get_sessions_collection()

    cursor = collection.find(
        {"status": "waiting"},
        {"_id": 0},
    ).sort("created_at", -1)

    return await cursor.to_list(length=100)


async def get_active_sessions() -> list[dict]:
    collection = get_sessions_collection()
    cursor = collection.find(
        {"status": "active"},
        {"_id": 0},
    ).sort("connected_at", -1)
    return await cursor.to_list(length=100)

