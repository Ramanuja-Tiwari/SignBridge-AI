
from pymongo import ReturnDocument

from app.core.database import mongodb
from app.models.sessions import EmergencySession


def get_sessions_collection():
    if mongodb.database is None:
        raise RuntimeError(
            "MongoDB is not connected. Start the backend first."
        )

    return mongodb.database["emergency_sessions"]




async def create_session(session: EmergencySession) -> dict:
    collection = get_sessions_collection()
    session_data = session.model_dump(mode="json")

    await collection.insert_one(session_data)

    # Return only the session fields, excluding MongoDB's internal _id.
    return await collection.find_one(
        {"session_id": session.session_id},
        {"_id": 0},
    )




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


async def end_session(session_id: str) -> bool:
    from datetime import datetime, timezone

    return await update_session(
        session_id,
        {
            "status": "ended",
            "ended_at": datetime.now(timezone.utc).isoformat(),
        },
    )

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

