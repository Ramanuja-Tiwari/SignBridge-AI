"""Inspect the real repository's collection calls without a MongoDB connection."""

from pathlib import Path
import runpy
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, patch

from pymongo import ReturnDocument


REPOSITORY = (
    Path(__file__).resolve().parents[1]
    / "apps" / "server" / "app" / "repositories" / "session_repository.py"
)


class SessionRepositoryContractTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.find_one_and_update = AsyncMock()
        collection = SimpleNamespace(find_one_and_update=self.find_one_and_update)
        mongodb = SimpleNamespace(database={"emergency_sessions": collection})
        # Replace the database import before execution. The session model is
        # referenced only by the unrelated creation function's annotation.
        with patch.dict(sys.modules, {
            "app.core.database": SimpleNamespace(mongodb=mongodb),
            "app.models.sessions": SimpleNamespace(EmergencySession=object),
        }):
            self.claim = runpy.run_path(str(REPOSITORY))["claim_waiting_session"]

    async def test_claim_matches_waiting_id_and_returns_updated_document(self):
        connected_at = "2026-01-01T00:00:01+00:00"
        assignment = {
            "status": "active",
            "operator_id": "operator-1",
            "connected_at": connected_at,
        }
        updated = {"session_id": "session-1", "citizen_id": "citizen-1", **assignment}
        self.find_one_and_update.return_value = updated

        result = await self.claim("session-1", "operator-1", connected_at)

        self.find_one_and_update.assert_awaited_once_with(
            {"session_id": "session-1", "status": "waiting"},
            {"$set": assignment},
            projection={"_id": 0},
            return_document=ReturnDocument.AFTER,
        )
        self.assertEqual(result, updated)

    async def test_no_match_returns_none_without_retry(self):
        self.find_one_and_update.return_value = None
        result = await self.claim("session-1", "operator-2", "2026-01-01T00:00:02+00:00")
        self.assertIsNone(result)
        self.find_one_and_update.assert_awaited_once()
