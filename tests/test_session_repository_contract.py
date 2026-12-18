"""Inspect the real repository's collection calls without a MongoDB connection."""

from pathlib import Path
import runpy
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, patch
from uuid import uuid4

from pymongo import ReturnDocument
from pymongo.errors import DuplicateKeyError, PyMongoError


REPOSITORY = (
    Path(__file__).resolve().parents[1]
    / "apps" / "server" / "app" / "repositories" / "session_repository.py"
)


class SessionRepositoryContractTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.find_one_and_update = AsyncMock()
        collection = SimpleNamespace(find_one_and_update=self.find_one_and_update)
        self.collection = collection
        collection.insert_one = AsyncMock(return_value=SimpleNamespace(acknowledged=True))
        collection.find_one = AsyncMock()
        mongodb = SimpleNamespace(database={"emergency_sessions": collection})
        # Replace the database import before execution. The session model is
        # referenced only by the unrelated creation function's annotation.
        with patch.dict(sys.modules, {
            "app.core.database": SimpleNamespace(mongodb=mongodb),
            "app.models.sessions": SimpleNamespace(EmergencySession=object),
        }):
            repository = runpy.run_path(str(REPOSITORY))
            self.repository = repository
            self.claim = repository["claim_waiting_session"]
            self.end_open = repository["end_open_session"]
            self.end_session = repository["end_session"]

    async def test_keyed_insert_uses_only_scoped_digest_and_keeps_public_uuid(self):
        key = uuid4()
        row = dict(session_id=str(uuid4()), citizen_id="synthetic", initial_message="hi")
        session = SimpleNamespace(citizen_id="synthetic", model_dump=lambda **kw: row)
        result, created = await self.repository["insert_session"](session, key)
        self.assertTrue(created)
        self.assertEqual(result, row)
        self.assertNotIn("_id", result)
        stored = self.collection.insert_one.await_args.args[0]
        self.assertRegex(stored["_id"], "^sos:v1:[0-9a-f]{64}$")
        self.assertEqual(stored["_id"], self.repository["creation_id"]("synthetic", key))
        self.assertNotIn(str(key), stored["_id"])
        self.assertEqual(stored["session_id"], row["session_id"])
        self.collection.find_one.assert_not_awaited()

    async def test_duplicate_recovery_rejects_unrelated_records_and_other_indexes(self):
        key = uuid4()
        session = SimpleNamespace(
            citizen_id="demo", initial_message=None,
            model_dump=lambda **kw: {"initial_message": None},
        )
        internal = self.repository["creation_id"]("demo", key)
        self.collection.insert_one.side_effect = DuplicateKeyError("duplicate")
        valid = dict(_id=internal, citizen_id="demo", session_id="original", status="active")
        for invalid in (None, valid, {**valid, "_id": "wrong"}, {**valid, "citizen_id": "other"}):
            self.collection.find_one.return_value = invalid
            with self.assertRaises(DuplicateKeyError):
                await self.repository["insert_session"](session, key)
            self.collection.find_one.assert_awaited_with({"_id": internal, "citizen_id": "demo"})
        self.collection.find_one.reset_mock()
        self.collection.insert_one.side_effect = DuplicateKeyError(
            "other", details={"keyPattern": {"session_id": 1}},
        )
        for which in (key, None):
            with self.assertRaises(DuplicateKeyError):
                await self.repository["insert_session"](session, which)
        self.collection.find_one.assert_not_awaited()

    async def test_duplicate_on_different_id_never_attempts_recovery(self):
        session = SimpleNamespace(citizen_id="demo", model_dump=lambda **kw: {})
        self.collection.insert_one.side_effect = DuplicateKeyError(
            "other", details={"keyValue": {"_id": "other"}},
        )
        with self.assertRaises(DuplicateKeyError):
            await self.repository["insert_session"](session, uuid4())
        self.collection.find_one.assert_not_awaited()

    async def test_unacknowledged_insert_cannot_produce_receipt(self):
        self.collection.insert_one.return_value = SimpleNamespace(acknowledged=False)
        session = SimpleNamespace(citizen_id="synthetic", model_dump=lambda **kw: {})
        with self.assertRaises(PyMongoError):
            await self.repository["insert_session"](session, uuid4())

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

    async def test_end_matches_only_open_states_and_returns_updated_document(self):
        ended_at = "2026-01-01T00:00:03+00:00"
        updated = {
            "session_id": "session-1", "citizen_id": "citizen-1", "operator_id": "operator-1",
            "status": "ended", "ended_at": ended_at,
        }
        self.find_one_and_update.return_value = updated

        result = await self.end_open("session-1", ended_at)

        self.find_one_and_update.assert_awaited_once_with(
            {"session_id": "session-1", "status": {"$in": ["waiting", "active"]}},
            {"$set": {"status": "ended", "ended_at": ended_at}},
            projection={"_id": 0},
            return_document=ReturnDocument.AFTER,
        )
        self.assertEqual(result, updated)

    async def test_end_without_match_returns_none_without_retry(self):
        self.find_one_and_update.return_value = None
        self.assertIsNone(await self.end_open("missing", "2026-01-01T00:00:03+00:00"))
        self.find_one_and_update.assert_awaited_once()

    async def test_boolean_end_interface_reports_only_the_winning_write(self):
        self.find_one_and_update.side_effect = [{"status": "ended"}, None]
        self.assertIs(await self.end_session("session-1"), True)
        self.assertIs(await self.end_session("session-1"), False)
