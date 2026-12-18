"""Real ASGI session routes backed only by synthetic in-memory storage.

No MongoDB client, application credentials, camera or AI modules are used.
Concurrency here exercises application logic with a simulated unique _id.
"""
import asyncio
from copy import deepcopy
import importlib
import json
import logging
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, patch
from uuid import uuid4

from bson import ObjectId
from fastapi import APIRouter
from pymongo.errors import AutoReconnect, DuplicateKeyError

SERVER = Path(__file__).resolve().parents[1] / "apps" / "server"


class SyntheticCollection:
    """Only the operations used by the session repository, with a single event loop."""

    def __init__(self):
        self.rows = {}
        self.lose_reply = False

    async def insert_one(self, document):
        await asyncio.sleep(0)
        key = document.setdefault("_id", ObjectId())
        # No yield between checking and inserting. Simulate Mongo's unique _id.
        if key in self.rows:
            raise DuplicateKeyError("synthetic duplicate", 11000, {
                "keyPattern": {"_id": 1}, "keyValue": {"_id": key},
            })
        self.rows[key] = deepcopy(document)
        if self.lose_reply:
            self.lose_reply = False
            raise AutoReconnect("synthetic lost acknowledgement")
        return SimpleNamespace(acknowledged=True)

    def matching(self, query):
        def matches(row):
            for field, value in query.items():
                if isinstance(value, dict):
                    if row[field] not in value["$in"]:
                        return False
                elif row[field] != value:
                    return False
            return True
        return [row for row in self.rows.values() if matches(row)]

    @staticmethod
    def project(row, projection):
        if row is None:
            return None
        return {k: v for k, v in row.items() if (projection or {}).get(k, 1)}

    async def find_one(self, query, projection=None):
        return self.project(next(iter(self.matching(query)), None), projection)

    async def find_one_and_update(self, query, update, *, projection, return_document):
        row = next(iter(self.matching(query)), None)
        if row is not None:
            row.update(update["$set"])
        return self.project(row, projection)

    def find(self, query, projection):
        rows = self.matching(query)

        async def to_list(length):
            return [self.project(row, projection) for row in rows[:length]]

        def sort(field, direction):
            rows.sort(key=lambda row: row[field], reverse=direction < 0)
            return SimpleNamespace(to_list=to_list)

        return SimpleNamespace(sort=sort)


def simulation_app():
    """Load the real CORS, session and WebSocket wiring with database startup stubbed."""
    collection = SyntheticCollection()
    database = SimpleNamespace(
        mongodb=SimpleNamespace(database={"emergency_sessions": collection}),
        connect_to_mongo=AsyncMock(), close_mongo_connection=AsyncMock(),
    )
    stubs = {
        "app.core.database": database,
        "app.core.config": SimpleNamespace(settings=SimpleNamespace(
            APP_NAME="SignBridge simulation", APP_VERSION="test",
        )),
        "app.core.logger": SimpleNamespace(logger=logging.getLogger("simulation")),
        "app.api.routes.auth": SimpleNamespace(router=APIRouter()),
        "app.api.routes.health": SimpleNamespace(router=APIRouter()),
    }
    with patch.object(sys, "path", [str(SERVER), *sys.path]), patch.dict(sys.modules):
        for name in list(sys.modules):
            if name == "app" or name.startswith("app."):
                del sys.modules[name]
        sys.modules.update(stubs)
        main = importlib.import_module("app.main")
        main.app.state.collection = collection
        main.app.state.manager = importlib.import_module(
            "app.api.websocket.connection_manager"
        ).manager
        return main.app


class SessionCreationTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.app = simulation_app()
        self.storage = self.app.state.collection
        self.operator = AsyncMock()
        self.app.state.manager.active_connections["control_room:test"] = self.operator
        self.key = str(uuid4())

    async def request(self, method, path, data=None, headers=()):
        scope = {
            "type": "http", "method": method, "path": path, "query_string": b"",
            "headers": [(b"content-type", b"application/json"), *headers],
        }
        receive = AsyncMock(return_value={
            "type": "http.request", "body": json.dumps(data).encode(), "more_body": False,
        })
        send = AsyncMock()
        await self.app(scope, receive, send)
        start, body = [call.args[0] for call in send.await_args_list]
        if method == "OPTIONS":
            return start["status"], dict(start["headers"])
        value = json.loads(body["body"])
        self.assertNotIn('"_id"', str(body["body"]))
        return start["status"], value

    async def post(self, key=None, citizen="demo", text=""):
        headers = [] if key is None else [(b"idempotency-key", key.encode())]
        return await self.request("POST", "/sessions/", {
            "citizen_id": citizen, "initial_message": text,
        }, headers)

    async def test_no_description_camera_or_ai_and_legacy_objectids(self):
        status, row = await self.request("POST", "/sessions/", {"citizen_id": "demo"})
        self.assertEqual(status, 201)
        self.assertIsNone(row["initial_message"])
        self.assertEqual(row["status"], "waiting")
        self.assertIsInstance(next(iter(self.storage.rows)), ObjectId)
        self.assertNotEqual((await self.post())[1]["session_id"], row["session_id"])
        self.assertEqual((await self.request("GET", "/sessions/"+row["session_id"]))[1], row)

    async def test_concurrent_posts_single_winner_and_notification(self):
        responses = await asyncio.gather(*(self.post(self.key) for _ in range(12)))
        self.assertCountEqual([s for s, _ in responses], [201] + [200]*11)
        self.assertTrue(all(row == responses[0][1] for _, row in responses))
        self.assertEqual(len(self.storage.rows), 1)
        self.operator.send_json.assert_awaited_once()

    async def test_lost_http_response_then_normalized_retry_and_conflict(self):
        _, first = await self.post(self.key, text="  Demo request  ")
        retry = await self.post(self.key.upper(), text="Demo request")
        self.assertEqual(retry, (200, first))
        status, error = await self.post(self.key, text="changed")
        self.assertEqual(status, 409)
        self.assertNotIn("Demo request", str(error))
        self.assertEqual(len(self.storage.rows), 1)
        self.operator.send_json.assert_awaited_once()

    async def test_unknown_database_result_recovers_via_same_key_and_queue(self):
        self.storage.lose_reply = True
        self.assertEqual((await self.post(self.key))[0], 503)
        self.operator.send_json.assert_not_awaited()
        status, row = await self.post(self.key)
        self.assertEqual(status, 200)
        self.assertEqual((await self.request("GET", "/sessions/waiting"))[1]["sessions"], [row])

    async def test_independent_identities_and_keys(self):
        rows = [await self.post(self.key), await self.post(self.key, "other"),
                await self.post(str(uuid4()))]
        self.assertEqual([s for s, _ in rows], [201]*3)
        self.assertEqual(len({row["session_id"] for _, row in rows}), 3)
        self.assertEqual(await self.post(self.key, "other"), (200, rows[1][1]))

    async def test_mixed_queue_uses_public_ids_and_replay_excludes_private_fields(self):
        _, legacy = await self.post()
        _, keyed = await self.post(self.key, citizen="  demo  ")
        queue = (await self.request("GET", "/sessions/waiting"))[1]
        self.assertCountEqual(queue["sessions"], [legacy, keyed])
        for row in (legacy, keyed):
            self.assertEqual(
                await self.request("GET", "/sessions/" + row["session_id"]),
                (200, row),
            )
        for row in self.storage.rows.values():
            if isinstance(row["_id"], str):
                row["internal_only"] = "not part of receipt"
        self.assertEqual(await self.post(self.key, citizen="demo"), (200, keyed))

    async def test_missed_notification_queue_claim_and_terminal_retry(self):
        self.operator.send_json.side_effect = ConnectionError("unavailable")
        with self.assertLogs(level="WARNING"):
            status, row = await self.post(self.key)
        self.assertEqual(status, 201)
        path = "/sessions/" + row["session_id"]
        self.operator.send_json.side_effect = None
        queue = (await self.request("GET", "/sessions/waiting"))[1]
        self.assertEqual(queue, {"count": 1, "sessions": [row]})
        status, active = await self.request("POST", path+"/activate", {"operator_id": "test"})
        self.assertEqual(status, 200)
        self.assertEqual(active["status"], "active")
        self.assertEqual(await self.post(self.key), (200, active))
        self.assertEqual((await self.request("GET", "/sessions/active"))[1]["sessions"], [active])
        self.assertEqual((await self.request("POST", path+"/end"))[0], 200)
        ended = (await self.request("GET", path))[1]
        self.assertEqual(ended["status"], "ended")
        self.assertEqual(await self.post(self.key), (200, ended))
        self.assertEqual((await self.request("GET", "/sessions/waiting"))[1]["count"], 0)
        self.assertEqual(len(self.storage.rows), 1)
        self.assertEqual(self.operator.send_json.await_count, 3)

    async def test_malformed_duplicate_headers_and_invalid_content(self):
        for key in ("", "a"*37, "a"*36, self.key.replace("-", ""), " "+self.key,
                    "00000000-0000-1000-8000-000000000000"):
            self.assertEqual((await self.post(key))[0], 422)
        status, _ = await self.request("POST", "/sessions/", {"citizen_id": "demo"},
                                       [(b"idempotency-key", self.key.encode())]*2)
        self.assertEqual(status, 422)
        self.assertEqual((await self.post(self.key, text="x"*1001))[0], 422)
        self.assertEqual((await self.post(self.key, citizen=" "))[0], 400)
        self.assertFalse(self.storage.rows)

    async def test_local_preflight_includes_key_and_rejects_other_origins(self):
        for origin, expected in [(b"http://127.0.0.1:5173", 200),
                                 (b"http://localhost:5173", 200),
                                 (b"https://unapproved.invalid", 400)]:
            status, headers = await self.request("OPTIONS", "/sessions/", headers=[
                (b"origin", origin), (b"access-control-request-method", b"POST"),
                (b"access-control-request-headers", b"content-type, idempotency-key"),
            ])
            self.assertEqual(status, expected)
            if status == 200:
                self.assertIn(b"idempotency-key", headers[b"access-control-allow-headers"])
