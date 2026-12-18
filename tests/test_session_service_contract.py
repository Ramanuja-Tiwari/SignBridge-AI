"""Isolated regression tests for the session service.

Run from the repository root with the backend Python and -B. The HTTP tests
call the session router in-process. All storage and socket I/O use
fakes. HTTP/WS authentication and authorization remain separate controls.
"""

import asyncio
from copy import deepcopy
from datetime import datetime, timezone
import importlib.util
import json
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import AsyncMock, patch
from uuid import UUID

from fastapi import FastAPI


ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "apps" / "server" / "app"


def load_source(name, path):
    """Execute a specific file without importing the application entrypoint."""
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class MemorySessions:
    """Synthetic storage matching the repository's async call signatures.

    Copies emulate detached database results. This fake deliberately makes no
    claim about MongoDB indexes, concurrency, serialization or query ordering.
    """

    def __init__(self):
        self.rows = {}

    async def create_session(self, session):
        row = session.model_dump(mode="json")
        self.rows[row["session_id"]] = deepcopy(row)
        return deepcopy(row)

    async def get_session(self, session_id):
        return deepcopy(self.rows.get(session_id))

    async def claim_waiting_session(self, session_id, operator_id, connected_at):
        # Model one conditional write without yielding between match and update.
        row = self.rows.get(session_id)
        if row is None or row["status"] != "waiting":
            return None
        row.update(status="active", operator_id=operator_id, connected_at=connected_at)
        return deepcopy(row)

    async def end_open_session(self, session_id, ended_at):
        row = self.rows.get(session_id)
        if row is None or row["status"] not in ("waiting", "active"):
            return None
        row.update(status="ended", ended_at=ended_at)
        return deepcopy(row)

    async def get_waiting_sessions(self):
        return deepcopy([r for r in self.rows.values() if r["status"] == "waiting"])

    async def get_active_sessions(self):
        return deepcopy([r for r in self.rows.values() if r["status"] == "active"])


class SessionServiceContractTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.storage = MemorySessions()
        self.manager = SimpleNamespace(
            send_to_control_room=AsyncMock(),
            send_to_session=AsyncMock(),
            send_to_user=AsyncMock(),
            send_to_operator=AsyncMock(),
        )
        repository = ModuleType("app.repositories.session_repository")
        repository.IdempotencyConflict = type("IdempotencyConflict", (Exception,), {})
        repository.insert_session = AsyncMock()
        self.repository = repository
        for name in (
            "create_session", "get_session", "claim_waiting_session", "end_open_session",
            "get_waiting_sessions", "get_active_sessions",
        ):
            setattr(repository, name, AsyncMock(wraps=getattr(self.storage, name)))

        model = load_source("_contract_session_model", APP / "models" / "sessions.py")
        connection_module = ModuleType("app.api.websocket.connection_manager")
        connection_module.manager = self.manager
        # Stub the full parent hierarchy too, avoiding accidental package imports.
        imports = {}
        for name in (
            "app", "app.api", "app.api.websocket", "app.models", "app.repositories",
        ):
            package = ModuleType(name)
            package.__path__ = []
            imports[name] = package
        imports.update({
            "app.models.sessions": model,
            "app.repositories.session_repository": repository,
            "app.api.websocket.connection_manager": connection_module,
        })
        # The context restores sys.modules immediately, even if execution fails.
        with patch.dict(sys.modules, imports):
            self.service = load_source(
                "_contract_session_service", APP / "services" / "session_service.py",
            )

    async def create(self, message=""):
        return await self.service.start_emergency_session("synthetic-citizen", message)

    def clear_notifications(self):
        self.manager.send_to_control_room.reset_mock()
        self.manager.send_to_session.reset_mock()
        self.manager.send_to_user.reset_mock()
        self.manager.send_to_operator.reset_mock()

    def assert_no_notifications(self):
        self.manager.send_to_control_room.assert_not_awaited()
        self.manager.send_to_session.assert_not_awaited()
        self.manager.send_to_user.assert_not_awaited()
        self.manager.send_to_operator.assert_not_awaited()

    def assert_termination_notifications(self, ended):
        identifier = ended["session_id"]
        event = {
            "type": "emergency_ended", "session_id": identifier,
            "status": "ended", "message": "The emergency session has ended.",
        }
        self.manager.send_to_user.assert_awaited_once_with(event, identifier, ended["citizen_id"])
        if ended.get("operator_id"):
            self.manager.send_to_operator.assert_awaited_once_with(
                event, identifier, ended["operator_id"],
            )
        else:
            self.manager.send_to_operator.assert_not_awaited()
        self.manager.send_to_control_room.assert_awaited_once_with(event, best_effort=True)
        self.manager.send_to_session.assert_not_awaited()

    def assert_acceptance_notifications(self, activated):
        event = {
            "type": "emergency_accepted",
            "session_id": activated["session_id"],
            "operator_id": activated["operator_id"],
            "status": "active",
        }
        self.manager.send_to_user.assert_awaited_once_with(
            {**event, "message": "An operator accepted your emergency."},
            activated["session_id"],
            activated["citizen_id"],
        )
        self.manager.send_to_control_room.assert_awaited_once_with(
            {**event, "message": "An operator accepted an emergency."},
            best_effort=True,
        )
        self.manager.send_to_session.assert_not_awaited()

    async def test_creation_returns_persisted_waiting_session(self):
        before = datetime.now(timezone.utc)
        row = await self.create()
        self.assertEqual(row, self.storage.rows[row["session_id"]])
        self.assertEqual(row["citizen_id"], "synthetic-citizen")
        self.assertEqual(row["status"], "waiting")
        self.assertIsNone(row["operator_id"])
        self.assertIsNone(row["connected_at"])
        self.assertIsNone(row["ended_at"])
        created = datetime.fromisoformat(row["created_at"])
        self.assertEqual(created.utcoffset().total_seconds(), 0)
        self.assertLessEqual(before, created)
        self.assertLessEqual(created, datetime.now(timezone.utc))
        self.repository.create_session.assert_awaited_once()

    async def test_identifiers_are_distinct_uuid4_strings(self):
        first, second = await self.create(), await self.create()
        self.assertNotEqual(first["session_id"], second["session_id"])
        for row in (first, second):
            identifier = UUID(row["session_id"])
            self.assertEqual(identifier.version, 4)
            self.assertEqual(str(identifier), row["session_id"])

    async def test_initial_message_is_trimmed_and_internal_text_preserved(self):
        row = await self.create("  Synthetic request\nplease reply  ")
        self.assertEqual(row["initial_message"], "Synthetic request\nplease reply")

    async def test_empty_and_whitespace_initial_messages_become_none(self):
        for message in ("", " \t\n "):
            with self.subTest(message=repr(message)):
                self.assertIsNone((await self.create(message))["initial_message"])

    async def test_message_limit_accepts_1000_and_rejects_1001(self):
        row = await self.create("x" * 1000)
        self.assertEqual(len(row["initial_message"]), 1000)
        self.repository.create_session.reset_mock()
        self.clear_notifications()
        # Use the real model's validation type without importing application code.
        from pydantic import ValidationError

        with self.assertRaises(ValidationError):
            await self.create("x" * 1001)
        self.repository.create_session.assert_not_awaited()
        self.assert_no_notifications()

    async def test_creation_event_payloads_and_session_destination(self):
        row = await self.create("Synthetic request")
        shared = {
            "type": "emergency_created", "session_id": row["session_id"],
            "citizen_id": "synthetic-citizen", "status": "waiting",
        }
        self.manager.send_to_control_room.assert_awaited_once_with({
            **shared, "message": "A new emergency request is waiting.",
        }, best_effort=True)
        self.manager.send_to_session.assert_awaited_once_with({
            **shared, "message": "A new emergency session has been created.",
        }, row["session_id"], best_effort=True)

    async def test_failed_insert_does_not_emit_creation(self):
        self.repository.create_session.side_effect = RuntimeError("failed")
        with self.assertRaises(RuntimeError):
            await self.create()
        self.assert_no_notifications()

    async def test_creation_survives_failed_and_stalled_destinations(self):
        self.manager.send_to_session.side_effect = ConnectionError("private detail")

        async def stall(*args, **kwargs):
            await asyncio.Event().wait()

        self.manager.send_to_control_room.side_effect = stall
        with patch.object(self.service, "CREATION_NOTIFY_TIMEOUT", 0.05), \
                self.assertLogs(self.service.logger, level="WARNING") as logs:
            row = await asyncio.wait_for(self.create(), 1)
        self.assertEqual(self.storage.rows[row["session_id"]], row)
        self.manager.send_to_control_room.assert_awaited_once()
        self.manager.send_to_session.assert_awaited_once()
        self.assertNotIn("private detail", str(logs.output))

    async def test_keyed_replay_preserves_state_and_skips_notifications(self):
        key = UUID("c4443b0c-341e-4304-889c-23317e2bc610")
        for state in ("waiting", "active", "ended"):
            row = {"session_id": "original", "status": state}
            self.repository.insert_session.return_value = (row, False)
            self.assertEqual(
                await self.service.submit_emergency_session("synthetic", "hi", key),
                (row, False),
            )
        self.assert_no_notifications()

    async def test_activation_preserves_identity_and_sets_operator_and_timestamp(self):
        row = await self.create("Synthetic request")
        active = await self.service.activate_session(row["session_id"], "synthetic-operator")
        self.assertEqual(active["status"], "active")
        self.assertEqual(active["operator_id"], "synthetic-operator")
        for field in ("session_id", "citizen_id", "initial_message", "created_at"):
            self.assertEqual(active[field], row[field])
        self.assertIsNone(active["ended_at"])
        connected = datetime.fromisoformat(active["connected_at"])
        self.assertEqual(connected.utcoffset().total_seconds(), 0)
        self.repository.claim_waiting_session.assert_awaited_once_with(
            row["session_id"], "synthetic-operator", active["connected_at"],
        )
        self.repository.get_session.assert_not_awaited()
        self.assertEqual(active, await self.service.fetch_session(row["session_id"]))

    async def test_missing_session_activation_returns_none_without_creating_session(self):
        self.assertIsNone(await self.service.activate_session("missing", "synthetic-operator"))
        self.assertEqual(self.storage.rows, {})
        self.assert_no_notifications()

    async def test_active_and_ended_sessions_cannot_be_activated_again(self):
        row = await self.create()
        identifier = row["session_id"]
        await self.service.activate_session(identifier, "synthetic-operator")
        for state in ("active", "ended"):
            with self.subTest(state=state):
                if state == "ended":
                    await self.service.finish_emergency_session(identifier)
                before = deepcopy(self.storage.rows)
                self.clear_notifications()
                self.assertIsNone(await self.service.activate_session(identifier, "other-operator"))
                self.assertEqual(self.storage.rows, before)
                self.assert_no_notifications()

    async def test_competing_claims_preserve_winner_and_timestamp(self):
        """Hold the first request at the fake repository until the second wins."""
        identifier = (await self.create())["session_id"]
        self.clear_notifications()
        first_ready = asyncio.Event()
        release_first = asyncio.Event()

        async def controlled_claim(session_id, operator_id, connected_at):
            if operator_id == "first":
                first_ready.set()
                await release_first.wait()
            return await self.storage.claim_waiting_session(session_id, operator_id, connected_at)

        self.repository.claim_waiting_session.side_effect = controlled_claim
        # Distinct values make a timestamp overwrite visible even on coarse clocks.
        first_time = datetime(2026, 1, 1, tzinfo=timezone.utc)
        second_time = first_time.replace(second=1)
        with patch.object(self.service, "datetime") as clock:
            clock.now.side_effect = [first_time, second_time]
            async with asyncio.timeout(5), asyncio.TaskGroup() as group:
                first = group.create_task(self.service.activate_session(identifier, "first"))
                await first_ready.wait()
                self.assert_no_notifications()
                winner = await self.service.activate_session(identifier, "second")
                self.assert_acceptance_notifications(winner)
                release_first.set()

        self.assertIsNone(first.result())
        self.assertEqual(winner["status"], "active")
        self.assertEqual(winner["operator_id"], "second")
        self.assertEqual(winner["connected_at"], second_time.isoformat())
        self.assertEqual(self.storage.rows[identifier], winner)
        self.assertEqual(self.repository.claim_waiting_session.await_count, 2)
        self.assert_acceptance_notifications(winner)

    async def post_session(self, identifier, action, body=None):
        with patch.dict(sys.modules, {"app.services.session_service": self.service}):
            routes = load_source("_session_routes", APP / "api" / "routes" / "sessions.py")

        # Mount only the session routes. No server, startup hooks or database.
        app = FastAPI()
        app.include_router(routes.router)
        scope = {
            "type": "http", "method": "POST",
            "path": f"/sessions/{identifier}/{action}",
            "headers": [(b"content-type", b"application/json")],
            "query_string": b"",
        }
        receive = AsyncMock(return_value={
            "type": "http.request",
            "body": json.dumps(body).encode() if body is not None else b"",
        })
        send = AsyncMock()
        await app(scope, receive, send)
        start, response = [call.args[0] for call in send.await_args_list]
        return start["status"], json.loads(response["body"])

    async def test_http_200_despite_delivery_failures_then_409_for_loser(self):
        identifier = (await self.create())["session_id"]
        self.clear_notifications()
        self.manager.send_to_user.side_effect = ConnectionError()
        self.manager.send_to_control_room.side_effect = ConnectionError()
        with self.assertLogs(self.service.logger, level="WARNING"):
            status, active = await self.post_session(identifier, "activate", {"operator_id": "winner"})
        self.assertEqual(status, 200)
        self.assertEqual(active, self.storage.rows[identifier])
        self.assertEqual(active["operator_id"], "winner")
        self.assert_acceptance_notifications(active)

        self.clear_notifications()
        status, _ = await self.post_session(identifier, "activate", {"operator_id": "loser"})
        self.assertEqual(status, 409)
        self.assertEqual(self.storage.rows[identifier], active)
        self.assert_no_notifications()

    async def test_waiting_and_active_sessions_can_be_terminated(self):
        for state in ("waiting", "active"):
            with self.subTest(state=state):
                row = await self.create("Synthetic request")
                identifier = row["session_id"]
                if state == "active":
                    row = await self.service.activate_session(identifier, "synthetic-operator")
                self.clear_notifications()
                self.assertTrue(await self.service.finish_emergency_session(identifier))
                self.repository.get_session.assert_not_awaited()
                ended = self.storage.rows[identifier]
                self.assertEqual(ended["status"], "ended")
                self.assertIsNotNone(ended["ended_at"])
                self.assertEqual(datetime.fromisoformat(ended["ended_at"]).utcoffset().total_seconds(), 0)
                self.assertEqual(ended, {**row, "status": "ended", "ended_at": ended["ended_at"]})
                self.assert_termination_notifications(ended)

    async def test_missing_session_termination_returns_false_without_creating_session(self):
        self.assertFalse(await self.service.finish_emergency_session("missing"))
        self.assertEqual(self.storage.rows, {})
        self.assert_no_notifications()

    async def test_repeated_termination_preserves_timestamp_and_does_not_notify(self):
        row = await self.create()
        await self.service.finish_emergency_session(row["session_id"])
        before = deepcopy(self.storage.rows)
        self.clear_notifications()
        self.assertFalse(await self.service.finish_emergency_session(row["session_id"]))
        self.assertEqual(before, self.storage.rows)
        self.assert_no_notifications()

    async def test_failed_termination_write_returns_false_without_notification(self):
        row = await self.create()
        self.repository.end_open_session.return_value = None
        self.clear_notifications()
        self.assertFalse(await self.service.finish_emergency_session(row["session_id"]))
        self.assertEqual(self.storage.rows[row["session_id"]]["status"], "waiting")
        self.assert_no_notifications()

    async def test_termination_routes_only_to_confirmed_participants_and_queue(self):
        ended = {
            "session_id": "stored-session", "citizen_id": "stored-citizen",
            "operator_id": "assigned-operator", "status": "ended",
            "initial_message": "private synthetic message",
        }
        self.repository.end_open_session.return_value = ended
        self.assertTrue(await self.service.finish_emergency_session("requested-session"))
        self.assert_termination_notifications(ended)

    async def test_concurrent_ends_preserve_winning_timestamp_and_notify_once(self):
        identifier = (await self.create())["session_id"]
        await self.service.activate_session(identifier, "assigned")
        self.clear_notifications()
        first_ready = asyncio.Event()
        release_first = asyncio.Event()

        async def controlled_end(session_id, ended_at):
            if not first_ready.is_set():
                first_ready.set()
                await release_first.wait()
            return await self.storage.end_open_session(session_id, ended_at)

        self.repository.end_open_session.side_effect = controlled_end
        first_time = datetime(2026, 1, 1, tzinfo=timezone.utc)
        winning_time = first_time.replace(second=1)
        with patch.object(self.service, "datetime") as clock:
            clock.now.side_effect = [first_time, winning_time]
            async with asyncio.timeout(5), asyncio.TaskGroup() as group:
                first = group.create_task(self.service.finish_emergency_session(identifier))
                await first_ready.wait()
                self.assert_no_notifications()
                winner = await self.service.finish_emergency_session(identifier)
                release_first.set()

        self.assertIs(winner, True)
        self.assertIs(first.result(), False)
        ended = self.storage.rows[identifier]
        self.assertEqual(ended["status"], "ended")
        self.assertEqual(ended["ended_at"], winning_time.isoformat())
        self.assert_termination_notifications(ended)

    async def test_termination_before_pending_claim_prevents_activation(self):
        identifier = (await self.create())["session_id"]
        self.clear_notifications()
        ready = asyncio.Event()
        release = asyncio.Event()

        async def delayed_claim(*args):
            ready.set()
            await release.wait()
            return await self.storage.claim_waiting_session(*args)

        self.repository.claim_waiting_session.side_effect = delayed_claim
        async with asyncio.timeout(5), asyncio.TaskGroup() as group:
            claim = group.create_task(self.service.activate_session(identifier, "late"))
            await ready.wait()
            self.assertTrue(await self.service.finish_emergency_session(identifier))
            release.set()

        self.assertIsNone(claim.result())
        ended = self.storage.rows[identifier]
        self.assertEqual(ended["status"], "ended")
        self.assertIsNone(ended["operator_id"])
        self.assertIsNone(ended["connected_at"])
        self.assert_termination_notifications(ended)

    async def test_activation_before_pending_end_includes_newly_assigned_operator(self):
        identifier = (await self.create())["session_id"]
        ready = asyncio.Event()
        release = asyncio.Event()

        async def delayed_end(*args):
            ready.set()
            await release.wait()
            return await self.storage.end_open_session(*args)

        self.repository.end_open_session.side_effect = delayed_end
        async with asyncio.timeout(5), asyncio.TaskGroup() as group:
            finish = group.create_task(self.service.finish_emergency_session(identifier))
            await ready.wait()
            self.clear_notifications()
            active = await self.service.activate_session(identifier, "assigned")
            self.assert_acceptance_notifications(active)
            self.clear_notifications()
            release.set()

        self.assertTrue(finish.result())
        ended = self.storage.rows[identifier]
        self.assertEqual(ended["status"], "ended")
        self.assertEqual(ended["operator_id"], "assigned")
        self.assertEqual(ended["connected_at"], active["connected_at"])
        self.assert_termination_notifications(ended)

    async def test_delayed_acceptance_delivery_cannot_reopen_ended_session(self):
        identifier = (await self.create())["session_id"]
        connections = load_source(
            "_connections", APP / "api" / "websocket" / "connection_manager.py",
        )
        pending = asyncio.Event()
        release = asyncio.Event()
        received = []

        async def slow_queue(event):
            if event["type"] == "emergency_accepted":
                pending.set()
                await release.wait()
            received.append(event["type"])

        sockets = connections.manager.active_connections
        sockets["control_room:assigned"] = SimpleNamespace(send_json=slow_queue)
        operator = AsyncMock()
        sockets[f"session:{identifier}:operator:assigned"] = SimpleNamespace(send_json=operator)
        with patch.object(self.service, "manager", connections.manager):
            async with asyncio.timeout(5), asyncio.TaskGroup() as group:
                claim = group.create_task(self.service.activate_session(identifier, "assigned"))
                await pending.wait()
                self.assertTrue(await self.service.finish_emergency_session(identifier))
                snapshot = deepcopy(self.storage.rows[identifier])
                release.set()

        self.assertEqual(claim.result()["status"], "active")
        self.assertEqual(snapshot["status"], "ended")
        self.assertEqual(self.storage.rows[identifier], snapshot)
        self.assertCountEqual(received, ["emergency_accepted", "emergency_ended"])
        operator.assert_awaited_once()
        self.assertEqual(operator.await_args.args[0]["type"], "emergency_ended")

    async def test_end_http_200_despite_delivery_failures_then_404_without_notifications(self):
        identifier = (await self.create())["session_id"]
        await self.service.activate_session(identifier, "assigned")
        self.clear_notifications()
        for send in (
            self.manager.send_to_user,
            self.manager.send_to_operator,
            self.manager.send_to_control_room,
        ):
            send.side_effect = ConnectionError("private transport detail")
        with self.assertLogs(self.service.logger, level="WARNING") as logs:
            status, body = await self.post_session(identifier, "end")
        self.assertNotIn("private transport detail", str(logs.output))
        self.assertEqual(status, 200)
        self.assertEqual(body, {"message": "Emergency session ended", "session_id": identifier})
        ended = self.storage.rows[identifier]
        self.assertEqual(ended["status"], "ended")
        self.assert_termination_notifications(ended)

        self.clear_notifications()
        for target in (identifier, "missing"):
            status, body = await self.post_session(target, "end")
            self.assertEqual(status, 404)
            self.assertEqual(body, {"detail": "Session not found or already ended"})
        self.assert_no_notifications()

    async def test_termination_isolates_failed_and_disconnected_sockets(self):
        identifier = (await self.create())["session_id"]
        await self.service.activate_session(identifier, "assigned")
        connections = load_source(
            "_connections", APP / "api" / "websocket" / "connection_manager.py",
        )
        sockets = connections.manager.active_connections
        failed = AsyncMock(side_effect=ConnectionError("private transport detail"))
        healthy = AsyncMock()
        unrelated = AsyncMock()
        # The assigned operator's chat socket is disconnected.
        sockets[f"session:{identifier}:user:synthetic-citizen"] = SimpleNamespace(send_json=failed)
        sockets[f"session:{identifier}:user:other"] = SimpleNamespace(send_json=unrelated)
        sockets[f"session:{identifier}:operator:other"] = SimpleNamespace(send_json=unrelated)
        sockets["control_room:offline"] = SimpleNamespace(send_json=AsyncMock(side_effect=OSError()))
        sockets["control_room:online"] = SimpleNamespace(send_json=healthy)
        with patch.object(self.service, "manager", connections.manager), self.assertLogs(level="WARNING"):
            self.assertTrue(await self.service.finish_emergency_session(identifier))
        self.assertEqual(self.storage.rows[identifier]["status"], "ended")
        failed.assert_awaited_once()
        healthy.assert_awaited_once_with(failed.await_args.args[0])
        unrelated.assert_not_awaited()

    async def test_fetch_existing_and_missing_session(self):
        row = await self.create()
        self.assertEqual(await self.service.fetch_session(row["session_id"]), row)
        self.assertIsNone(await self.service.fetch_session("missing"))
        self.repository.get_session.assert_any_await("missing")

    async def test_list_wrappers_delegate_and_follow_lifecycle(self):
        self.assertEqual(await self.service.fetch_waiting_sessions(), [])
        self.assertEqual(await self.service.fetch_active_sessions(), [])
        row = await self.create()
        self.assertEqual(await self.service.fetch_waiting_sessions(), [row])
        active = await self.service.activate_session(row["session_id"], "synthetic-operator")
        self.assertEqual(await self.service.fetch_waiting_sessions(), [])
        self.assertEqual(await self.service.fetch_active_sessions(), [active])
        await self.service.finish_emergency_session(row["session_id"])
        self.assertEqual(await self.service.fetch_active_sessions(), [])
        self.repository.get_waiting_sessions.assert_awaited()
        self.repository.get_active_sessions.assert_awaited()

    async def test_acceptance_uses_confirmed_identifiers_and_omits_private_fields(self):
        confirmed = {
            "session_id": "stored-session",
            "operator_id": "assigned-operator",
            "citizen_id": "stored-citizen",
            "status": "active",
            "initial_message": "private synthetic message",
        }
        self.repository.claim_waiting_session.return_value = confirmed
        result = await self.service.activate_session("requested-session", "requested-operator")
        self.assertEqual(result, confirmed)
        self.assert_acceptance_notifications(confirmed)

    async def test_same_operator_retry_does_not_notify_twice(self):
        identifier = (await self.create())["session_id"]
        self.clear_notifications()
        active = await self.service.activate_session(identifier, "operator")
        self.assertIsNone(await self.service.activate_session(identifier, "operator"))
        self.assert_acceptance_notifications(active)

    async def test_delivery_exceptions_keep_assignment_and_attempt_both_destinations(self):
        for destination in ("send_to_user", "send_to_control_room"):
            with self.subTest(destination=destination):
                identifier = (await self.create())["session_id"]
                self.clear_notifications()
                send = getattr(self.manager, destination)
                send.side_effect = RuntimeError("private transport detail")
                with self.assertLogs(self.service.logger, level="WARNING") as logs:
                    active = await self.service.activate_session(identifier, "operator")
                send.side_effect = None
                self.assertNotIn("private transport detail", str(logs.output))
                self.assertEqual(active["status"], "active")
                self.assertEqual(active, self.storage.rows[identifier])
                self.assert_acceptance_notifications(active)

    async def test_disconnected_citizen_still_allows_activation_and_queue_refresh(self):
        identifier = (await self.create())["session_id"]
        connections = load_source(
            "_connections", APP / "api" / "websocket" / "connection_manager.py",
        )
        queue_socket = SimpleNamespace(send_json=AsyncMock())
        connections.manager.active_connections["control_room:operator"] = queue_socket
        with patch.object(self.service, "manager", connections.manager):
            active = await self.service.activate_session(identifier, "operator")
        self.assertEqual(active["status"], "active")
        self.assertEqual(active, self.storage.rows[identifier])
        queue_socket.send_json.assert_awaited_once()
        self.assertEqual(queue_socket.send_json.await_args.args[0]["type"], "emergency_accepted")

    async def test_failed_activation_write_returns_none_without_notification(self):
        row = await self.create()
        self.repository.claim_waiting_session.return_value = None
        self.clear_notifications()

        result = await self.service.activate_session(row["session_id"], "synthetic-operator")

        self.assertIsNone(result)
        self.repository.claim_waiting_session.assert_awaited_once()
        self.repository.get_session.assert_not_awaited()
        self.assertEqual(self.storage.rows[row["session_id"]], row)
        self.assert_no_notifications()


if __name__ == "__main__":
    unittest.main()
