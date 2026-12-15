"""Exercise the production connection manager with synthetic sockets only."""

from pathlib import Path
import runpy
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock


MODULE = runpy.run_path(str(
    Path(__file__).resolve().parents[1]
    / "apps" / "server" / "app" / "api" / "websocket" / "connection_manager.py"
))


class ConnectionManagerContractTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.manager = MODULE["ConnectionManager"]()
        self.event = {
            "type": "emergency_accepted",
            "session_id": "one",
            "operator_id": "assigned",
            "status": "active",
        }

    def add_socket(self, key):
        send = AsyncMock()
        self.manager.active_connections[key] = SimpleNamespace(send_json=send)
        return send

    async def test_citizen_notification_requires_exact_session_and_user(self):
        citizen = self.add_socket("session:one:user:owner")
        others = [
            self.add_socket("session:one:user:other"),
            self.add_socket("session:two:user:owner"),
            self.add_socket("session:one:operator:assigned"),
            self.add_socket("control_room:assigned"),
        ]
        await self.manager.send_to_user(self.event, "one", "owner")
        citizen.assert_awaited_once_with(self.event)
        for send in others:
            send.assert_not_awaited()

    async def test_failed_queue_socket_does_not_block_other_control_rooms(self):
        failed = self.add_socket("control_room:offline")
        failed.side_effect = ConnectionError("private transport detail")
        assigned = self.add_socket("control_room:assigned")
        another = self.add_socket("control_room:another")
        citizen = self.add_socket("session:one:user:owner")
        chat = self.add_socket("session:one:operator:assigned")

        with self.assertLogs(MODULE["logger"], level="WARNING") as logs:
            await self.manager.send_to_control_room(self.event, best_effort=True)

        self.assertNotIn("private transport detail", str(logs.output))
        for send in (failed, assigned, another):
            send.assert_awaited_once_with(self.event)
        citizen.assert_not_awaited()
        chat.assert_not_awaited()

    async def test_creation_keeps_existing_control_room_error_behavior(self):
        failed = self.add_socket("control_room:offline")
        failed.side_effect = ConnectionError()
        with self.assertRaises(ConnectionError):
            await self.manager.send_to_control_room({"type": "emergency_created"})
