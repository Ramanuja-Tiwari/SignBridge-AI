"""Exercise the production connection manager with synthetic sockets only."""

import asyncio
from pathlib import Path
import runpy
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, patch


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

    async def test_best_effort_creation_bounds_each_destination(self):
        async def stall(_message):
            await asyncio.Event().wait()

        for group in ("control_room:", "session:one:user:"):
            self.add_socket(group + "slow").side_effect = stall
            self.add_socket(group + "offline").side_effect = ConnectionError("private")
            healthy = self.add_socket(group + "available")
            unrelated = self.add_socket("session:two:user:other")
            event = {"type": "emergency_created"}
            with patch.dict(MODULE["_notify"].__globals__, NOTIFY_TIMEOUT=0.05), \
                    self.assertLogs(MODULE["logger"], level="WARNING") as logs:
                call = (self.manager.send_to_control_room(event, best_effort=True)
                        if group == "control_room:" else
                        self.manager.send_to_session(event, "one", best_effort=True))
                await asyncio.wait_for(call, 1)
            healthy.assert_awaited_once_with(event)
            unrelated.assert_not_awaited()
            self.assertNotIn("private", str(logs.output))

    async def test_creation_keeps_existing_control_room_error_behavior(self):
        failed = self.add_socket("control_room:offline")
        failed.side_effect = ConnectionError()
        with self.assertRaises(ConnectionError):
            await self.manager.send_to_control_room({"type": "emergency_created"})
