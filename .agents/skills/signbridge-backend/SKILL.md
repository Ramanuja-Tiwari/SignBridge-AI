---
name: signbridge-backend
description: Use for SignBridge AI FastAPI routes, MongoDB persistence, authentication, role and ownership enforcement, REST contracts or WebSocket communication.
---

Read root AGENTS.md and HANDOFF.md. Inspect before proposing edits and obtain approval. Require explicit approval for breaking contracts, migrations, database writes or architecture changes. Keep tests on approved isolated development data with synthetic users.

## Trace the actual contract

Start at `apps/server/app/main.py`. Check direct router registration and WebSocket registrations alongside `api/routes`, `api/websocket` and dependencies. Trace services, repositories, models, Pydantic schemas and collection names from source. Inspect settings names without exposing values. Compare client calls, event payloads, IDs, status codes, timestamps and Mongo ID serialization with the handoff. The citizen socket uses `/ws/user/{session_id}/{user_id}`.

## Change and verify

- Preserve JWT, password hashing and existing login and identity contracts. Verify enforcement independently for REST and sockets. Treat path IDs and frontend test IDs as claims. Bind actions to the authenticated principal, authorized role and session ownership or assignment. Check access before subscriptions, reads and mutations.
- Validate requests, responses and socket events against both clients. Preserve asynchronous FastAPI and Motor calls, explicit errors and disconnect cleanup. Check concurrent activation and repeated termination for conflicting updates or duplicate events.
- Keep communication states `waiting`, `active` and `ended` distinct from proposed incident and team assignment lifecycles. Present additive schema and API designs for review before implementation.

## Acceptance criteria

Exercise creation with an initial message, queue visibility, activation, citizen typed and quick messages, operator replies and termination. Verify unauthorized, wrong-role and cross-session attempts cannot read or mutate protected state. Report contract differences, checks performed and enforcement gaps.
