---
name: signbridge-frontend
description: Use for SignBridge AI citizen, control-room or proposed response-team React UI work, including camera preview, accessible emergency communication and socket-driven views.
---

Read root AGENTS.md and HANDOFF.md. Inspect the affected app's package.json, lockfile, tsconfig files, App.tsx and styles before proposing edits. Obtain approval before writing. Verify React, TypeScript and Vite versions per app. Treat the responder portal, live video transmission and continuous transcript as proposed until verified.

## Preserve communication

- Trace `apps/user-app/src/hooks/useCamera.ts` and `components/camera/CameraView.tsx` alongside both apps' socket effects. Reuse existing components and typed payloads. Keep streams and sockets in refs, clean up listeners and tracks on exit, and handle permission results arriving after unmount.
- Preserve local preview, stop and restart, queue updates, session acceptance, chat and termination. Show loading, denial, camera unavailable, connection loss and reconnect states. Prevent stale sessions, duplicate listeners and misleading sent indicators. Keep typed and quick SOS controls usable without camera or AI. Clearly mark unsent messages offline.
- Follow the Operational Response palette and typography in HANDOFF.md. Keep the citizen view mobile-first and preserve operator queue, conversation and action context. Use reusable controls with keyboard access, visible focus, readable contrast, visual alerts and accessible status announcements. Never rely on sound or color alone.
- Label citizen text, AI candidates, confirmed statements and operator replies separately. Require deliberate confirmation before attributing AI output to a citizen.

## Acceptance criteria

Check narrow and wide layouts, keyboard navigation, visual alerts, camera denial and restart, network recovery and session cleanup. Verify scripts with `npm run` in each affected app. Where supported, run `npm run lint`, `npx --no-install tsc -b --pretty false` and `npm run build`. Report manual checks separately from build results and flag unavailable checks.
