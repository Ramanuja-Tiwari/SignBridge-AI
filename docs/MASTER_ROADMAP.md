# SignBridge AI — Master roadmap

**SignBridge AI: Intelligent Emergency Communication System for Deaf Individuals Using Dynamic Indian Sign Language Recognition**

BIET, JNTUH · CSM-B · Group 11 · 2026–27

Decision record · 17 December 2026 · Baseline `codex-development` at `ce5abfe`

The immediate goal is for a Deaf person holding a phone in one hand to request assistance and communicate even when signing, typing, camera positioning or AI inference fails. **Continuous dynamic Indian Sign Language (ISL) to natural English translation remains a major project objective.** A citizen can choose how to communicate and can always decline recognition.

This is a simulated emergency prototype. Use test identities, synthetic messages and loopback services only. A saved request, connected chat, accepted session and verified rescue are separate events. No real emergency service or family is contacted.

**18 December 2026.** Phase 2.11 implemented the approved SOS, retry API and internal database contracts. Phase 2.11.1 and 2.11.2 are implemented. The owner accepted and froze the visual design. Prior verification covered 64 automated tests, 17 simulated browser workflows and eight viewport sizes. Physical-device accessibility, live database concurrency and the cause of one delayed operator update remain open. See [HANDOFF.md](../HANDOFF.md) for evidence and the [original plan](PROJECT_PLAN.md) for the translation objective.

## Two tracks, independent releases

| Track | Next bounded work | Subsequent milestones | Release condition |
|---|---|---|---|
| A · Adaptive AI | A1 after the 2.11 platform slice. Characterize and address worker overload, then compare the smallest justified pretrained set. | A2 validate one-handed vocabulary with Deaf ISL users and specialists. Test adaptive visual inputs and frozen features. A3 evaluate continuous natural ISL translation and optional fingerspelling. | Each capability needs evidence on unseen signers and owner-led device trials. An unsuccessful capability stays experimental. |
| B · Emergency platform | Implemented B1 / Phase 2.11 one-tap simulated SOS, accurate acknowledgement, safe retry and accessible communication. | B2 authentication, ownership, durable messages and recovery. B3 permissioned location and medical profile, human-assisted live video. B4 control-room decision support, response teams, verified outcomes and mock family notifications. | An end-to-end demonstration must work with the AI process absent and camera permission denied. |

Track B never imports a research worker or waits for a recognition score. A1 can proceed against approved local controls while B2 continues, even if phone validation or a model permission is pending. A blocked checkpoint comparison stays pending while work on existing assets continues. Review both tracks at each milestone. Only explicitly validated features enter the shared application.

## Architecture and trust boundaries

1. **Citizen.** Keep the Operational Response React/TypeScript interface. Submit the minimal request first. Description is optional. Typed text and accessible presets remain available independently of camera, GPS, medical records, sign translation and interpreter availability.
2. **Platform.** FastAPI/Pydantic and MongoDB/Motor own the request and its `waiting → active → ended` lifecycle. An open session can also end from waiting. REST provides the authoritative record. WebSockets deliver live events. Reconcile state after missed events. Preserve the control room's exact-session claim and end operations.
3. **Optional assistance.** Future local recognition emits a time-bounded draft with model version, observed input quality, uncertainty and provenance. Show it to the citizen to edit, confirm or reject. Keep original predictions separate from confirmed text. Operators verify meaning. No inferred medical facts, identity, location, priority or assignment. A human interpreter and typed or preset communication remain alternatives.
4. **Sensitive context, later.** Authenticate REST and WebSocket principals, enforce roles and per-session access, validate origins and payloads, remove private logging and address abuse before sensitive use. Separate consent for location with age and accuracy, selected medical fields, live video and any future retention. Revocation stops further sharing. Protect any later evidence with scoped access, encryption, audit and retention controls. The current camera is a local preview.
5. **Coordination, later.** Keep incident and per-team assignment states separate from chat. The control room authorizes simulated assignments, handles declines, timeouts and reassignment, and verifies the outcome against responder reports. A conflicting or missing report blocks success notification. Recheck contact consent and deduplicate mock family notifications per verified outcome and recipient. Ending chat or receiving a team acknowledgement cannot establish rescue.

## Phase 2.10 closure

**Practical webcam validation failed.** The owner reported only `b` in manual mode, no usable automatic candidate and controls that appeared unresponsive. The earlier protocol still says “Awaiting owner validation”. It is a preserved pre-trial artifact. Phase 2.10.1 added diagnostics. Neither milestone establishes practical recognition.

- Three licensed segmented controls matched an independent reconstruction, offline inference and the spawned streaming recognizer for equivalent input windows. Two automatic trials required synthetic quiet tails. There is no independent continuous temporal ground truth.
- Reframing reduced scores, sometimes to all-blank CTC. The 29.97 FPS diagnostic replay saturated the queue. Slower delivery preserving source timestamps succeeded. A full queue can discard the manual end marker with zero image drops. Automatic review can discard the next onset. These are distinct failure modes. The owner's exact cause remains unresolved.
- Leave the [six untracked files](../HANDOFF.md#research-inventory) in place. Review the platform using only the paths below. Keep separate change lists for documentation, application code and experimental AI. Never sweep untracked files into a platform review. Any later research-only commit or worktree requires a separate owner decision. No moving, deleting or staging research artifacts.

## Phase 2.11 implementation proposal

**One user journey.** Tap SOS with an empty description. Receive a saved session ID even if live notifications fail. The operator finds that same request, accepts it, opens chat, receives a quick message and typed message, replies and ends the session. Camera and research processes can stay off throughout.

### Source plan

Historical Phase 2.11 plan, implemented under approvals A, B and C. The two later UI milestones extended the frontend scope.

| Existing path to modify | Planned change |
|---|---|
| `apps/user-app/src/App.tsx` | Put SOS and its persistent receipt before optional details and camera. Use a synchronous submission lock, separate status announcements, explicit retry and reconnect, guarded socket cleanup, typed chat and preset controls. Preserve manual session join. |
| `apps/user-app/src/App.css` | Preserve palette, typography and cards. Use a thumb-reachable primary action, wrapping controls at least 44 × 44 CSS pixels, visible keyboard focus, text alongside color and narrow-screen layouts without overlap. |
| `apps/control-room/src/App.tsx` | Reconcile the queue on open and manual refresh, plus a proposed 15-second safety refresh while visible. Prevent overlapping or stale responses from replacing newer state. Keep selected active chat, drafts, operator reply, acceptance and ending intact. Remove queue payload logging. |
| `apps/server/app/api/routes/sessions.py` | Keep existing routes. Remove creation payload debug prints. With separate API approval, validate the optional retry key and map replay, conflict and validation outcomes. |
| `apps/server/app/services/session_service.py` | Preserve trimming and UUID session IDs. Distinguish first insert from replay. Isolate the two notification destinations after persistence, with bounded waits and redacted failures. Do not notify on replays. |
| `apps/server/app/repositories/session_repository.py` | With storage approval, insert and reconcile keyed requests atomically using the existing collection. Keep unkeyed creation and all public projections compatible. |
| `apps/server/app/api/websocket/connection_manager.py` | Preserve ordinary send semantics. Add an opt-in bounded best-effort path for creation broadcasts so one broken socket cannot suppress healthy recipients. |
| `tests/test_session_repository_contract.py` | Add keyed creation, concurrency, conflicting replay, projection and legacy document cases. |
| `tests/test_session_service_contract.py` | Cover persistence failure, first receipt, replay after activation or termination, notification isolation and unchanged event payloads. |
| `tests/test_connection_manager_contract.py` | Retain default error propagation coverage. Exercise creation's explicit best-effort mode with failed, stalled and healthy sockets. |

| New path required after approval | Purpose |
|---|---|
| `apps/user-app/src/emergencyRequest.ts` | Small typed state transitions, action guards, immutable request snapshot, retry-key lifecycle and preset text. No state library. |
| `apps/user-app/tests/emergencyRequest.test.mjs` | Node built-in tests for state transitions, duplicate taps, retries, stale callbacks, preset and typed message handling. |
| `tests/test_session_creation_contract.py` | Route-level contract tests with synthetic requests and mock persistence. Verify status mapping and response privacy without starting the application or connecting to a database. |

Keep camera components, models, research scripts, auth endpoints, JWT/password handling, existing environment files, dependency manifests and lockfiles unchanged. No new service or library is proposed. If another path becomes necessary, identify it before extending scope.

### Interaction and recovery

- **Submission** moves from ready to submitting, then saved with ID, rejected before creation, or outcome unknown. Acquire the lock before awaiting anything. Do not show a second create action for the same open request. On an invalid description, preserve it and allow correction or explicit submission without text. Never silently truncate.
- **Retry** freezes the test citizen, normalized description and random key on first tap. A timeout, malformed success, disconnect or server error can occur after a write. Show “Request status unknown” and offer an explicit same-key retry. Never silently generate a fresh key. Keep only the pending key, synthetic identity, whether text was supplied and acknowledged session ID in tab-scoped storage. Keep message content in memory. After reload, recover a known ID by GET. If text is needed for a pending retry, ask for the same text again. On conflict, stop and reconcile with the operator. If storage is unavailable, disclose the limit of in-memory recovery. A lost tab or different device cannot guarantee recovery. Provide a deliberate new-request action for a separate emergency.
- **Chat** moves independently through disconnected, connecting, connected and reconnecting. A failed GET or socket cannot erase a receipt. Reconnect by session ID without POST. Reconcile REST state after opening, ignore old callbacks and never reopen an ended session. A socket connection alone does not imply operator acceptance.
- **Messages** use the current `{"text":"…"}` payload. Offer labelled presets such as “I need medical help”, “I am in danger” and “I need an ISL interpreter”. A tap selects an editable draft. Preserve unfinished typed text and require a deliberate send. Show unsent text on failure. Warn when the operator has not joined. Do not automatically replay messages or claim receipt without an acknowledgement. Confirm actual arrival on the operator screen in testing.
- **Notification failure** never converts an acknowledged write into an application rejection. Bound both broadcasts independently, attempt healthy recipients even when another fails and keep the queue recoverable by REST. A failed write emits no creation event. Recovery by refresh depends on the existing 100-record queue limit. Pagination and guaranteed delivery remain later work.

### Contract decisions

The owner approved both contracts. The table records the original design and compatibility requirements.

| Decision | Proposed contract | Compatibility and limits |
|---|---|---|
| API | Add optional `Idempotency-Key` UUIDv4 header on `POST /sessions/`. Keep `citizen_id` and optional `initial_message`. Return 201 on first insert and 200 with the same public session in its current state on an identical replay. Return 409 on same-key changed content and 422 on malformed key or description exceeding the existing 1,000-character limit after trimming. Retain 400 for blank citizen ID. | Existing keyless clients still receive 201 on valid creation. No new endpoint, response fields or WS message types. A key is never proof of identity. |
| Database | For keyed inserts only, propose a versioned string Mongo `_id` derived from SHA-256 of an unambiguously encoded tuple of operation, scoped test identity and retry key. Keep the public `session_id` as a separate server UUIDv4. | This changes the internal ID type for new keyed documents. Review collection validators and consumers before approval. Legacy ObjectIds remain untouched. No new field, collection, index, backfill or migration proposed. |

On the proposed storage path, use one insert protected by the existing unique `_id`. On duplicate key, look up the exact scoped record, compare normalized content and exclude `_id` from the response. Never turn an unrelated write error or missing record into success. Retain the same key for uncertain results. Deduplication lasts for the record's lifetime and requires reuse of the same key. Independent requests from different tabs are outside that guarantee. Replace claimed identity with authenticated ownership before wider use.

New indexes, live database operations, dependency installations and external exposure require separate approval. Use the loopback simulation for platform testing.

### Implementation order and acceptance

1. Freeze the existing event and session contracts in tests. Implement notification isolation and confirm the request survives partial delivery failure.
2. Once both contracts are approved, add server deduplication and response mapping. Verify concurrent retries in mocks and later against a separately approved disposable database. Simulate response loss after insertion.
3. Connect the mobile interaction and queue reconciliation. Check duplicate input before React rerenders and stale socket events after reconnect. Preserve refresh, manual join, waiting/active tabs and operator selection.
4. Run backend `unittest` discovery for `test_session*.py` and `test_connection*.py` with the server environment. Run `node --test tests/emergencyRequest.test.mjs` from the citizen app. Run lint, local TypeScript checks and production builds in both apps with existing tools. No automatic installations.
5. Conduct the following **owner-led simulated trial** with separate citizen and operator views. Record only synthetic trial IDs, observations, timings and pass/fail in approved notes. Keep failed attempts. Do not record participants.

| Trial | Required observation |
|---|---|
| Cold start, no AI, camera off, unavailable or denied, blank description | One thumb tap creates a waiting session and displays its returned ID. No permission prompt is required. Repeat with a description. |
| Fast repeated taps, keyboard activation, concurrent identical requests, lost response and retry | One stored request and one first-create notification attempt per destination for the key. Same ID on retry. A conflicting body creates nothing. |
| Offline, timeout, rejected request and failed database insert | Clear distinction between rejected, unknown and saved. No invented acknowledgement. No event for a failed insert. |
| Broken notification socket, stalled recipient or missed event | Receipt still returned. Healthy recipients still attempted. Operator can recover the exact request by refresh and accept it once. |
| Chat unavailable after creation, then reconnected | Receipt remains visible. Reconnect to the same session. Preserve unsent text. No second POST. |
| Preset, typed message and reply | Operator verifies the exact session, description and both texts. Citizen sees the reply. A different session receives none. |
| End during reconnect or delayed acceptance | Both views agree on ended. No stale reactivation, rescue claim, assignment or notification to family. |
| One-handed device use and accessibility | Owner checks a physical phone under approved conditions, plus narrow/wide layouts, text zoom, keyboard focus, screen-reader status, no color-only feedback and no dependency on sound. |

**Proposed measurements.** Count attempts, saved records, duplicate IDs, unknown outcomes, failures, time to receipt and time to operator-verified communication. Require zero duplicate records per key, false success messages and unintended actions. All connected no-AI, no-camera and blank-description cases must succeed. Report p95 receipt time against the proposed 3-second target and the fraction of fallback messages completed within 15 seconds against 95%, with sample counts and network conditions. Report small samples as pilot evidence. Visual acceptance is recorded. Field measurements and physical-device acceptance remain open.

## A1 — Bounded AI investigation after Phase 2.11

1. **Worker reliability first.** Compare ordinary and instrumented streaming on the same approved source timestamps. Isolate capture, queue delay, inference, diagnostic overhead and review pauses. Measure p50/p95 latency, queue high-water mark, accepted, processed, discarded and skipped frames, and end-marker loss. Evaluate bounded scheduling and reliable manual completion without changing checkpoint inputs or silently dropping parts of a sign. Require visible overload reporting and an intact manual sequence before judging model quality.
2. **Freeze the comparison.** Use the existing INCLUDE model and approved 11 clips across doctor, hospital, medicine and police as regression controls. Compare identical source windows using each model's own documented pose order, normalization and sampling. Keep INCLUDE at 134 xy features and 169 padded frames. Historical webcam summaries are evidence only. Do not treat the small controls as a new generalization benchmark.
3. **Acquire selectively.** Check the [OpenHands checkpoint catalog](https://openhands.ai4bharat.org/en/latest/instructions/models.html) and [project](https://github.com/AI4Bharat/OpenHands). Verify separate code, data and weight permissions, provenance, exact configuration, size, hash, safe loading and environment compatibility. Request approval for the smallest first experiment, one INCLUDE-trained ST-GCN checkpoint. Compare SL-GCN next only if the adapter is sound and the comparison remains useful. Add LSTM only to resolve a measured latency question. Report unavailable candidates explicitly. No blanket acquisitions.
4. **Reuse features.** Compare frozen embeddings from an approved encoder using nearest exemplars without training the backbone. Hold out participants and keep paired derivatives together. Defer this arm if independent examples are insufficient. Only consider an approved lightweight classifier after documenting a persistent deficit. No training from scratch.
5. **Test practical limits.** With Deaf ISL reviewers, validate natural one-handed variants and essential facial cues before scoring them. Never simulate a missing hand or infer a two-handed sign from an incomplete view. Assess stable signer crops, visibility masks, shoulder-relative coordinates and timestamp sampling in separate adapters. Compare normal and phone-held signing, lighting, angles, partial visibility, shake, slow/fast signing, unknown signs and ordinary movement across signers. Report per-sign precision, recall, missed detections, false suggestions per minute, abstentions and end-to-end latency. Preserve raw drafts and corrections separately where explicitly authorized.
6. **Keep translation active.** Review [FDMSE-ISL access](https://cs.rkmvu.ac.in/~isl/isl-dataset/) for side views and signer splits and [ISLiM](https://aclanthology.org/2026.wslp-1.3/) for mobile translation artifacts and permissions. No applications, uploads or downloads under this plan. Assess semantic fidelity with Deaf reviewers, including negation, urgency and locations, before offering continuous translation. Fingerspelling remains optional support for names and identifiers.

**Rollback.** Keep research and platform changes independent. Before any reversal, check for subsequent edits. For this documentation pass, reverse only the new handoff hunks and remove the new roadmap only if still unchanged and authorized. Future source changes should be reversible in their reviewed slices. Preserve keyed records and replay compatibility if a client rollout is paused. Never reset the worktree or remove datasets to roll back a feature.
