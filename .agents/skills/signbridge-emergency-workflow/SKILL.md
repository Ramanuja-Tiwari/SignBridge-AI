---
name: signbridge-emergency-workflow
description: Use for SignBridge AI emergency triage, simulated dispatch, response-team coordination, rescue outcomes, evidence recording or verified family notifications.
---

Read root AGENTS.md and HANDOFF.md. Trace current citizen SOS, operator queue, chat and session termination. Treat responder coordination, incident records, synchronized evidence and family notifications as proposed until verified. Obtain approval before edits and separate authorization for architecture or database changes. Label services as prototypes and notifications as simulated. Never initiate real dispatch or SMS or claim an official integration without authorized interfaces.

## Map the workflow

1. Preserve typed and quick SOS. Distinguish reported facts, permitted location, AI suggestions and citizen confirmations. Let the control room review priority and select medical, fire, police or disaster rescue teams. AI cannot authorize assignments.
2. Track each team's assignment separately from the incident and communication session. Specify authorized actors, prerequisites and timestamps for acknowledgment, decline, travel, arrival, rescue progress and outcome report. Handle multiple teams, timeout, escalation, reassignment, cancellation, partial or failed rescue and duplicate updates. Ending chat cannot establish rescue.
3. Require control-room review of responder evidence and verification of a satisfactory outcome before triggering family notification. Resolve conflicting reports first. Never invent outcomes, medical facts or destinations.
4. Use registered contacts with current consent. Recheck consent before sending or retrying. Deduplicate by incident, verified outcome event and contact using a durable unique key. Track queued, delivered and failed mock attempts separately. Keep incident closure independent of delivery. Share only authorized verified facts.

## Protect evidence

Require consent and visible recording status. Synchronize protected video, timestamped transcript versions, corrections, confirmations, messages and responder events on the incident timeline. Store large media separately from MongoDB metadata. Specify encrypted transport and storage, scoped access, audit records and retention controls. Family notification grants no automatic media access. Exclude public links and raw recordings.

## Acceptance criteria

Trace a multi-team incident and a failure path using synthetic data or a clearly labeled design walkthrough. Show who can authorize each transition and how unverified reports, withdrawn consent and retries prevent inappropriate or duplicate notifications. Distinguish proposed controls from tested behavior.
