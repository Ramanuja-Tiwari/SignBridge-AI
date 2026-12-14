---
name: signbridge-testing-security
description: Use for SignBridge AI regression and integration tests, security reviews, authorization checks and pre-commit verification.
---

Read root AGENTS.md and HANDOFF.md. Identify the changed behavior and inspect relevant scripts, fixtures, output paths and target settings before execution. Establish a baseline before edits when possible. Obtain approval before modifications. Use synthetic users and approved isolated test databases only. If isolation is uncertain, skip data-dependent checks and continue safe static review. Preserve baseline CSVs, clips, checkpoints and private data.

## Select relevant checks

- Trace citizen SOS through queue arrival, initial message, operator acceptance, two-way chat and termination. Check refresh, reconnect, concurrent acceptance and duplicate events.
- Exercise REST and WebSocket access with authorized synthetic identities and negative cases for missing identity, wrong role, wrong owner and ended sessions. Verify denied operations leave protected state unchanged and disclose no protected events.
- Check camera denial, cleanup, absent hand landmarks, rejected inputs and unavailable inference. Verify typed and quick fallback, visible errors and separation of AI drafts from confirmed statements.
- For proposed responder features, distinguish design checks from runnable tests. Cover assignment acknowledgment, invalid transitions, multiple teams, timeout and conflicting reports. Verify operator approval gates outcomes and mock notifications. Repeat events and retries, revoke consent and check for duplicate delivery.
- Check evidence permissions by role and incident, recording consent, transcript provenance and retention. Inspect logs, errors, diffs and fixtures for sensitive information without reproducing it.

## Acceptance criteria

Repeat comparable baseline checks after changes. Inspect `git status --short`, staged and unstaged diffs, new files and relevant `git diff --check` results. Flag regressions and unintended changes separately from pre-existing failures. Do not stage or commit.

Report **passed**, **failed**, **skipped** and **unverified** separately. Include commands or scenarios, observed outcomes, reasons for omissions and residual risks. Reserve passed for observed success. A historical result, static review or proposed test cannot establish runtime success.
