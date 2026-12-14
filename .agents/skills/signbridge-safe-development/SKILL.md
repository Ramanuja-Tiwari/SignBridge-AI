---
name: signbridge-safe-development
description: Use before changing existing SignBridge AI functionality or reviewing a development diff for scope, regression risk and reversibility.
---

## Establish the baseline

Read root AGENTS.md and HANDOFF.md completely. Treat handoff results as history and roadmap items as proposals until verified in source. For review requests, stay read-only and report findings with file locations.

1. Run `git branch --show-current`, `git status --short --branch` and `git show-ref --verify refs/heads/master refs/tags/signbridge-pre-codex-v1`. Preserve master and the backup tag. Flag missing refs, detached HEAD, protected branch work or overlapping edits before proceeding. Never switch branches or rewrite history to resolve a discrepancy automatically.
2. Inspect relevant staged and unstaged changes, callers, implementations, manifests, locks, registered routes and settings names. Keep credentials and private data out of output. Check destination paths for junctions or symlinks before writing. Preserve datasets, clips, evaluation results, checkpoints, virtual environments, node_modules, lockfiles and environment files.
3. Report discrepancies and propose one reversible change. Name affected files, current behavior, regression risks, baseline checks and rollback steps. Wait for edit approval under AGENTS.md. Require explicit approval for destructive operations, dependency or database changes, model downloads, training and architecture changes. Follow project prohibitions even when general edit permission exists.

## Verify and roll back

After approved edits, compare scoped diffs and untracked files with the initial inventory. Repeat relevant baseline checks. Give file-specific rollback instructions identifying only the new hunks to reverse and newly created files to remove after checking for subsequent edits. Preserve pre-existing user work. Never use reset or clean for rollback.

## Acceptance criteria

Account for every changed file, unchanged protected refs, test outcomes and remaining risks. Provide a rollback check that reproduces the original behavior. Leave commits, pushes and handoff edits for separate explicit authorization.
