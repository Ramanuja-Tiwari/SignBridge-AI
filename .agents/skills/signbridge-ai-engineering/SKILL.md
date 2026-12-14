---
name: signbridge-ai-engineering
description: Use for SignBridge AI ISL model research, webcam recognition debugging, landmark preprocessing, inference, continuous fingerspelling or translation.
---

Read root AGENTS.md and HANDOFF.md. Reconcile the AI implementation and research scripts with the historical results. Obtain approval before edits, model or large resource downloads, dependency changes, training or fine-tuning.

## Preserve isolated recognition

Trace `ai/preprocessing/landmark_extractor.py`, `include_preprocessor.py` and `ai/inference/include_predictor.py`. Preserve MediaPipe pose, left hand and right hand order (25 + 21 + 21 points), interleaved xy, missing-value interpolation and zero fill, 1920 by 1080 scaling and zero padding to float32 (1, 169, 134). Keep strict AI4Bharat INCLUDE Transformer checkpoint loading and deterministic evaluation. Isolate experiments from this path.

Protect the checkpoint, original clips and `research/results/include_evaluation.csv`. Inspect output destinations before running scripts. The evaluator targets that CSV. Use a separate approved output or skip the run. The handoff reports 11 correct selected clips across four classes. This does not establish general or live accuracy.

## Diagnose webcam failures

1. Record expected labels before scoring consented trials. Inspect start, end, reset and repeated end behavior for stale buffers. Compare the same raw frames offline with fresh and persistent tracking.
2. Measure actual FPS, duration, frame count, idle boundaries, missing pose and hand coverage, wrist assignment, mirroring and feature order. Separate extraction latency from classifier latency.
3. Change one factor at a time, including temporal sampling or segmentation. Retain failed trials and rejection reasons. Evaluate unseen signers separately. Avoid tuning on baseline clips, blindly dropping missing frames or treating softmax as calibrated confidence.

## Evaluate proposed capabilities

Prefer suitable pretrained models. Verify available weights, architecture, inputs, separate code/data/weight licenses, datasets, signer splits and metric definitions. Follow the [ISL-Fingerspelling project](https://kirandevraj.github.io/ISL-Fingerspelling/) for continuous spelling of names and places. Assess signer-independent character and word error rates. Evaluate continuous ISL-to-English translation separately for meaning preservation and invented details. Keep output as a candidate pending citizen confirmation and retain typed fallback.

## Acceptance criteria

Report reproducible conditions, sample counts, observed metrics, failures and the next testable hypothesis. Separate published, historical and newly measured results. Identify unavailable weights or unverified claims explicitly.
