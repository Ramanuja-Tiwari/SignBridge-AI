# SignBridge AI — development handoff

## Project and status

**SignBridge AI: Intelligent Emergency Communication System for Deaf Individuals Using Dynamic Indian Sign Language Recognition**

BIET, JNTUH, CSM-B, Group 11, 2026–27. Local root `C:\Users\raman\OneDrive\Desktop\project\signbridge`. Preserve the continuous dynamic ISL-to-English objective and the [original project plan](docs/PROJECT_PLAN.md).

**18 December 2026.** Phases 2.11 through 2.11.2 are implemented. The owner accepted the visual design and froze the citizen and operator interfaces. Phase 2.12 begins in local AI research. See the [master roadmap](docs/MASTER_ROADMAP.md).

## Working baseline

- **Platform.** One-tap SOS accepts an empty description. Editable presets and typed messages work independently of Signing. The citizen sees the saved reference and chat connectivity separately. The operator can reconcile the queue, accept, reply and end communication.
- **Reliability.** A scoped retry key recovers the original session after a lost response. Post-insert notification failures are isolated. Queue refresh reconciles by session ID. Chat delivery and history still lack durable acknowledgements.
- **Verification.** Phase 2.11.2 passed 64 automated tests and 17 simulated browser workflows. One operator update arrived through queue refresh after a delay of unknown cause. Live MongoDB concurrency, physical-device and assistive-technology trials remain open. Local evidence: `C:\SignBridgeData\Phase2112-Review-20261218\Review.html`.

- **Security.** Registration, login and identity endpoints exist. Session routes and socket subscriptions do not enforce authenticated ownership in the reviewed code. IDs in paths and request bodies are claims. Demo IDs, debug payload logging and loopback URLs remain. Use synthetic identities and messages only. No public backend, real dispatch or family contact. No sensitive profile, GPS, media or real emergency data.
- **Track A.** Reuse the existing pose extractor, strict CPU inference, bounded research worker, diagnostic probes and contract tests in isolation. Both webcam approaches failed practical use. No AI is connected to SOS creation. The next bounded [AI comparison](docs/MASTER_ROADMAP.md#a1--bounded-ai-investigation-after-phase-211) can proceed alongside platform security work after the 2.11 implementation slice.

## Existing contracts

- REST auth uses `POST /auth/register`, `POST /auth/login` and `GET /auth/me`. The main application directly registers the session router and WebSocket paths.
- `POST /sessions/` currently accepts `citizen_id` and optional `initial_message`. A blank ID is rejected. Trimmed empty text becomes null. The session model allows up to 1,000 characters. First creation returns 201. An optional UUIDv4 `Idempotency-Key` scopes retries to the claimed citizen. Identical replay returns the existing public session and 200, conflicting content returns 409 and an invalid key returns 422. Keyed documents use a deterministic internal ID.
- `GET /sessions/waiting`, `GET /sessions/active` and `GET /sessions/{session_id}` support queue refresh and lookup. `POST /sessions/{session_id}/activate` takes `operator_id`. An unsuccessful claim returns 409. `POST /sessions/{session_id}/end` returns 404 for absent or already ended sessions.
- WebSockets use `/ws/control-room/{operator_id}`, `/ws/operator/{session_id}/{operator_id}` and `/ws/user/{session_id}/{user_id}`. The citizen supplies the citizen ID as `user_id`. Keep `{"text":"…"}`, `connection`, `citizen_message`, `operator_message`, `emergency_created`, `emergency_accepted` and `emergency_ended` compatible. The control room reloads session details over REST.
- MongoDB collection `emergency_sessions` exposes `session_id`, `citizen_id`, `operator_id`, `initial_message`, `status`, `created_at`, `connected_at` and `ended_at`. Keep private `_id` out of responses. Keep `waiting`, `active` and `ended` separate from future incident and rescue outcomes.

## Environment

- Local API `http://127.0.0.1:8000`, sockets `ws://127.0.0.1:8000`, citizen 5173 and operator 5174. A separate phone's loopback points to itself. External network changes require separate approval. Do not expose the unauthenticated backend.
- Manifest and lock review on 17 December 2026 found citizen React/React DOM 19.2.8, TypeScript 6.0.3 and Vite 8.2.0 in the lock. Control room locks React/React DOM 19.3.1, TypeScript 6.0.3 and Vite 8.3.5. Local Node 22.23.2 and npm 10.9.8. Both apps list dev, build, lint and preview with no test script. Use `npm.cmd` where PowerShell blocks the npm script shim. Keep all locks and environments unchanged.
- Backend settings names in `apps/server/app/core/config.py` are `APP_NAME`, `APP_VERSION`, `DEBUG`, `HOST`, `PORT`, `MONGODB_URI`, `DATABASE_NAME`, `JWT_SECRET_KEY`, `JWT_ALGORITHM`, `ACCESS_TOKEN_EXPIRE_MINUTES` and `CORS_ORIGINS`. The current application lists local CORS origins directly. Never print settings values or edit secrets. Preserve separate server and research interpreters. No database access or server startup during this review.

## AI implementation
Pretrained-first, not training from scratch. Official https://github.com/AI4Bharat/INCLUDE; dataset https://zenodo.org/records/4010759; metadata https://huggingface.co/datasets/ai4bharat/INCLUDE. Upstream clone `research/INCLUDE/`. Full INCLUDE no-CNN Transformer Small checkpoint URL from pretrained_links.json: https://api.wandb.ai/files/abdur-ai4bharat/include-no-cnn/2kuznb3t/augs_transformer.pth. Local `research/checkpoints/include_no_cnn_transformer_small.pth` (46,230,805 bytes reported); no trusted checksum verified. Label map `research/INCLUDE/label_maps/label_map_include.json`, 263 classes. Verify code/data/weight licenses separately; dataset noncommercial share-alike reported.

- `ai/preprocessing/landmark_extractor.py`: MediaPipe Pose/Hands, BGR→RGB, 25 pose + 21 left + 21 right points, interleaved xy, 134 float32 features, missing NaNs. Single hand closest pose wrist 15/16; two hands summed wrist distance; reversed handedness fallback for unmirrored input. Mirror display only. Modern first25 pose and hand ordering are adaptations, not proven legacy-equivalent.
- `ai/preprocessing/include_preprocessor.py`: nonempty 2D 134 features, <=169 frames, no infinity, some finite hand coordinates. Pandas linear interpolation both directions, remaining NaNs zero; x*1920/y*1080; zero pad to 169; (1,169,134) float32. Per-coordinate fill differs from upstream group handling. Preserve baseline.
- `ai/inference/include_predictor.py`: hidden256, 4 heads, 2 layers, max position embeddings256; strict model state, CPU eval/inference_mode, softmax top-k, latency. Alias transformers.BertLayer from modeling_bert; weights_only=True with scoped NumPy safe globals. Original always-active functional dropout corrected via InferenceTransformer training flag. Max pooling, no attention mask as upstream.
- Research Python3.12.1, RTX3050 6GB/16GB RAM reported. CPU classifier adequate; landmark extraction bottleneck. Pylance extraPaths research/INCLUDE and research interpreter suggested, verify. No GPU/ONNX migration now.

## Research scripts and actual results
`research/scripts/`: test_include_model.py, test_landmarks.py, test_preprocessor.py, test_predictor.py, download_test_videos.py, test_video_prediction.py, evaluate_test_videos.py, test_live_recognition.py, test_model_robustness.py; record_gesture.py supplied, execution unconfirmed. RemoteZip HTTP Range selectively downloaded 11/13 clips rather than 56.8GB archives; missing doctor_02 MVI_8875 and medicine_02 MVI_8934. Preserve original clips and `research/results/include_evaluation.csv`.

| Clip | Correct label | Score % | Frames | Inference ms | Total ms |
|---|---|---:|---:|---:|---:|
| doctor_01.MOV | doctor | 69.59 | 68 | 17.91 | 3543.59 |
| doctor_03.MOV | doctor | 62.34 | 51 | 13.46 | 2684.98 |
| hospital_01.MOV | hospital | 97.04 | 69 | 13.57 | 3407.68 |
| hospital_02.MOV | hospital | 96.75 | 54 | 12.02 | 2961.80 |
| hospital_03.MOV | hospital | 97.23 | 56 | 12.67 | 2950.46 |
| hospital_04.MOV | hospital | 92.76 | 61 | 12.25 | 3129.99 |
| medicine_01.MOV | medicine | 80.49 | 63 | 13.38 | 3165.49 |
| medicine_03.MOV | medicine | 23.94 | 76 | 11.93 | 3746.68 |
| police_01.MOV | police | 62.00 | 49 | 11.97 | 2553.00 |
| police_02.MOV | police | 95.80 | 51 | 13.38 | 2599.51 |
| police_03.MOV | police | 97.99 | 52 | 12.37 | 2629.03 |

All top1/top5 correct; only 11 selected clips/four classes, not overall accuracy. Scores not calibrated. Hospital_01 synthetic robustness 11/12: original, shifts ±10%, scale 0.8/1.2/1.5, temporal 0.7/1.5 and combined passed; 2x frames failed. Single clip, not signer-independent validation.

## Practical validation and Phase 2.10 closure

**Failed practical validation.** Preserve the negative results and the controls. The owner reported `b` only in manual fingerspelling, absent automatic candidates and apparently inactive controls. Keyboard controls are state-dependent. Manual S/E bypasses localization. The historical protocol predates this report.

Earlier INCLUDE observations under the historical Phase 5.5.1 heading included cow, window and transportation at roughly 28–60% on 81–147 frames, missing hand detections, a rejected 14-frame take and a repeated E result of window at 42.95% on 137 frames. First inference took 106.4 ms and subsequent calls about 12–15 ms. Expected labels were not logged per attempt in that run. Keep these observations separate from the later labelled W1/W2 results. The previous recording proposal is superseded. Do not capture personal footage.

| Evidence already available | Interpretation |
|---|---|
| [INCLUDE diagnostics](research/results/include_diagnostics_phase_2_2.csv) | For two hospital trials, W1 predicted loud and W2 skirt. Any-hand coverage was 21.62% and 76.92%. None of 36 variants per trial recovered top-1 hospital. The current `recording_state.py` consumes the buffer on finish. Earlier repeated-E observations are historical. |
| [Phase 2.7 held-out summary](research/results/isl_fs_dense_heldout_summary.json) | 49 of 50 scored, one unsupported. Full-sequence CER 17.60%, exact 10/49, one held-out signer. Do not generalize to a population. |
| [Phase 2.8 diagnostics](research/results/isl_fs_dense_phase_2_8_diagnostics.json) and [Phase 2.9 localization](research/results/isl_fs_dense_localization_summary.json) | Prior comparisons used selected outcomes, segmented clips and synthetic boundaries. No independently annotated continuous webcam accuracy. |
| Phase 2.10.1 replay | Three full sequences, 280 frames, plus their matching first automatic windows agreed across independent reference, offline and streaming recognition. All returned `aims` for full `aiims`. Artificially widening `samruddhi` yielded 85 blanks despite correct delivery. |
| Overload and boundaries | Diagnostic replay at 29.97 FPS filled the queue. Slower delivery preserving source timestamps completed. A full queue can lose manual E without an image drop. One-candidate review can discard a new onset. Keep threshold 0.95, gap 0.3 s and minimum span 0.5 s as the baseline. |

No single cause for the owner's `b` result has been established. Historical checks included 229 targeted contracts, with 32 webcam and 24 localization contracts rerun after diagnostic work. These are engineering checks. No tests, inference, camera or personal recording ran during this documentation pass.

## Research inventory

All six files below were **untracked at the start**. Keep them in their current locations, outside the proposed Phase 2.11 application change list. Untracked files are absent from a fresh checkout. Do not rely on them at runtime or assume Git can recover them.

| File | Reusable work and boundary |
|---|---|
| [Webcam protocol](research/results/isl_fs_dense_webcam_protocol.json) | Paired prompts, negative controls and trial fields. Preserve its original pending status as history. |
| [Streaming worker](research/scripts/isl_fs_dense_streaming.py) | Ordered bounded queues, worker isolation, cancellation, manual interval handling and timing. Overload and interval transitions remain open. |
| [Webcam UI](research/scripts/isl_fs_dense_webcam.py) | Explicit start, optional crop, display-only mirror and cleanup. Keyboard research interface only. |
| [Webcam diagnostics](research/scripts/diagnose_isl_fs_dense_webcam.py) | Input comparison, tensor statistics, frame counters, scores, rejection reasons and raw CTC path. Instrumentation adds overhead. |
| [Synthetic smoke script](research/scripts/test_isl_fs_dense_webcam.py) | Exercises CPU models, manual handoff and shutdown on generated frames. |
| [Webcam contracts](tests/test_isl_fs_dense_webcam_contract.py) | Mocked camera, queue, timing, failure, control and cleanup checks. |

Preserve all checkpoints, approved recordings, manifests, result CSV/JSON files and environments. Review research separately by these six exact paths. Any future archival commit needs explicit owner authorization. Never use a broad add, clean, reset or stash to separate the work.

## Expanded product — required, not implemented
- Citizen account with family contacts (name, phone, relationship, notification consent), profile and SOS. Permission-based location, typed fallback. Guest SOS proposed, not approved as final; account required to store contacts.
- Live citizen video and synchronized continuous dynamic ISL-to-English candidate transcript at control room. Preserve raw recognition, timestamps, model/version, corrections and confirmed statements separately. Record authorized video/transcript for evidence, visible recording status, retention/access policy, encrypted transport/storage, audit access. Mongo metadata and protected media storage; WebRTC/MediaRecorder candidates, not existing dependencies. No public media links.
- Operator triage, communication, location, priority, assignment to appropriate team(s), acknowledgement, follow-up, escalation, reassignment and outcome verification. Existing session lifecycle independent of new incident/assignment states. AI never automatically dispatches or asserts medical facts.
- Proposed `apps/response-team/`: authenticated roles, team availability/specialization, assignment details, accept/decline, en route, arrived, rescue in progress, rescued/assisted/transferred, outcome report and control-room communication. Multiple teams per incident (medical, fire, disaster, police etc.). Handle no response, failed/partial rescue, cancellation and duplicate updates. Prototype responders only; no official integration.
- After satisfactory responder outcome verified by operator, automatically notify registered family contacts with consent. Verified facts only, destination if confirmed/authorized, incident reference. Mock adapter first; SMS provider not selected. Durable queue, idempotency, retries, delivery/failure status; enqueue is not delivery. Family evidence access scoped and authorized; no raw recordings by SMS. Closure independent of notification delivery.
- Complete incident timeline/archive: messages, video, transcript, assignments, responder reports, verification and notification audit. Role/ownership checks, minimum disclosure, no real data in tests.

## Remaining AI and integration roadmap

- Preserve the 263-class INCLUDE baseline. Its inputs permit one visible hand. A label alone cannot establish that a one-handed variant conveys the same meaning. Doctor, hospital, medicine and police exist. Help, pain, accident, ambulance, fire, emergency, water, danger and call are absent. The season label `fall` cannot represent injury.
- Resolve worker throughput separately from recognition accuracy. Compare INCLUDE with approved OpenHands ST-GCN, then SL-GCN if justified, LSTM for a latency question and frozen embeddings with independent exemplars. Require weight permission, provenance, safe inspection and specific approval before acquisition. Consider a small classifier only after demonstrating a remaining gap. No training from scratch.
- Ask Deaf ISL users and specialists to validate genuine one-handed forms, variants and facial cues. The [emergency dataset](https://data.mendeley.com/datasets/2vfdm42337/1) contains paired raw and cropped examples. Keep each pair in the same evaluation split. No collection or downloads approved here.
- Keep [ISL-FS-Dense](https://kirandevraj.github.io/ISL-Fingerspelling/) as optional spelling support. Local signer weights are present under CC BY-NC 4.0 research manifests. Maintain a separate continuous natural ISL translation track including iSign, ISLTranslate and ISLiM research, and investigate FDMSE-ISL access for viewpoint diversity.
- Measure signer-disjoint precision, recall, abstention, latency, false activations, translation fidelity and communication completion. Never promote a draft to a citizen statement without confirmation. Keep raw predictions distinct from verified facts.

## Design and gotchas
The accepted Clinical Calm citizen design and dark Operational Intelligence control room are frozen. The original Stitch export remains a historical reference. Keep the Signal Thread tied to observed session events. Continuous ISL-to-English is a research objective. No validated confidence thresholds.

Earlier bcrypt/passlib issue resolved; preserve versions. WS404 fixed by route registration. Windows venvs separate and not reliably portable. Git previously attempted to stage venv files (CRLF warnings); audit tracked assets/ignore rules. Never delete local assets to reduce Git size.

## Next action and owner validation

1. Review the exact staged platform paths for commit approval. Keep the six unfinished research files outside this commit.
2. Start Phase 2.12 with bounded worker delivery, approved replay controls and framing. Genuine one-handed emergency signs require independently verified forms and labelled examples.
3. Track authorization, durable chat, physical-device accessibility and practical recognition separately.
