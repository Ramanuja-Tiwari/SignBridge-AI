# SignBridge AI — development handoff

## Project and status
Official title: SignBridge AI: Intelligent Emergency Communication System for Deaf Individuals Using Dynamic Indian Sign Language Recognition. BIET, JNTUH, CSM-B, Group 11, 2026–27. Local root: `C:\Users\raman\OneDrive\Desktop\project\signbridge`. This is conversation-confirmed history, not a fresh checkout audit. Read AGENTS.md and reconcile actual files before edits.

## Working baseline
- React citizen/control-room apps, FastAPI, MongoDB session persistence, registration/login/me endpoints previously tested. Full auth enforcement not verified.
- Citizen creates emergency with optional initial description; operator receives queue notification, sees initial message, accepts/opens session; citizen typed and predefined messages, operator replies and termination confirmed. Waiting/active tabs, refresh and sidebar implemented. Message durability, ownership, concurrency and reconnect not verified.
- Citizen camera start/stop, permission, preview, restart, denial, refresh cleanup and coexistence with chat confirmed. No video transmission or recording yet. Frontend build not confirmed.
- AI checkpoint strict load, synthetic prediction, deterministic repeat scores, 134-feature landmark extraction and preprocessing tests passed. Authentic video evaluation 11/11. Live infrastructure works but recognition unreliable.

## Existing contracts
REST: POST `/auth/register`, POST `/auth/login`, GET `/auth/me`; POST `/sessions/`, GET `/sessions/waiting`, GET `/sessions/active`, GET `/sessions/{session_id}`, POST `/sessions/{session_id}/activate`, POST `/sessions/{session_id}/end`.

WS: `/ws/control-room/{operator_id}`, `/ws/operator/{session_id}/{operator_id}`, `/ws/user/{session_id}/{citizen_id}`. Historical citizen sends `{ "text": ... }`; receives `connection`, `operator_message`, `emergency_accepted`, `emergency_ended`. Inspect actual event payloads before edits.

Session fields: session_id, citizen_id, operator_id, initial_message, status, created_at, connected_at, ended_at; waiting/active/ended. Test IDs citizen_test_001 and operator_test_001 are not authenticated identities. Mongo `_id` serialization fixed. API http://127.0.0.1:8000, WS ws://127.0.0.1:8000; citizen 5173, operator 5174. Commands/versions in AGENTS.md.

## Environment
Backend `.env` in `apps/server/`. Historical Settings fields: app_name, app_version, mongo_uri, database_name, secret_key, algorithm, access_token_expire_minutes, cors_origins. Verify exact aliases in `app/core/config.py`; historical example names differ. Never print real values.

| Names to verify | Purpose |
|---|---|
| APP_NAME, APP_VERSION | Metadata |
| MONGO_URI / MONGODB_URI | Connection URI; secret if credentials embedded |
| DATABASE_NAME | Database selection; isolate test DB |
| SECRET_KEY / JWT_SECRET_KEY | JWT signing secret |
| ALGORITHM / JWT_ALGORITHM | Signing algorithm, historically HS256 |
| ACCESS_TOKEN_EXPIRE_MINUTES | Token lifetime, historically 30 |
| CORS_ORIGINS | Allowed origins, historically localhost:5173 and :5174; verify parser |
| DEBUG, HOST, PORT | Historical sample; verify consumed fields; CLI sets host/port |

Do not introduce both aliases blindly. Atlas was discussed; verify actual deployment/version and network/IP allowlist if applicable. Frontends historically hardcode API/WS URLs; no verified VITE_* contract. No SMS/media/WebRTC provider or credentials selected. Research local checkpoint needs no established API secret. Preserve separate venvs and record exact installed versions before upgrades.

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

## Current blocker — Phase 5.5.1
Manual S/E/R/Q webcam script predicted cow/window/transportation instead of intended signs, scores ~28–60%, 81–147 frames vs original 49–76. Several sequences had no hand landmarks; 14 frames rejected. Repeated E reused buffer (137 frames/window42.95%); clearing in finally suggested, not confirmed. MediaPipe XNNPACK/feedback/NORM_RECT warnings not fatal by themselves. First inference106.4ms, later ~12–15ms. User reports same posture still fails. No confirmed live accuracy because expected labels per trial not logged. Do not blame user or assume domain shift proven.

Next experiment: raw webcam recorder without simultaneous MediaPipe, then fresh offline extraction:
```powershell
.\research\.venv\Scripts\python.exe research/scripts/record_gesture.py
.\research\.venv\Scripts\python.exe research/scripts/test_video_prediction.py research/test_videos/live_hospital.avi --expected hospital --preview
```
Compare FPS, resolution, duration, hand coverage, wrist assignment, idle frames, tracking state and feature order. Recorder FPS approximate; MJPEG difference. Compare same raw frames with fresh/persistent extractor; temporal resampling separately. No arbitrary threshold, blind missing-frame removal or tuning on baseline clips.

## Expanded product — required, not implemented
- Citizen account with family contacts (name, phone, relationship, notification consent), profile and SOS. Permission-based location, typed fallback. Guest SOS proposed, not approved as final; account required to store contacts.
- Live citizen video and synchronized continuous dynamic ISL-to-English candidate transcript at control room. Preserve raw recognition, timestamps, model/version, corrections and confirmed statements separately. Record authorized video/transcript for evidence, visible recording status, retention/access policy, encrypted transport/storage, audit access. Mongo metadata and protected media storage; WebRTC/MediaRecorder candidates, not existing dependencies. No public media links.
- Operator triage, communication, location, priority, assignment to appropriate team(s), acknowledgement, follow-up, escalation, reassignment and outcome verification. Existing session lifecycle independent of new incident/assignment states. AI never automatically dispatches or asserts medical facts.
- Proposed `apps/response-team/`: authenticated roles, team availability/specialization, assignment details, accept/decline, en route, arrived, rescue in progress, rescued/assisted/transferred, outcome report and control-room communication. Multiple teams per incident (medical, fire, disaster, police etc.). Handle no response, failed/partial rescue, cancellation and duplicate updates. Prototype responders only; no official integration.
- After satisfactory responder outcome verified by operator, automatically notify registered family contacts with consent. Verified facts only, destination if confirmed/authorized, incident reference. Mock adapter first; SMS provider not selected. Durable queue, idempotency, retries, delivery/failure status; enqueue is not delivery. Family evidence access scoped and authorized; no raw recordings by SMS. Closure independent of notification delivery.
- Complete incident timeline/archive: messages, video, transcript, assignments, responder reports, verification and notification audit. Role/ownership checks, minimum disclosure, no real data in tests.

## Remaining AI and integration roadmap
- Fix live isolated recognition; then validated temporal segmentation, unknown/idle rejection, duplicate prevention. INCLUDE is not unrestricted continuous translation. Evaluate pretrained continuous ISL translation research (iSign/ISLTranslate candidates, checkpoint/license/metrics unverified). Do not substitute fingerspelling for full translation. Typed/quick fallback remains.
- Mandatory continuous fingerspelling: https://kirandevraj.github.io/ISL-Fingerspelling/ and https://aclanthology.org/2025.wslp-main.6.pdf. Evaluate ISL-FS-Dense, MLP-BiLSTM/ResNet-BiLSTM after verifying weights, inputs, signer-independent CER/WER and licenses. Separate mode for names/places; no verified usable checkpoint yet.
- INCLUDE exact labels doctor/hospital/medicine/police available; help/pain/accident/ambulance/fire/emergency/water/danger/call absent. `fall` is Seasons, not falling injury. Emergency dataset https://data.mendeley.com/datasets/2vfdm42337/1 (824 clips: accident, call, doctor, help, hot, lose, pain, thief). Prefer compatible pretrained model; selective fine-tuning only if needed/approved. No blind dataset merging.
- Rule-based candidate sentence generation first, optional lightweight language model later; no invented details; citizen confirmation. Emergency classification from confirmed text, operator override. Separate AI service proposed because venvs differ. TTS/STT, PWA, analytics, Docker remain proposals; providers not selected.
- Evaluate unseen signers, class-wise precision/recall/F1, top-k, rejection, CER/WER, translation fidelity, FPS/latency, message delivery/reconnect, authorization, accessibility, assignment and notification failure cases. Separate own metrics from papers.

## Design and gotchas
Stitch https://stitch.withgoogle.com/projects/7678351124719091109; export stitch_signbridge_ai_system_blueprint.zip contains DESIGN.md, code.html, screen.png (locate locally). Operational Response: #122033 navy, #1D3048 secondary, #3268ED accent, #F4F7FB background, #17263C text, #52647C secondary text, #E0E7F0 border, #16895B success, #9A6500 warning, #B42318 critical. Manrope headings, DM Sans body. Citizen mobile-first 16:9 camera, incident banner, transcript/fallback. Operator three panes queue/details, video/chat, AI/actions. Distinguish citizen typed, AI candidate, citizen-confirmed and operator reply. Responder portal same design. No validated confidence thresholds.

Earlier bcrypt/passlib issue resolved; preserve versions. WS404 fixed by route registration. Windows venvs separate and not reliably portable. Git previously attempted to stage venv files (CRLF warnings); audit tracked assets/ignore rules. Never delete local assets to reduce Git size.

## Next three isolated tasks
1. Read-only audit and safety baseline: tree, git status, tracked large files, ignore rules, package locks, settings aliases (names only), REST/WS contracts and tests. Report differences and rollback plan. No edits until approval.
2. Live recognition diagnostic only: verify recorder and buffer-clear fix, add minimal non-destructive diagnostics after approval. Compare same raw clip fresh/persistent tracking, log expected label, FPS, hand coverage, frames, top-k. Preserve baseline CSV/checkpoint. Acceptance: reproducible evidence and next hypothesis, not fabricated accuracy. Ask user to run webcam if inaccessible.
3. Response workflow contract design only: additive incident/assignment/contact/notification/media contracts, role/state-transition tests using synthetic data, map existing session APIs. Mock verified-outcome notification, no real SMS/dispatch or production DB. Acceptance: approved schema/API proposal and tests or test plan; implementation separately approved.

## First Codex prompt
Read AGENTS.md and HANDOFF.md. Start Task 1 only. Inspect actual repository and report mismatches, risks, tracked large files and minimal next-task plan. Do not change files, install packages, download models, access real database records, commit or push until I approve. Preserve working behavior and local research assets.
