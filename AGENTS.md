# SignBridge AI — agent rules
- Build an accessible emergency response website: citizen SOS, continuous dynamic ISL-to-English, live video/transcript, operator coordination, rescue team portal, verified family notifications and protected evidence. Prototype only; no real dispatch claims.
- Preserve React/TypeScript/Vite, FastAPI/Pydantic, MongoDB/Motor, JWT/password hashing, WebSockets, npm and pip.
- Last reported citizen versions: React/react-dom ^19.2.8, TypeScript ~6.0.2, Vite ^8.2.0. Verify both manifests/locks; Node/npm and Mongo server versions unknown.
- Python 3.12 backend, research 3.12.1. Historical backend tree: FastAPI 0.141.1, Uvicorn 0.52.0, Motor 3.7.1, PyMongo 4.17.0, pydantic-settings 2.14.2, bcrypt 4.0.1, passlib 1.7.4, python-jose 3.5.0. Verify before use; no automatic upgrades.
- Research: torch 2.6.0 CPU, torchvision 0.21.0 CPU, transformers 4.48.3, timm 1.0.15, MediaPipe 0.10.21, NumPy 1.26.4, opencv-contrib-python 4.11.0.86, pandas 2.2.3; remotezip, tqdm, scikit-learn, xgboost versions unverified.

## Map
- `apps/user-app/src/`: App.tsx/App.css, hooks/useCamera.ts, components/camera/CameraView.tsx and CameraView.css.
- `apps/control-room/src/`: App.tsx/App.css and operator dashboard.
- `apps/server/app/`: main.py, api/router.py, api/routes/, core/, websocket/, models/, schemas/, repositories/, services/, dependencies/. Verify actual tree.
- `database/`: scaffold; backend models/schemas/repositories define Mongo contracts. Frontend types inline in App.tsx; no verified shared-types package.
- `ai/preprocessing/landmark_extractor.py`, `include_preprocessor.py`, `ai/inference/include_predictor.py`.
- `research/INCLUDE/`, `checkpoints/`, `test_videos/`, `results/`, `scripts/`, `.venv/`. Backend `apps/server/venv/` separate.
- `apps/response-team/` proposed, not existing. Read HANDOFF.md.

## PowerShell commands
From root unless specified. Preserve installed environments; install only when necessary and approved.
```powershell
node -v; npm -v; git status --short
Get-Content apps/user-app/package.json, apps/control-room/package.json
.\apps\server\venv\Scripts\python.exe -m pip check
.\research\.venv\Scripts\python.exe -m pip check
# Install only with verified lockfiles/requirements
Push-Location apps/user-app; npm ci; Pop-Location
Push-Location apps/control-room; npm ci; Pop-Location
.\apps\server\venv\Scripts\python.exe -m pip install -r apps/server/requirements.txt
# Terminal 1
cd apps/server
.\venv\Scripts\python.exe -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
# Terminal 2 from root
cd apps/user-app
npm run dev
# Terminal 3 from root
cd apps/control-room
npm run dev -- --port 5174
# Checks from root; verify lint script and tsconfig first
Push-Location apps/user-app; npm run lint; npx --no-install tsc -b --pretty false; npm run build; Pop-Location
Push-Location apps/control-room; npm run lint; npx --no-install tsc -b --pretty false; npm run build; Pop-Location
# Existing AI tests from root
.\research\.venv\Scripts\python.exe research/scripts/test_include_model.py
.\research\.venv\Scripts\python.exe research/scripts/test_preprocessor.py
.\research\.venv\Scripts\python.exe research/scripts/test_predictor.py
.\research\.venv\Scripts\python.exe research/scripts/test_model_robustness.py
# Preserve baseline CSV before running this evaluation
.\research\.venv\Scripts\python.exe research/scripts/evaluate_test_videos.py
```
- Verify scripts before running; no confirmed backend pytest or frontend test suite. Discover via repository inspection and npm run. Do not reinstall research dependencies without verified lock or approval.

## DO NOT TOUCH without explicit approval
- Never delete, overwrite, move, retrain or redownload INCLUDE, checkpoints, datasets, clips, baseline CSV, environments or lockfiles.
- Preserve auth, Mongo schemas, session states waiting/active/ended, IDs, REST/WS contracts in HANDOFF.md. Add backward-compatible features only after review.
- No destructive DB operations, migrations, production DB access, real SMS, dispatch, credential disclosure, force push, reset --hard, git clean or bulk rewrites.
- No .env edits, dependency upgrades, Git configuration changes, design replacement, or shared asset writes via junctions/symlinks. No full-access/approval bypass.
- Never commit secrets, environments, datasets, private recordings or weights.

## Coding and workflow
- First audit actual repository, git status, manifests, routes and settings names; report discrepancies. Stop for approval before editing.
- One small task at a time: plan, identify files, implement, test, show diff and blockers. No commit/push without permission.
- Python snake_case, typed interfaces, Pydantic validation, explicit exceptions; React PascalCase components, camelCase hooks/state, typed payloads, useEffect cleanup, refs for sockets/camera. No new state library by default.
- Preserve model input 134 xy features, 169 frames, original scaling/padding, strict weights and deterministic inference. Experiment separately. INCLUDE is isolated-sign recognition, not continuous translation.
- AI drafts distinct from confirmed statements; no invented medical/location details. Typed/quick SOS fallback always available.
- Incident/assignment lifecycle separate from session states. Operator authorizes assignment and verifies outcome before family notification. Enforce roles and ownership server-side.
- Consent, visible recording status, timestamped transcript provenance, protected media and retention controls; family access scoped. Use mock notifications and isolated test DB.
- Preserve Operational Response design, mobile-first accessibility and visual feedback. Record actual tests and failures in HANDOFF.md with approval.
