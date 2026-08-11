# Deepfake Shield — Project Plan

Two-sided hackathon submission: a detector ("blue team") and an attack simulation
("red team") that exercises the same attack vectors the detector is scored on.
Scenario: the 2024 Hong Kong deepfake video-call fraud ($25M wired after every
participant on the call turned out to be synthetic).

Rubric: voice cloning **+250**, video face-swap **+450**, text style mimicry **+100 bonus**.

## Status

| Piece | State | Notes |
|---|---|---|
| Detector — audio (`backend/app/analysis/audio.py`) | ✅ Done | Heuristic DSP signals (pitch stability, spectral tonality, HF rolloff, pause regularity). 4 tests. |
| Detector — video (`backend/app/analysis/video.py`) | ✅ Done | OpenCV heuristics (blink rate, face-detection stability, bbox jitter, edge-blend discontinuity). 4 tests. |
| Detector — text (`backend/app/analysis/text.py`) | ✅ Done | TF-IDF + stylometric drift vs. baseline. 3 tests. |
| Risk engine (`backend/app/risk_engine.py`) | ✅ Done | Rubric-weighted LOW/MEDIUM/HIGH verdict + recommended actions. 5 tests. |
| API (`backend/app/routers/analyze.py`) | ✅ Done | `/analyze/audio`, `/video`, `/text`, `/meeting`. 6 tests. |
| Dashboard (`frontend/`) | ✅ Done | React/Vite, upload + risk report UI, demo-scenario preset. |
| Demo scenario (`demo/run_scenario.py`) | ✅ Done | Reproduces the Hong Kong case → HIGH RISK, 455/800 (57%). |
| Generator — voice (`generator/voice/clone.py`) | ✅ Done, verified live | Chatterbox, runs on MPS. Cloned output was fed back through the detector (0.32 confidence — correctly flagged). |
| Generator — text (`generator/text/style_clone.py`) | ✅ Done, verified live | Markov style model, no GPU. Output fed back through detector (0.14 drift — correctly blends in). |
| Generator — video (`generator/video/face_swap.py`) | ⚠️ Code complete, **not run end-to-end** | MuseTalk is CUDA-only — confirmed by a real local install attempt (`mmcv` native ext fails to load under Apple Silicon MPS). Wrapper is written against the real CLI/config contract and raises `UnsupportedHardwareError` cleanly on unsupported hardware. Needs a CUDA machine to actually verify. |
| Consent gate (`generator/consent.py`) | ✅ Done | No bypass; every generation call requires `consent_attested=True` + a runtime-supplied reference. No real person's data is bundled in the repo. |
| Tests | ✅ 37 passing | 22 backend + 15 generator. `pyflakes` clean repo-wide. |

## Remaining work

1. **Verify `generator/video/face_swap.py` on real CUDA hardware.**
   Follow `generator/video/MUSETALK_SETUP.md` on a CUDA machine, then run
   `python -m generator.cli video --ref <face> --audio <driving> --out results/ --consent --subject "..."`
   and confirm it produces an actual lip-synced video. This is the one component
   whose correctness rests on matching MuseTalk's documented contract rather than
   an observed successful run.
2. **Close the video loop**, same pattern as voice/text: feed a real MuseTalk output
   through `backend/app/analysis/video.py` and record what confidence/verdict it gets,
   once step 1 is done.
3. **Optional polish** (not blocking a working submission):
   - Frontend: surface generator output directly in the dashboard (currently CLI-only).
   - Add a combined "attack → detect" demo script under `demo/` once video works, mirroring
     `demo/run_scenario.py` but using real generator output instead of illustrative fixtures.
   - Pin `generator/requirements.txt` / `backend/requirements.txt` versions if this needs to
     be reproducible on a fresh machine (currently `pip freeze` snapshots from this build).

## How to run everything right now

```bash
# Detector — web app
cd backend && source venv/bin/activate && uvicorn app.main:app --host 127.0.0.1 --port 8010
cd frontend && npm run dev -- --port 5183
# → http://localhost:5183 (dashboard), http://127.0.0.1:8010/docs (API)

# Detector — tests
cd backend && source venv/bin/activate && pytest -q        # 22 passed

# Detector — demo scenario (Hong Kong case)
cd backend && source venv/bin/activate && python ../demo/run_scenario.py

# Generator — voice + text (works here), video (needs CUDA elsewhere)
cd generator && source venv/bin/activate
python -m pytest tests/ -q                                  # 15 passed, no GPU needed
cd ..  # CLI must run from repo root, not from generator/
python -m generator.cli voice --ref <clip> --text "..." --out out.wav --consent --subject "..."
python -m generator.cli text --baseline msg1.txt msg2.txt --topic "..." --consent --subject "..."
```

See `README.md` for full architecture, API reference, and the consent policy.
