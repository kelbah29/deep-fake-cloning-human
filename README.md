# Deepfake Shield

A detection platform for synthetic-media fraud in corporate meetings — the kind of attack
that cost a Hong Kong fintech branch **$25M** in 2024, when every participant on a video call
turned out to be a deepfake and a finance employee wired funds to a UK account on their
instruction.

The repo has two halves, mirroring the hackathon's rubric structure:

- **`backend/` + `frontend/` — the detector ("blue team").** Analyzes meeting audio, video, and
  chat/text for signals consistent with voice cloning, face-swap video, and stylistic
  impersonation, then produces a LOW / MEDIUM / HIGH risk verdict with recommended
  human-verification steps. It never blocks or approves a transaction itself — **a human always
  makes the final call.**
- **`generator/` — the attack simulation ("red team").** Actually performs the three attack
  vectors the rubric scores (voice cloning +250, video face-swap +450, text style mimicry +100
  bonus) using the real open-source tools the brief references, so the detector above has
  something genuine to catch. Every generation call is consent-gated and operates only on
  reference material supplied at runtime — see [Generator](#generator--red-team-attack-simulation)
  below.

## Origin: brief + scoring rubric

This build follows two source documents:

1. **Project brief** — "Deepfake Shield: Kurumsal Toplantılarda Yapay Kimlik Dolandırıcılığını
   Tespit Etme Sistemi." Defines the product: multimodal analysis (audio/video/text) → risk
   detection engine → risk score → security alert → human verification, plus a mandatory
   "second layer" of identity checks (independent verification, callback via a registered
   channel, second approver, multi-party sign-off) for high-risk financial requests.
2. **Hackathon task rubric** — the Hong Kong scenario, scored per attack vector: voice cloning
   **+250**, video face-swap **+450**, text style imitation **+100 (bonus)**. This repo treats
   those numbers as the detector's per-modality point budget (`rubric_weight` in the API), so a
   meeting's `total_score` / `max_possible_score` maps directly onto the rubric.

The five open-source projects listed as references (Qwen3-TTS, Chatterbox, EchoMimic V3,
MuseTalk, LongCat-Video) are **generation** tools, used here only as a research reference for
what signals a detector needs to look for (documented in the docstrings of
`backend/app/analysis/*.py`) — this repo does not vendor, wrap, or call any of them.

## Architecture

```
Meeting audio + video + chat/text
            │
            ▼
  ┌───────────────────────────────┐
  │      Multimodal Analysis       │
  │  Audio  │  Video  │  Text      │
  └───────────────────────────────┘
            │
            ▼
     Risk Detection Engine  (backend/app/risk_engine.py)
            │
            ▼
        Risk Score  (LOW / MEDIUM / HIGH)
            │
            ▼
       Security Alert + recommended actions
            │
            ▼
       Human Verification  ← final decision always here
```

- **`backend/app/analysis/audio.py`** — signal-processing heuristics on the raw waveform:
  pitch-jitter stability, spectral flatness (tonality), high-frequency roll-off, and pause-length
  regularity. No ML model or network call; pure `numpy`/`librosa`-style DSP.
- **`backend/app/analysis/video.py`** — OpenCV-based: face-detection stability across frames,
  blink rate, bounding-box jitter, and edge-blend discontinuity around the face region.
- **`backend/app/analysis/text.py`** — scikit-learn stylometry: TF-IDF topical similarity to a
  baseline corpus of the person's known messages, plus drift in sentence length, function-word
  ratio, punctuation rate, and vocabulary richness (type-token ratio).
- **`backend/app/risk_engine.py`** — combines whichever modalities were supplied into a weighted
  score, derives a LOW/MEDIUM/HIGH verdict, and (for MEDIUM/HIGH) attaches the four recommended
  verification actions from the brief.
- **`backend/app/routers/analyze.py`** — FastAPI routes: `/api/analyze/audio`,
  `/api/analyze/video`, `/api/analyze/text`, and `/api/analyze/meeting` (combined).
- **`frontend/`** — React (Vite) dashboard: upload meeting audio/video, paste baseline vs.
  suspect messages, flag a financial request, and see the risk verdict with a per-modality
  signal breakdown.

Every analyzer is a heuristic prototype, not a trained deepfake classifier — see the "Honest
limitations" section below before treating any output as a forensic result.

## Running it

### Backend (FastAPI)

```bash
cd backend
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8010
```

API docs at `http://127.0.0.1:8010/docs`. Health check: `GET /api/health`.

### Frontend (React/Vite)

```bash
cd frontend
npm install
echo "VITE_API_BASE=http://127.0.0.1:8010" > .env
npm run dev -- --port 5183
```

Open `http://localhost:5183`. The "Load Hong Kong demo scenario" button pre-fills the text
fields and financial context from the case study below — you still attach an audio/video file
yourself (browsers can't script a file picker for you).

> Ports 8000/5173 are the FastAPI/Vite defaults but may already be in use by other local
> projects — 8010/5183 above just avoid collisions; use whatever's free on your machine.

### Tests

```bash
cd backend
source venv/bin/activate
pytest -q
```

22 tests cover each analyzer's scoring direction (e.g. lower pitch jitter → higher suspicion,
lower blink rate → higher suspicion, more stylistic drift → higher suspicion), the risk-engine's
verdict boundaries and rubric-weighted scoring, and the FastAPI routes end-to-end.

### Demo scenario (Hong Kong case)

```bash
cd backend
source venv/bin/activate
python ../demo/run_scenario.py
```

Feeds fabricated, non-identifying fixtures through the real audio and text analyzers. The video
branch is the one exception: rather than fabricate a face-swap of a real or fictional person, it
builds a `VideoFeatures` object from numbers representative of the documented deepfake indicators
(see `backend/app/analysis/video.py`) and runs it through the same scoring function a real
analyzed clip would use — clearly labeled `[ILLUSTRATIVE]` in the output. To score a real video,
`POST` it to `/api/analyze/meeting`.

Expected output: **HIGH RISK — Additional Identity Verification Required**, total score ~455/800
(57%), with the four recommended verification actions.

## API reference

`POST /api/analyze/meeting` (multipart form) — the primary endpoint:

| Field | Type | Notes |
|---|---|---|
| `audio_file` | file | optional |
| `video_file` | file | optional |
| `text_payload` | JSON string | `{"baseline_messages": [...], "suspect_messages": [...]}` |
| `financial_context` | JSON string | `{"is_financial_request": bool, "amount_usd": number, "destination_note": string}` |

At least one of `audio_file`, `video_file`, or `text_payload` is required. Response:
`MeetingRiskReport` — `verdict`, `total_score`, `max_possible_score`, `risk_ratio`,
per-modality `audio`/`video`/`text` results (each with `synthetic_confidence`, `rubric_points`,
`rubric_weight`, and a `signals[]` breakdown), `alert_message`, and `recommended_actions`.

Single-modality endpoints (`/api/analyze/audio`, `/api/analyze/video`, `/api/analyze/text`)
return the corresponding per-modality result directly, useful for testing one analyzer in
isolation.

## Generator — red-team attack simulation

`generator/` is the offensive half: it performs the three attack vectors the rubric scores,
using the real open-source tools the brief references, so the detector has something genuine to
catch instead of a hand-waved threat model. It never blocks or approves a transaction — that's
not its job — but it also never runs without an explicit, structural consent gate.

### Consent policy (read this before using it)

Every module funnels through `generator/consent.py`. No call to `clone_voice`, `swap_face`, or
`draft_message_in_style` executes unless the caller passes `consent_attested=True` — there is no
bypass flag. This repo does not ship, hardcode, or commit any specific real person's voice, face,
or writing sample; every generation call takes its reference material (a voice clip, a face
image/video, baseline messages) from whatever the operator supplies **at runtime**, exactly like
the underlying tools (Chatterbox, MuseTalk) already work. Setting `consent_attested=True` is the
operator personally attesting they have the legal right to use that specific reference — the tool
takes their word for it structurally (that's the honest limit of what code can enforce), but it
will not proceed silently without that attestation.

### What's implemented

| Module | Tool | Rubric | Status on this machine (M3 Mac, 8GB, no CUDA) |
|---|---|---|---|
| `generator/voice/clone.py` | [Chatterbox](https://github.com/resemble-ai/chatterbox) | Voice cloning, +250 | **Working.** Runs on MPS; verified end-to-end with a synthetic (non-real-person) reference clip, and the output was fed back through `backend/app/analysis/audio.py`, which flagged it (0.32 synthetic confidence). |
| `generator/text/style_clone.py` | Order-2 word Markov model over baseline messages | Text style mimicry, +100 bonus | **Working**, pure Python, no GPU needed. A generated message was fed back through `backend/app/analysis/text.py` and scored *low* drift (0.14) — a realistic result, since it's built to blend into the baseline's own phrasing. |
| `generator/video/face_swap.py` | [MuseTalk](https://github.com/TMElyralab/MuseTalk) | Video face-swap, +450 | **Code complete, confirmed CUDA-only.** A real local install was attempted: `mmcv`'s compiled `_ext` extension fails to *load* under Apple Silicon MPS (`symbol not found in flat namespace '__ZN2at3mps9MPSStream6commitEb'`) — not slow, non-functional, full stop. The wrapper calls the actual MuseTalk CLI (`scripts.inference`) with the real config schema, checks `torch.cuda.is_available()` up front, and raises `UnsupportedHardwareError` with setup instructions rather than faking a result. See `generator/video/MUSETALK_SETUP.md` to run it on CUDA hardware. |

### Running it

Setup happens inside `generator/`, but the CLI is invoked as a module from the **repo root**
(the parent of `generator/`) — `python -m generator.cli` needs `generator` importable from the
current directory.

```bash
cd generator
python3.11 -m venv venv && source venv/bin/activate   # Chatterbox needs Python 3.11
pip install chatterbox-tts pyyaml pytest
cd ..   # back to repo root before running the CLI

# voice cloning
python -m generator.cli voice --ref your_ref_clip.wav --text "..." \
  --out out.wav --consent --subject "who you have consent to clone"

# text style mimicry
python -m generator.cli text --baseline msg1.txt msg2.txt --topic "..." \
  --consent --subject "who you have consent to mimic"

# video face-swap (requires a CUDA machine + MuseTalk checkout, see MUSETALK_SETUP.md)
python -m generator.cli video --ref face.mp4 --audio driving.wav --out results/ \
  --consent --subject "who you have consent to use"
```

Tests (these *can* run from inside `generator/` — `tests/conftest.py` fixes up the import path
itself): `cd generator && pytest tests -q` (15 tests — consent-gate enforcement, error paths, and
command construction for all three modules; heavy model calls are mocked so this suite runs fast
and without a GPU).

## Honest limitations

**Detector side:**
- These are **hand-picked DSP/CV/NLP heuristics**, not trained deepfake-detection models. They
  will miss high-quality forgeries and can false-positive on unusual-but-genuine speech, video,
  or writing (e.g. someone reading from a script, a poor webcam, or an unusually terse email).
- Confidence scores are relative signal strength, not calibrated probabilities.
- The system is explicitly designed to **never** auto-approve or auto-block a transaction — its
  only output is a risk signal and a recommendation for human verification, per the brief.
- No real person's voice, likeness, or writing was used to build or test the detector; audio
  fixtures are synthesized tones/noise shaped to mimic known synthetic-speech artifacts, and text
  fixtures are fabricated sample messages.

**Generator side:**
- Consent enforcement is structural (a required flag + a runtime-supplied reference), not
  cryptographic — it cannot verify an operator's consent claim is true, only refuse to run
  without it being asserted.
- The text style model is a simple, transparent Markov chain, not a language model — it produces
  plausible short messages by recombining baseline phrasing, not open-ended free generation.
- The video module has not been run end-to-end anywhere in building this repo — its correctness
  rests on matching MuseTalk's documented CLI/config contract, not on an observed successful run,
  since no CUDA hardware was available. Verify it on real hardware before relying on it.
