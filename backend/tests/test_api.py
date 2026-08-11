import json

from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_health():
    resp = client.get("/api/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


def test_analyze_audio_endpoint(suspicious_voice_wav_bytes):
    resp = client.post(
        "/api/analyze/audio",
        files={"file": ("voice.wav", suspicious_voice_wav_bytes, "audio/wav")},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert 0.0 <= body["synthetic_confidence"] <= 1.0
    assert body["rubric_weight"] == 250.0


def test_analyze_text_endpoint():
    resp = client.post(
        "/api/analyze/text",
        json={
            "baseline_messages": ["hello there, following up on the deck"],
            "suspect_messages": ["URGENT wire the funds now do not delay"],
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["rubric_weight"] == 100.0


def test_analyze_text_endpoint_rejects_empty():
    resp = client.post(
        "/api/analyze/text",
        json={"baseline_messages": [], "suspect_messages": ["x"]},
    )
    assert resp.status_code == 400


def test_analyze_meeting_combines_modalities(suspicious_voice_wav_bytes):
    resp = client.post(
        "/api/analyze/meeting",
        files={"audio_file": ("voice.wav", suspicious_voice_wav_bytes, "audio/wav")},
        data={
            "text_payload": json.dumps({
                "baseline_messages": ["hello there, following up on the deck"],
                "suspect_messages": ["URGENT wire the funds now do not delay"],
            }),
            "financial_context": json.dumps({"is_financial_request": True, "amount_usd": 25000000}),
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["audio"] is not None
    assert body["text"] is not None
    assert body["video"] is None
    assert body["max_possible_score"] == 350.0
    assert body["financial_context"]["is_financial_request"] is True


def test_analyze_meeting_requires_at_least_one_modality():
    resp = client.post("/api/analyze/meeting")
    assert resp.status_code == 400
