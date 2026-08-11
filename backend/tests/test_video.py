import os
import tempfile

import cv2
import numpy as np
import pytest

from app.analysis.video import VideoFeatures, analyze_video_bytes, score_features


def _make_video_bytes(n_frames: int = 40, size=(160, 120), fps: float = 25.0) -> bytes:
    path = tempfile.mktemp(suffix=".mp4")
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(path, fourcc, fps, size)
    rng = np.random.default_rng(1)
    for _ in range(n_frames):
        frame = rng.integers(0, 255, (size[1], size[0], 3), dtype=np.uint8)
        writer.write(frame)
    writer.release()
    with open(path, "rb") as f:
        data = f.read()
    os.unlink(path)
    return data


def test_analyze_video_bytes_no_face_detected_is_graceful():
    data = _make_video_bytes()
    result = analyze_video_bytes(data)
    assert 0.0 <= result.synthetic_confidence <= 1.0
    assert len(result.signals) == 4
    detection_signal = next(s for s in result.signals if s.name == "face_detection_stability")
    assert "0%" in detection_signal.detail


def test_analyze_video_bytes_empty_stream_does_not_crash():
    data = _make_video_bytes(n_frames=1)
    result = analyze_video_bytes(data)
    assert 0.0 <= result.synthetic_confidence <= 1.0


@pytest.mark.parametrize(
    "blink_rate,expected_high",
    [(1.0, True), (18.0, False)],
)
def test_low_blink_rate_raises_suspicion(blink_rate, expected_high):
    features = VideoFeatures(
        blink_rate_per_min=blink_rate,
        face_detection_rate=0.9,
        bbox_jitter=0.01,
        edge_blend_discontinuity=0.1,
        fps=25.0,
        n_frames_analyzed=100,
    )
    confidence, signals = score_features(features)
    blink_signal = next(s for s in signals if s.name == "blink_rate")
    if expected_high:
        assert blink_signal.value > 0.5
    else:
        assert blink_signal.value < 0.5


def test_high_edge_discontinuity_raises_confidence():
    low = VideoFeatures(
        blink_rate_per_min=17.0, face_detection_rate=0.9, bbox_jitter=0.01,
        edge_blend_discontinuity=0.05, fps=25.0, n_frames_analyzed=100,
    )
    high = VideoFeatures(
        blink_rate_per_min=17.0, face_detection_rate=0.9, bbox_jitter=0.01,
        edge_blend_discontinuity=1.5, fps=25.0, n_frames_analyzed=100,
    )
    low_conf, _ = score_features(low)
    high_conf, _ = score_features(high)
    assert high_conf > low_conf
