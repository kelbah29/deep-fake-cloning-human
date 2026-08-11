"""Heuristic face-swap / talking-head deepfake signal analysis.

Not a trained deepfake classifier. It extracts classic heuristic signals
referenced in the deepfake-forensics literature: abnormal blink rate
(Li et al., "In Ictu Oculi", 2018), face-region micro-jitter, and
blending-boundary edge discontinuity around the detected face. Swap
`score_video` for a trained model (e.g. a FaceForensics++-trained
classifier) without touching callers.
"""

import os
import tempfile
from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np

from app.schemas import Signal, VideoAnalysisResult

_FACE_CASCADE_PATH = os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml")
_EYE_CASCADE_PATH = os.path.join(cv2.data.haarcascades, "haarcascade_eye.xml")

MAX_FRAMES_TO_SAMPLE = 150


@dataclass
class VideoFeatures:
    blink_rate_per_min: Optional[float]
    face_detection_rate: float
    bbox_jitter: float
    edge_blend_discontinuity: float
    fps: float
    n_frames_analyzed: int


def _load_cascades() -> Tuple[cv2.CascadeClassifier, cv2.CascadeClassifier]:
    face_cascade = cv2.CascadeClassifier(_FACE_CASCADE_PATH)
    eye_cascade = cv2.CascadeClassifier(_EYE_CASCADE_PATH)
    return face_cascade, eye_cascade


def _iter_sampled_frames(path: str, max_frames: int = MAX_FRAMES_TO_SAMPLE):
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    step = max(1, total // max_frames) if total > 0 else 1
    idx = 0
    sampled = 0
    while sampled < max_frames:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % step == 0:
            yield frame
            sampled += 1
        idx += 1
    cap.release()
    return fps


def _analyze_frames(path: str) -> VideoFeatures:
    face_cascade, eye_cascade = _load_cascades()
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    step = max(1, total // MAX_FRAMES_TO_SAMPLE) if total > 0 else 1

    centers: List[Tuple[float, float]] = []
    sizes: List[float] = []
    eye_open_flags: List[bool] = []
    edge_scores: List[float] = []
    n_frames = 0
    n_faces_found = 0

    idx = 0
    while n_frames < MAX_FRAMES_TO_SAMPLE:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % step != 0:
            idx += 1
            continue
        idx += 1
        n_frames += 1

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(40, 40))
        if len(faces) == 0:
            continue
        n_faces_found += 1
        x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
        centers.append((x + w / 2.0, y + h / 2.0))
        sizes.append(float(w * h))

        face_roi = gray[y:y + h, x:x + w]
        eyes = eye_cascade.detectMultiScale(face_roi, scaleFactor=1.1, minNeighbors=6, minSize=(10, 10))
        eye_open_flags.append(len(eyes) >= 1)

        edge_scores.append(_edge_blend_score(gray, x, y, w, h))

    cap.release()

    blink_rate = None
    if len(eye_open_flags) >= 8:
        blinks = 0
        for i in range(1, len(eye_open_flags)):
            if eye_open_flags[i - 1] and not eye_open_flags[i]:
                blinks += 1
        duration_sec = n_frames / fps if fps else 0
        if duration_sec > 0:
            blink_rate = blinks * (60.0 / duration_sec)

    bbox_jitter = _bbox_jitter(centers, sizes)
    face_detection_rate = n_faces_found / n_frames if n_frames else 0.0
    edge_discontinuity = float(np.mean(edge_scores)) if edge_scores else 0.0

    return VideoFeatures(
        blink_rate_per_min=blink_rate,
        face_detection_rate=face_detection_rate,
        bbox_jitter=bbox_jitter,
        edge_blend_discontinuity=edge_discontinuity,
        fps=fps,
        n_frames_analyzed=n_frames,
    )


def _bbox_jitter(centers: List[Tuple[float, float]], sizes: List[float]) -> float:
    if len(centers) < 5:
        return 0.0
    centers_arr = np.array(centers)
    deltas = np.linalg.norm(np.diff(centers_arr, axis=0), axis=1)
    avg_size = np.sqrt(np.mean(sizes)) if sizes else 1.0
    if avg_size == 0:
        return 0.0
    normalized = deltas / avg_size
    # High-frequency jitter beyond the smoothed trajectory.
    smoothed = np.convolve(normalized, np.ones(3) / 3, mode="valid")
    residual = normalized[1:len(smoothed) + 1] - smoothed
    return float(np.std(residual))


def _edge_blend_score(gray: np.ndarray, x: int, y: int, w: int, h: int) -> float:
    pad = max(2, int(0.08 * min(w, h)))
    H, W = gray.shape
    x0, y0 = max(0, x - pad), max(0, y - pad)
    x1, y1 = min(W, x + w + pad), min(H, y + h + pad)
    outer = gray[y0:y1, x0:x1]
    inner = gray[y:y + h, x:x + w]
    if inner.size == 0 or outer.size == 0:
        return 0.0

    inner_lap = cv2.Laplacian(inner, cv2.CV_64F).var()
    outer_lap = cv2.Laplacian(outer, cv2.CV_64F).var()
    if inner_lap == 0:
        return 0.0
    ratio = outer_lap / inner_lap
    # Discontinuity: boundary sharpness deviating a lot from interior sharpness.
    return float(abs(np.log(ratio + 1e-6)))


def _sigmoid_suspicion(value: float, midpoint: float, scale: float, invert: bool = False) -> float:
    x = (value - midpoint) / scale
    if invert:
        x = -x
    return float(1.0 / (1.0 + np.exp(-x)))


def score_features(features: VideoFeatures) -> Tuple[float, List[Signal]]:
    # Abnormally low blink rate is a classic deepfake indicator; humans blink ~15-20/min.
    if features.blink_rate_per_min is None:
        blink_suspicion = 0.35  # insufficient eye data -> mild uncertainty bump, not a verdict
        blink_detail = "insufficient eye-open/closed transitions to estimate blink rate"
    else:
        blink_suspicion = _sigmoid_suspicion(features.blink_rate_per_min, midpoint=8.0, scale=4.0, invert=True)
        blink_detail = f"estimated blink rate={features.blink_rate_per_min:.1f}/min (natural range ~15-20/min)"

    jitter_suspicion = _sigmoid_suspicion(features.bbox_jitter, midpoint=0.03, scale=0.015)
    edge_suspicion = _sigmoid_suspicion(features.edge_blend_discontinuity, midpoint=0.6, scale=0.3)
    detection_penalty = _sigmoid_suspicion(features.face_detection_rate, midpoint=0.5, scale=0.15, invert=True)

    weights = {
        "blink_rate": 0.35,
        "face_bbox_jitter": 0.25,
        "blend_boundary": 0.30,
        "face_detection_stability": 0.10,
    }
    confidence = (
        weights["blink_rate"] * blink_suspicion
        + weights["face_bbox_jitter"] * jitter_suspicion
        + weights["blend_boundary"] * edge_suspicion
        + weights["face_detection_stability"] * detection_penalty
    )
    confidence = float(np.clip(confidence, 0.0, 1.0))

    signals = [
        Signal(name="blink_rate", value=round(blink_suspicion, 3), detail=blink_detail),
        Signal(
            name="face_bbox_jitter",
            value=round(jitter_suspicion, 3),
            detail=f"normalized micro-jitter={features.bbox_jitter:.4f}",
        ),
        Signal(
            name="blend_boundary",
            value=round(edge_suspicion, 3),
            detail=f"edge sharpness discontinuity={features.edge_blend_discontinuity:.4f} (face boundary vs interior)",
        ),
        Signal(
            name="face_detection_stability",
            value=round(detection_penalty, 3),
            detail=f"face detected in {features.face_detection_rate:.0%} of sampled frames ({features.n_frames_analyzed} sampled)",
        ),
    ]
    return confidence, signals


def analyze_video_bytes(data: bytes, suffix: str = ".mp4") -> VideoAnalysisResult:
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(data)
        tmp_path = tmp.name
    try:
        features = _analyze_frames(tmp_path)
    finally:
        os.unlink(tmp_path)

    confidence, signals = score_features(features)
    return VideoAnalysisResult(
        synthetic_confidence=confidence,
        rubric_points=round(confidence * 450, 1),
        signals=signals,
        summary=_summarize(confidence, features),
    )


def _summarize(confidence: float, features: VideoFeatures) -> str:
    if features.n_frames_analyzed == 0:
        return "No frames could be decoded from the uploaded video."
    if confidence >= 0.6:
        return "Multiple face-swap indicators detected: abnormal blink rate, boundary blending artifacts, and/or face micro-jitter."
    if confidence >= 0.3:
        return "Some face-swap indicators present; not conclusive on their own."
    return "Facial motion and boundary patterns are broadly consistent with an unmanipulated recording."
