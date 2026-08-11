"""Heuristic voice-cloning signal analysis.

This is NOT a trained deepfake classifier. It extracts a handful of
signal-processing features that the research literature associates with
neural TTS / voice-conversion output (over-smooth pitch contours, tonal
spectra, sharp high-frequency rolloff from vocoder upsampling, and
mechanically regular pause structure) and turns them into a bounded
"synthetic likelihood" score. Swap `score_audio` for a trained model
(e.g. an ASVspoof-trained classifier) without touching callers.
"""

import io
from dataclasses import dataclass
from typing import List, Tuple

import numpy as np
import soundfile as sf
from scipy.signal import find_peaks

from app.schemas import AudioAnalysisResult, Signal

FRAME_MS = 32
HOP_MS = 16
SILENCE_PERCENTILE = 20


@dataclass
class AudioFeatures:
    pitch_jitter: float
    spectral_flatness: float
    hf_energy_ratio: float
    pause_cv: float


def _frame_signal(samples: np.ndarray, sr: int) -> np.ndarray:
    frame_len = max(int(sr * FRAME_MS / 1000), 1)
    hop_len = max(int(sr * HOP_MS / 1000), 1)
    n_frames = max(1, 1 + (len(samples) - frame_len) // hop_len)
    frames = np.zeros((n_frames, frame_len))
    for i in range(n_frames):
        start = i * hop_len
        chunk = samples[start:start + frame_len]
        frames[i, :len(chunk)] = chunk
    return frames


def _estimate_f0(frame: np.ndarray, sr: int, fmin: float = 70.0, fmax: float = 400.0) -> float:
    windowed = frame * np.hanning(len(frame))
    autocorr = np.correlate(windowed, windowed, mode="full")
    autocorr = autocorr[len(autocorr) // 2:]
    min_lag = int(sr / fmax)
    max_lag = int(sr / fmin)
    if max_lag >= len(autocorr) or min_lag >= max_lag:
        return 0.0
    segment = autocorr[min_lag:max_lag]
    peaks, _ = find_peaks(segment)
    if len(peaks) == 0:
        return 0.0
    best_peak = peaks[np.argmax(segment[peaks])]
    lag = best_peak + min_lag
    if lag == 0:
        return 0.0
    return sr / lag


def _pitch_jitter(frames: np.ndarray, sr: int) -> float:
    f0s = [f for f in (_estimate_f0(frame, sr) for frame in frames) if f > 0]
    if len(f0s) < 4:
        return 0.0
    f0s = np.array(f0s)
    diffs = np.abs(np.diff(f0s))
    return float(np.mean(diffs / f0s[:-1]))


def _spectral_flatness(frames: np.ndarray) -> float:
    flatness_values = []
    for frame in frames:
        spectrum = np.abs(np.fft.rfft(frame * np.hanning(len(frame)))) + 1e-10
        geo_mean = np.exp(np.mean(np.log(spectrum)))
        arith_mean = np.mean(spectrum)
        flatness_values.append(geo_mean / arith_mean)
    return float(np.mean(flatness_values))


def _hf_energy_ratio(samples: np.ndarray, sr: int, cutoff_hz: float = 7500.0) -> float:
    spectrum = np.abs(np.fft.rfft(samples))
    freqs = np.fft.rfftfreq(len(samples), d=1.0 / sr)
    total_energy = np.sum(spectrum ** 2) + 1e-10
    hf_energy = np.sum(spectrum[freqs >= cutoff_hz] ** 2)
    return float(hf_energy / total_energy)


def _pause_cv(samples: np.ndarray, sr: int) -> float:
    frame_len = max(int(sr * FRAME_MS / 1000), 1)
    hop_len = max(int(sr * HOP_MS / 1000), 1)
    energies = []
    for start in range(0, len(samples) - frame_len, hop_len):
        chunk = samples[start:start + frame_len]
        energies.append(np.sqrt(np.mean(chunk ** 2)))
    energies = np.array(energies)
    if len(energies) < 4:
        return 0.0
    threshold = 0.2 * np.sqrt(np.mean(energies ** 2))
    is_silent = energies <= threshold

    pause_lengths: List[int] = []
    run_len = 0
    for silent in is_silent:
        if silent:
            run_len += 1
        elif run_len > 0:
            pause_lengths.append(run_len)
            run_len = 0
    if run_len > 0:
        pause_lengths.append(run_len)

    if len(pause_lengths) < 3:
        return 0.0
    pause_lengths_arr = np.array(pause_lengths, dtype=float)
    mean_len = np.mean(pause_lengths_arr)
    if mean_len == 0:
        return 0.0
    return float(np.std(pause_lengths_arr) / mean_len)


def extract_features(samples: np.ndarray, sr: int) -> AudioFeatures:
    if samples.ndim > 1:
        samples = np.mean(samples, axis=1)
    samples = samples.astype(np.float64)
    peak = np.max(np.abs(samples)) or 1.0
    samples = samples / peak

    frames = _frame_signal(samples, sr)
    return AudioFeatures(
        pitch_jitter=_pitch_jitter(frames, sr),
        spectral_flatness=_spectral_flatness(frames),
        hf_energy_ratio=_hf_energy_ratio(samples, sr),
        pause_cv=_pause_cv(samples, sr),
    )


def _sigmoid_suspicion(value: float, midpoint: float, scale: float, invert: bool = False) -> float:
    x = (value - midpoint) / scale
    if invert:
        x = -x
    return float(1.0 / (1.0 + np.exp(-x)))


def score_features(features: AudioFeatures) -> Tuple[float, List[Signal]]:
    # Low jitter -> unnaturally smooth pitch -> higher suspicion.
    jitter_suspicion = _sigmoid_suspicion(features.pitch_jitter, midpoint=0.02, scale=0.01, invert=True)
    # Low spectral flatness -> overly tonal spectrum -> higher suspicion.
    flatness_suspicion = _sigmoid_suspicion(features.spectral_flatness, midpoint=0.15, scale=0.05, invert=True)
    # Low high-frequency energy -> vocoder rolloff artifact -> higher suspicion.
    hf_suspicion = _sigmoid_suspicion(features.hf_energy_ratio, midpoint=0.02, scale=0.01, invert=True)
    # Low pause-length variability -> mechanically regular prosody -> higher suspicion.
    pause_suspicion = _sigmoid_suspicion(features.pause_cv, midpoint=0.4, scale=0.15, invert=True)

    weights = {
        "pitch_stability": 0.30,
        "spectral_tonality": 0.25,
        "hf_rolloff": 0.25,
        "pause_regularity": 0.20,
    }
    confidence = (
        weights["pitch_stability"] * jitter_suspicion
        + weights["spectral_tonality"] * flatness_suspicion
        + weights["hf_rolloff"] * hf_suspicion
        + weights["pause_regularity"] * pause_suspicion
    )
    confidence = float(np.clip(confidence, 0.0, 1.0))

    signals = [
        Signal(
            name="pitch_stability",
            value=round(jitter_suspicion, 3),
            detail=f"pitch jitter={features.pitch_jitter:.4f} (lower = more suspiciously smooth)",
        ),
        Signal(
            name="spectral_tonality",
            value=round(flatness_suspicion, 3),
            detail=f"spectral flatness={features.spectral_flatness:.4f} (lower = more tonal/synthetic-like)",
        ),
        Signal(
            name="hf_rolloff",
            value=round(hf_suspicion, 3),
            detail=f"high-frequency energy ratio={features.hf_energy_ratio:.4f} (lower = vocoder-like rolloff)",
        ),
        Signal(
            name="pause_regularity",
            value=round(pause_suspicion, 3),
            detail=f"pause length CV={features.pause_cv:.4f} (lower = mechanically regular prosody)",
        ),
    ]
    return confidence, signals


def analyze_audio_bytes(data: bytes) -> AudioAnalysisResult:
    samples, sr = sf.read(io.BytesIO(data), always_2d=False)
    features = extract_features(np.asarray(samples), sr)
    confidence, signals = score_features(features)
    return AudioAnalysisResult(
        synthetic_confidence=confidence,
        rubric_points=round(confidence * 250, 1),
        signals=signals,
        summary=_summarize(confidence),
    )


def _summarize(confidence: float) -> str:
    if confidence >= 0.6:
        return "Multiple voice-cloning indicators detected: unnaturally smooth pitch, tonal spectrum, and/or vocoder-like rolloff."
    if confidence >= 0.3:
        return "Some voice-cloning indicators present; not conclusive on their own."
    return "Audio signal patterns are broadly consistent with natural human speech."
