"""Generates two synthetic WAV fixtures for exercising the audio analyzer.

Neither fixture is a recording or clone of any real person's voice. They
are procedurally generated signals shaped to resemble, at a coarse
signal-processing level, (a) the smooth-pitch / band-limited / regular-pause
character associated with neural TTS output, and (b) ordinary noisy human
speech, purely so the heuristic detector has something meaningful to score.
"""

import os

import numpy as np
import soundfile as sf

SR = 22050
OUT_DIR = os.path.join(os.path.dirname(__file__), "fixtures")


def _syllable_envelope(n_samples: int, sr: int, syllable_hz: float = 4.0) -> np.ndarray:
    t = np.arange(n_samples) / sr
    env = 0.5 + 0.5 * np.sin(2 * np.pi * syllable_hz * t)
    return np.clip(env, 0.05, 1.0)


def make_suspicious_voice(duration_sec: float = 6.0) -> np.ndarray:
    """Very stable pitch, tonal harmonics, hard low-pass, mechanically regular pauses."""
    n = int(duration_sec * SR)
    t = np.arange(n) / SR

    f0 = 120.0 + 0.5 * np.sin(2 * np.pi * 0.2 * t)  # near-zero jitter
    signal = np.zeros(n)
    for harmonic in range(1, 6):
        signal += (1.0 / harmonic) * np.sin(2 * np.pi * f0 * harmonic * t)
    signal *= _syllable_envelope(n, SR)

    # Hard band-limit ~ vocoder rolloff artifact.
    spectrum = np.fft.rfft(signal)
    freqs = np.fft.rfftfreq(n, d=1.0 / SR)
    spectrum[freqs > 6500] = 0
    signal = np.fft.irfft(spectrum, n)

    # Mechanically regular pauses: mute every other 1.0s block for exactly 0.3s.
    block = int(1.0 * SR)
    pause = int(0.3 * SR)
    for start in range(0, n, block):
        signal[start:start + pause] *= 0.02

    signal += np.random.default_rng(0).normal(0, 0.003, n)
    signal /= np.max(np.abs(signal)) + 1e-9
    return signal


def make_natural_voice(duration_sec: float = 6.0) -> np.ndarray:
    """Randomly wandering pitch, broadband noise, irregular pauses."""
    rng = np.random.default_rng(42)
    n = int(duration_sec * SR)
    t = np.arange(n) / SR

    jitter_walk = np.cumsum(rng.normal(0, 1.2, n)) / SR
    f0 = 110.0 + 12.0 * np.sin(2 * np.pi * 0.15 * t) + jitter_walk * 5
    signal = np.zeros(n)
    for harmonic in range(1, 8):
        phase = rng.uniform(0, 2 * np.pi)
        signal += (1.0 / harmonic) * np.sin(2 * np.pi * f0 * harmonic * t + phase)
    signal *= _syllable_envelope(n, SR, syllable_hz=3.3)
    signal += rng.normal(0, 0.02, n)  # breath / mic noise across full band

    # Irregular pauses at random offsets/durations.
    pos = 0
    while pos < n:
        gap = int(rng.uniform(0.6, 1.6) * SR)
        pos += gap
        pause_len = int(rng.uniform(0.1, 0.5) * SR)
        signal[pos:pos + pause_len] *= 0.05
        pos += pause_len

    signal /= np.max(np.abs(signal)) + 1e-9
    return signal


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    suspicious = make_suspicious_voice()
    natural = make_natural_voice()
    sf.write(os.path.join(OUT_DIR, "suspicious_voice.wav"), suspicious, SR)
    sf.write(os.path.join(OUT_DIR, "natural_voice.wav"), natural, SR)
    print(f"Wrote fixtures to {OUT_DIR}")


if __name__ == "__main__":
    main()
