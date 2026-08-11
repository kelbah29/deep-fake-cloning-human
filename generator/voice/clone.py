"""Voice-cloning wrapper around Chatterbox (resemble-ai/chatterbox).

Red-team half of the Deepfake Shield hackathon submission: demonstrates the
voice-cloning attack vector (+250 rubric points) that the detector in
../../backend/app/analysis/audio.py is built to catch.

This module never ships or hardcodes a specific real person's voice. Every
call requires a reference clip supplied by the caller at runtime and an
explicit consent attestation — see ../consent.py and ../README.md.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from generator.consent import require_consent

_MODEL = None  # lazy-loaded singleton; loading is slow, generation is not


def resolve_device() -> str:
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _get_model(device: Optional[str]):
    global _MODEL
    if _MODEL is None:
        from chatterbox.tts_turbo import ChatterboxTurboTTS

        _MODEL = ChatterboxTurboTTS.from_pretrained(device=device or resolve_device())
    return _MODEL


@dataclass
class VoiceCloneResult:
    output_path: Path
    reference_clip: Path
    text: str
    sample_rate: int


def clone_voice(
    reference_clip_path: str,
    text: str,
    output_path: str,
    *,
    consent_attested: bool,
    subject_description: str = "unnamed reference speaker",
    device: Optional[str] = None,
) -> VoiceCloneResult:
    """Synthesize `text` in the voice of the speaker in `reference_clip_path`.

    Raises `generator.consent.ConsentError` unless `consent_attested=True`.
    `reference_clip_path` should be ~10s of clean speech (per Chatterbox's
    guidance) from whoever the caller has consent to clone.
    """
    require_consent(consent_attested, subject_description)

    ref = Path(reference_clip_path)
    if not ref.exists():
        raise FileNotFoundError(f"Reference clip not found: {ref}")

    import torchaudio as ta

    model = _get_model(device)
    wav = model.generate(text, audio_prompt_path=str(ref))

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    ta.save(str(out), wav, model.sr)

    return VoiceCloneResult(output_path=out, reference_clip=ref, text=text, sample_rate=model.sr)
