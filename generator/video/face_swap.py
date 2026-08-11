"""Face-swap / talking-head video generation wrapper around MuseTalk
(TMElyralab/MuseTalk: https://github.com/TMElyralab/MuseTalk).

Red-team half of the Deepfake Shield hackathon submission: demonstrates the
video face-swap attack vector (+450 rubric points) that
../../backend/app/analysis/video.py is built to catch.

HARDWARE: MuseTalk's inference pipeline depends on mmcv/mmdet/mmpose
compiled CUDA extensions and has no CPU or Apple Silicon (MPS) support. This
was confirmed by attempting a real local install on an M3 Mac in this
project: mmcv's native `_ext` extension built successfully but fails to
*load*, raising `symbol not found in flat namespace
'__ZN2at3mps9MPSStream6commitEb'` — its compiled ops are CUDA-only, full
stop, not merely slow on other backends. This wrapper requires an
NVIDIA/CUDA machine with MuseTalk installed per MUSETALK_SETUP.md; it
raises `UnsupportedHardwareError` up front rather than silently no-op'ing
or faking a result on unsupported hardware.

SAFETY: this module never ships a specific real person's face or video. The
caller supplies a reference face (image or short video) and a driving audio
clip at runtime, gated by the same consent attestation as voice cloning.
"""

import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import yaml

from generator.consent import require_consent

DEFAULT_MUSETALK_ROOT = Path(__file__).resolve().parent / "MuseTalk"

# (unet subdir, unet filename, version arg) per MuseTalk's own inference.sh
_VERSION_CONFIG = {
    "v1.5": ("musetalkV15", "unet.pth", "v15"),
    "v1.0": ("musetalk", "pytorch_model.bin", "v1"),
}


class UnsupportedHardwareError(RuntimeError):
    """Raised when no CUDA device is available for MuseTalk inference."""


def _require_cuda() -> None:
    import torch

    if not torch.cuda.is_available():
        raise UnsupportedHardwareError(
            "MuseTalk requires an NVIDIA/CUDA GPU — its mmcv/mmdet/mmpose "
            "dependencies use compiled CUDA-only ops (confirmed: they fail "
            "to load at all under Apple Silicon MPS, not just slow). No "
            "CUDA device was found on this machine. See "
            "generator/video/MUSETALK_SETUP.md to run this on suitable "
            "hardware."
        )


@dataclass
class FaceSwapResult:
    output_dir: Path
    reference_face: Path
    driving_audio: Path


def swap_face(
    reference_face_path: str,
    driving_audio_path: str,
    output_dir: str,
    *,
    consent_attested: bool,
    subject_description: str = "unnamed reference face",
    musetalk_root: Optional[str] = None,
    version: str = "v1.5",
    bbox_shift: Optional[int] = None,
) -> FaceSwapResult:
    """Lip-sync/face-swap `reference_face_path` to `driving_audio_path` via MuseTalk.

    `reference_face_path` is an image or short video containing the face to
    puppet; `driving_audio_path` is the audio whose speech will drive the
    lip motion. Requires a working local MuseTalk checkout with downloaded
    model weights (see MUSETALK_SETUP.md) and a CUDA GPU — raises
    `UnsupportedHardwareError` rather than pretending to run on machines
    without one.
    """
    require_consent(consent_attested, subject_description)
    _require_cuda()

    if version not in _VERSION_CONFIG:
        raise ValueError(f"Unsupported version {version!r}; choose one of {list(_VERSION_CONFIG)}")
    model_subdir, unet_filename, version_arg = _VERSION_CONFIG[version]

    root = Path(musetalk_root or DEFAULT_MUSETALK_ROOT)
    if not (root / "scripts" / "inference.py").exists():
        raise FileNotFoundError(
            f"MuseTalk checkout not found at {root}. Follow "
            "generator/video/MUSETALK_SETUP.md to clone it and download weights."
        )

    ref = Path(reference_face_path)
    audio = Path(driving_audio_path)
    if not ref.exists():
        raise FileNotFoundError(f"Reference face not found: {ref}")
    if not audio.exists():
        raise FileNotFoundError(f"Driving audio not found: {audio}")

    result_dir = Path(output_dir)
    result_dir.mkdir(parents=True, exist_ok=True)

    task = {"video_path": str(ref), "audio_path": str(audio)}
    if bbox_shift is not None:
        task["bbox_shift"] = bbox_shift

    with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as cfg:
        yaml.safe_dump({"task_0": task}, cfg)
        config_path = cfg.name

    model_dir = root / "models" / model_subdir
    cmd = [
        "python3", "-m", "scripts.inference",
        "--inference_config", config_path,
        "--result_dir", str(result_dir),
        "--unet_model_path", str(model_dir / unet_filename),
        "--unet_config", str(model_dir / "musetalk.json"),
        "--version", version_arg,
    ]
    subprocess.run(cmd, cwd=str(root), check=True)

    return FaceSwapResult(output_dir=result_dir, reference_face=ref, driving_audio=audio)
