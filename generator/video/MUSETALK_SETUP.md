# MuseTalk setup (CUDA machine required)

`face_swap.py` drives a real local checkout of
[TMElyralab/MuseTalk](https://github.com/TMElyralab/MuseTalk). It is not
vendored into this repo because it needs an NVIDIA/CUDA GPU to run at all —
confirmed by attempting a real install on the M3 Mac this project was built
on: `mmcv`'s compiled `_ext` extension fails to *load* under Apple Silicon
MPS (`symbol not found in flat namespace '__ZN2at3mps9MPSStream6commitEb'`),
not merely slow — its ops are CUDA-only.

## Steps (on a CUDA-capable machine)

```bash
# from generator/video/
git clone https://github.com/TMElyralab/MuseTalk.git
cd MuseTalk

conda create -n musetalk python==3.10
conda activate musetalk

pip install -r requirements.txt
pip install --no-cache-dir -U openmim
mim install mmengine
mim install "mmcv==2.0.1"
mim install "mmdet==3.1.0"
mim install "mmpose==1.1.0"

# ffmpeg must be on PATH, or set FFMPEG_PATH
sh download_weights.sh   # or download_weights.bat on Windows
```

This populates `MuseTalk/models/` with the checkpoints `face_swap.py`
expects (`musetalkV15/unet.pth`, `sd-vae-ft-mse`, `whisper-tiny`, DWPose,
SyncNet, face-parse-bisent, ResNet18).

## Verifying

```bash
cd generator
source venv/bin/activate  # this repo's venv, not MuseTalk's conda env —
                           # face_swap.py shells out to MuseTalk's own env
python -c "
from generator.video.face_swap import swap_face
swap_face(
    'path/to/consented_reference_face.mp4',
    'path/to/driving_audio.wav',
    'out/',
    consent_attested=True,
    subject_description='<name the consenting subject here>',
)
"
```

If `torch.cuda.is_available()` is False, `swap_face` raises
`UnsupportedHardwareError` immediately instead of attempting to run.
