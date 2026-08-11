import os
import sys

import pytest

DEMO_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "demo")
sys.path.insert(0, DEMO_DIR)

from generate_audio_fixtures import make_natural_voice, make_suspicious_voice, SR  # noqa: E402


@pytest.fixture(scope="session")
def suspicious_voice_wav_bytes():
    import io

    import soundfile as sf

    signal = make_suspicious_voice(duration_sec=4.0)
    buf = io.BytesIO()
    sf.write(buf, signal, SR, format="WAV")
    return buf.getvalue()


@pytest.fixture(scope="session")
def natural_voice_wav_bytes():
    import io

    import soundfile as sf

    signal = make_natural_voice(duration_sec=4.0)
    buf = io.BytesIO()
    sf.write(buf, signal, SR, format="WAV")
    return buf.getvalue()
