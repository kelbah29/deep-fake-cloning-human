import pytest

from generator.consent import ConsentError
from generator.voice.clone import clone_voice


def test_clone_voice_requires_consent(tmp_path):
    with pytest.raises(ConsentError):
        clone_voice(str(tmp_path / "missing.wav"), "hello", str(tmp_path / "out.wav"), consent_attested=False)


def test_clone_voice_raises_on_missing_reference(tmp_path):
    with pytest.raises(FileNotFoundError):
        clone_voice(
            str(tmp_path / "missing.wav"), "hello", str(tmp_path / "out.wav"),
            consent_attested=True, subject_description="synthetic test persona",
        )


def test_clone_voice_calls_model_and_saves(tmp_path, monkeypatch):
    ref = tmp_path / "ref.wav"
    ref.write_bytes(b"not a real wav, just needs to exist")
    out = tmp_path / "nested" / "out.wav"

    calls = {}

    class FakeModel:
        sr = 24000

        def generate(self, text, audio_prompt_path):
            calls["generate"] = (text, audio_prompt_path)
            return "fake-wav-tensor"

    def fake_get_model(device):
        calls["device"] = device
        return FakeModel()

    def fake_save(path, wav, sr):
        calls["save"] = (path, wav, sr)

    monkeypatch.setattr("generator.voice.clone._get_model", fake_get_model)
    monkeypatch.setattr("torchaudio.save", fake_save)

    result = clone_voice(
        str(ref), "hello there", str(out),
        consent_attested=True, subject_description="synthetic test persona",
    )

    assert calls["generate"] == ("hello there", str(ref))
    assert calls["save"] == (str(out), "fake-wav-tensor", 24000)
    assert out.parent.exists()
    assert result.sample_rate == 24000
    assert result.output_path == out
