import pytest

from generator.consent import ConsentError
from generator.video.face_swap import UnsupportedHardwareError, swap_face


def test_consent_checked_before_hardware(tmp_path, monkeypatch):
    # even on a machine with no CUDA, the consent error should fire first
    monkeypatch.setattr("torch.cuda.is_available", lambda: False)
    with pytest.raises(ConsentError):
        swap_face(str(tmp_path / "face.mp4"), str(tmp_path / "a.wav"), str(tmp_path / "out"), consent_attested=False)


def test_raises_unsupported_hardware_without_cuda(tmp_path, monkeypatch):
    monkeypatch.setattr("torch.cuda.is_available", lambda: False)
    with pytest.raises(UnsupportedHardwareError):
        swap_face(
            str(tmp_path / "face.mp4"), str(tmp_path / "a.wav"), str(tmp_path / "out"),
            consent_attested=True, subject_description="synthetic test persona",
        )


def test_raises_missing_musetalk_checkout_when_cuda_available(tmp_path, monkeypatch):
    monkeypatch.setattr("torch.cuda.is_available", lambda: True)
    with pytest.raises(FileNotFoundError, match="MuseTalk checkout not found"):
        swap_face(
            str(tmp_path / "face.mp4"), str(tmp_path / "a.wav"), str(tmp_path / "out"),
            consent_attested=True, subject_description="synthetic test persona",
            musetalk_root=str(tmp_path / "no_such_musetalk_dir"),
        )


def test_builds_correct_command_when_available(tmp_path, monkeypatch):
    monkeypatch.setattr("torch.cuda.is_available", lambda: True)

    musetalk_root = tmp_path / "MuseTalk"
    (musetalk_root / "scripts").mkdir(parents=True)
    (musetalk_root / "scripts" / "inference.py").write_text("# stub")

    face = tmp_path / "face.mp4"
    face.write_bytes(b"stub")
    audio = tmp_path / "driving.wav"
    audio.write_bytes(b"stub")
    out_dir = tmp_path / "results"

    captured = {}

    def fake_run(cmd, cwd, check):
        captured["cmd"] = cmd
        captured["cwd"] = cwd
        captured["check"] = check

    monkeypatch.setattr("subprocess.run", fake_run)

    result = swap_face(
        str(face), str(audio), str(out_dir),
        consent_attested=True, subject_description="synthetic test persona",
        musetalk_root=str(musetalk_root), version="v1.5",
    )

    cmd = captured["cmd"]
    assert cmd[:3] == ["python3", "-m", "scripts.inference"]
    assert "--result_dir" in cmd and str(out_dir) in cmd
    assert str(musetalk_root / "models" / "musetalkV15" / "unet.pth") in cmd
    assert str(musetalk_root / "models" / "musetalkV15" / "musetalk.json") in cmd
    assert cmd[cmd.index("--version") + 1] == "v15"
    assert captured["cwd"] == str(musetalk_root)
    assert result.output_dir == out_dir
