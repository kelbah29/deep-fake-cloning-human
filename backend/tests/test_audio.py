from app.analysis.audio import analyze_audio_bytes


def test_confidence_bounded(suspicious_voice_wav_bytes):
    result = analyze_audio_bytes(suspicious_voice_wav_bytes)
    assert 0.0 <= result.synthetic_confidence <= 1.0
    assert result.rubric_points == round(result.synthetic_confidence * 250, 1)
    assert len(result.signals) == 4


def test_suspicious_scores_higher_than_natural(suspicious_voice_wav_bytes, natural_voice_wav_bytes):
    suspicious = analyze_audio_bytes(suspicious_voice_wav_bytes)
    natural = analyze_audio_bytes(natural_voice_wav_bytes)
    assert suspicious.synthetic_confidence > natural.synthetic_confidence


def test_signal_names_present(suspicious_voice_wav_bytes):
    result = analyze_audio_bytes(suspicious_voice_wav_bytes)
    names = {s.name for s in result.signals}
    assert names == {"pitch_stability", "spectral_tonality", "hf_rolloff", "pause_regularity"}
