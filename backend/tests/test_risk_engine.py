import pytest

from app.risk_engine import build_report
from app.schemas import AudioAnalysisResult, FinancialContext, Signal, TextAnalysisResult, Verdict, VideoAnalysisResult


def _audio(confidence: float) -> AudioAnalysisResult:
    return AudioAnalysisResult(
        synthetic_confidence=confidence,
        rubric_points=round(confidence * 250, 1),
        signals=[Signal(name="x", value=confidence, detail="d")],
        summary="s",
    )


def _video(confidence: float) -> VideoAnalysisResult:
    return VideoAnalysisResult(
        synthetic_confidence=confidence,
        rubric_points=round(confidence * 450, 1),
        signals=[Signal(name="x", value=confidence, detail="d")],
        summary="s",
    )


def _text(confidence: float) -> TextAnalysisResult:
    return TextAnalysisResult(
        synthetic_confidence=confidence,
        rubric_points=round(confidence * 100, 1),
        signals=[Signal(name="x", value=confidence, detail="d")],
        summary="s",
    )


def test_requires_at_least_one_modality():
    with pytest.raises(ValueError):
        build_report()


def test_low_risk_has_no_recommended_actions():
    report = build_report(audio=_audio(0.05), video=_video(0.05))
    assert report.verdict == Verdict.LOW
    assert report.recommended_actions == []


def test_high_risk_triggers_recommended_actions_and_financial_message():
    report = build_report(
        audio=_audio(0.9),
        video=_video(0.9),
        text=_text(0.9),
        financial_context=FinancialContext(is_financial_request=True, amount_usd=25_000_000),
    )
    assert report.verdict == Verdict.HIGH
    assert len(report.recommended_actions) == 4
    assert "Additional Identity Verification Required" in report.alert_message
    assert "financial request" in report.alert_message


def test_max_score_reflects_only_provided_modalities():
    report = build_report(audio=_audio(0.5))
    assert report.max_possible_score == 250.0

    report_two = build_report(audio=_audio(0.5), video=_video(0.5))
    assert report_two.max_possible_score == 700.0

    report_three = build_report(audio=_audio(0.5), video=_video(0.5), text=_text(0.5))
    assert report_three.max_possible_score == 800.0


def test_medium_risk_boundary():
    # 0.25 * 250 = 62.5 -> ratio exactly at LOW/MEDIUM boundary
    report = build_report(audio=_audio(0.25))
    assert report.verdict == Verdict.MEDIUM
