"""Combines per-modality analyzer output into a single meeting risk report.

Scoring follows the hackathon rubric: voice cloning is worth up to 250
points, video face-swap up to 450 points, and text style-drift is a
bonus worth up to 100 points. The final LOW/MEDIUM/HIGH verdict is the
weighted score as a fraction of whichever modalities were actually
evaluated (so skipping the bonus text check doesn't cap the max score
at less than 100%).
"""

from typing import List, Optional

from app.schemas import (
    AudioAnalysisResult,
    FinancialContext,
    MeetingRiskReport,
    TextAnalysisResult,
    Verdict,
    VideoAnalysisResult,
)

LOW_MEDIUM_BOUNDARY = 0.25
MEDIUM_HIGH_BOUNDARY = 0.55

BASE_RECOMMENDED_ACTIONS = [
    "Independently verify the identity of the person(s) in the meeting.",
    "Call back through the company's registered communication channel (not the number/link given in the meeting).",
    "Require a second authorized approver for any fund transfer.",
    "Require multi-party approval for large financial transactions.",
]


def _verdict_for_ratio(ratio: float) -> Verdict:
    if ratio >= MEDIUM_HIGH_BOUNDARY:
        return Verdict.HIGH
    if ratio >= LOW_MEDIUM_BOUNDARY:
        return Verdict.MEDIUM
    return Verdict.LOW


def build_report(
    audio: Optional[AudioAnalysisResult] = None,
    video: Optional[VideoAnalysisResult] = None,
    text: Optional[TextAnalysisResult] = None,
    financial_context: Optional[FinancialContext] = None,
) -> MeetingRiskReport:
    if audio is None and video is None and text is None:
        raise ValueError("At least one of audio, video, or text analysis is required.")

    total_score = 0.0
    max_score = 0.0
    for result in (audio, video, text):
        if result is not None:
            total_score += result.rubric_points
            max_score += result.rubric_weight

    ratio = total_score / max_score if max_score else 0.0
    verdict = _verdict_for_ratio(ratio)

    actions: List[str] = []
    if verdict in (Verdict.MEDIUM, Verdict.HIGH):
        actions = list(BASE_RECOMMENDED_ACTIONS)

    alert_message = _build_alert_message(verdict, financial_context)

    return MeetingRiskReport(
        verdict=verdict,
        total_score=round(total_score, 1),
        max_possible_score=round(max_score, 1),
        risk_ratio=round(ratio, 4),
        audio=audio,
        video=video,
        text=text,
        financial_context=financial_context,
        alert_message=alert_message,
        recommended_actions=actions,
    )


def _build_alert_message(verdict: Verdict, financial_context: Optional[FinancialContext]) -> str:
    is_financial = bool(financial_context and financial_context.is_financial_request)

    if verdict == Verdict.HIGH:
        if is_financial:
            return "HIGH RISK — Additional Identity Verification Required before proceeding with this financial request."
        return "HIGH RISK — Additional Identity Verification Required."
    if verdict == Verdict.MEDIUM:
        return "MEDIUM RISK — Proceed with caution; consider independent verification."
    return "LOW RISK — No strong synthetic-media indicators detected."
