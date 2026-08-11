"""Runs the Hong Kong fintech branch-investment scenario end to end.

The scenario (from the brief): a senior employee joins a video call,
pitches a branch investment, and $25M gets wired to a UK account — every
participant on the call turns out to have been a deepfake. This script
feeds fabricated, non-identifying demo data through the real analyzers
and prints the resulting risk report the way the dashboard would show it.

Audio and text go through the real analyzers on synthetic fixtures.
Video is the exception: we do not fabricate a face-swap of anyone, real
or fictional, so the video branch here builds an illustrative
VideoFeatures object from numbers representative of the documented
deepfake indicators (see app/analysis/video.py docstring) and runs it
through the *same* scoring function a real analyzed clip would use. This
is clearly not a claim that a video was analyzed — run
`POST /api/analyze/meeting` with an actual recording for that.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))

from app.analysis import audio as audio_analysis  # noqa: E402
from app.analysis import text as text_analysis  # noqa: E402
from app.analysis.video import VideoFeatures, score_features as score_video_features  # noqa: E402
from app.risk_engine import build_report  # noqa: E402
from app.schemas import FinancialContext, VideoAnalysisResult  # noqa: E402

FIXTURES_DIR = os.path.join(os.path.dirname(__file__), "fixtures")

BASELINE_MESSAGES = [
    "Hi team, sharing the branch investment memo ahead of Thursday, happy to take questions.",
    "Thanks everyone for the review, I'll route the signed term sheet through legal as usual.",
    "Let's reconvene next week once finance has run the numbers, no rush on this end.",
]

SUSPECT_MESSAGES = [
    "URGENT — the branch investment transfer has to go out today, do not wait on the usual sign-off.",
    "This is time critical, please wire the $25M now, I'll explain the details afterward.",
    "Use this call and this channel only for confirmation, do not phone the office line.",
]


def build_illustrative_video_result() -> VideoAnalysisResult:
    features = VideoFeatures(
        blink_rate_per_min=2.5,
        face_detection_rate=0.94,
        bbox_jitter=0.045,
        edge_blend_discontinuity=0.95,
        fps=25.0,
        n_frames_analyzed=120,
    )
    confidence, signals = score_video_features(features)
    return VideoAnalysisResult(
        synthetic_confidence=confidence,
        rubric_points=round(confidence * 450, 1),
        signals=signals,
        summary="[ILLUSTRATIVE] Representative face-swap indicator profile — not derived from an analyzed video file.",
    )


def main() -> None:
    with open(os.path.join(FIXTURES_DIR, "suspicious_voice.wav"), "rb") as f:
        audio_result = audio_analysis.analyze_audio_bytes(f.read())

    text_result = text_analysis.analyze_text(BASELINE_MESSAGES, SUSPECT_MESSAGES)
    video_result = build_illustrative_video_result()

    financial_context = FinancialContext(
        is_financial_request=True,
        amount_usd=25_000_000,
        destination_note="Wire transfer requested to a UK account",
    )

    report = build_report(
        audio=audio_result,
        video=video_result,
        text=text_result,
        financial_context=financial_context,
    )

    print("=" * 72)
    print("DEEPFAKE SHIELD — Demo Scenario: Hong Kong Branch Investment Call")
    print("=" * 72)
    print(f"Financial context: ${financial_context.amount_usd:,.0f} -> {financial_context.destination_note}")
    print()
    for label, result in (("Audio", audio_result), ("Video", video_result), ("Text", text_result)):
        print(f"[{label}] confidence={result.synthetic_confidence:.2f}  "
              f"points={result.rubric_points}/{result.rubric_weight}")
        print(f"   {result.summary}")
    print()
    print(f"Total score: {report.total_score} / {report.max_possible_score} "
          f"({report.risk_ratio:.0%})")
    print()
    print(f"  {report.alert_message}")
    print()
    if report.recommended_actions:
        print("Recommended actions (advisory only — a human makes the final call):")
        for action in report.recommended_actions:
            print(f"  - {action}")
    print("=" * 72)


if __name__ == "__main__":
    main()
