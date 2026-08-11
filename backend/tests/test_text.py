from app.analysis.text import analyze_text

BASELINE = [
    "Hi team, sharing the branch investment memo ahead of Thursday, happy to take questions.",
    "Thanks everyone for the review, I'll route the signed term sheet through legal as usual.",
    "Let's reconvene next week once finance has run the numbers, no rush on this end.",
]

DRIFTED = [
    "URGENT — the branch investment transfer has to go out today, do not wait on the usual sign-off.",
    "This is time critical, please wire the funds now, I'll explain the details afterward.",
    "Use this call and this channel only for confirmation, do not phone the office line.",
]

SIMILAR = [
    "Hi team, quick follow up on the branch investment memo, sending the updated deck shortly.",
    "Thanks for the review yesterday, I'll loop in finance and legal this morning as discussed.",
    "Let's plan to reconvene once the numbers are back, no rush from my side on timing.",
]


def test_confidence_bounded():
    result = analyze_text(BASELINE, DRIFTED)
    assert 0.0 <= result.synthetic_confidence <= 1.0
    assert result.rubric_points == round(result.synthetic_confidence * 100, 1)
    assert len(result.signals) == 5


def test_drifted_style_scores_higher_than_similar_style():
    drifted = analyze_text(BASELINE, DRIFTED)
    similar = analyze_text(BASELINE, SIMILAR)
    assert drifted.synthetic_confidence > similar.synthetic_confidence


def test_identical_messages_score_low():
    result = analyze_text(BASELINE, BASELINE)
    assert result.synthetic_confidence < 0.3
