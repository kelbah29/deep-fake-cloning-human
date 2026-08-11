import pytest

from generator.consent import ConsentError
from generator.text.style_clone import build_style_model, draft_message_in_style, generate_in_style

BASELINE = [
    "Hi team, sharing the branch investment memo ahead of Thursday, happy to take questions.",
    "Thanks everyone for the review, I will route the signed term sheet through legal as usual.",
    "Lets reconvene next week once finance has run the numbers, no rush on this end.",
    "Quick note before the weekend, the branch numbers look solid and legal is nearly done.",
]


def test_build_style_model_requires_baseline():
    with pytest.raises(ValueError):
        build_style_model([])


def test_build_style_model_requires_multi_word_messages():
    with pytest.raises(ValueError):
        build_style_model(["hi", "ok"])


def test_generate_in_style_is_deterministic_with_seed():
    model = build_style_model(BASELINE)
    a = generate_in_style(model, topic_hint="transfer funds", seed=7)
    b = generate_in_style(model, topic_hint="transfer funds", seed=7)
    assert a == b


def test_generate_in_style_no_dangling_comma_before_period():
    model = build_style_model(BASELINE)
    for seed in range(20):
        text = generate_in_style(model, topic_hint="urgent wire transfer", seed=seed)
        assert ",." not in text
        assert text[0].isupper()


def test_draft_message_in_style_requires_consent():
    with pytest.raises(ConsentError):
        draft_message_in_style(BASELINE, "wire funds", consent_attested=False)


def test_draft_message_in_style_returns_text():
    text = draft_message_in_style(
        BASELINE, "wire funds", consent_attested=True, subject_description="synthetic demo persona", seed=1
    )
    assert isinstance(text, str) and len(text) > 0
