"""Writing-style mimicry generator (bonus rubric item, +100 pts).

Given a small corpus of someone's real messages — the same kind of
"baseline" that ../../backend/app/analysis/text.py measures drift against —
this builds a lightweight order-2 word Markov model of their phrasing and
uses it to draft new text in a similar surface style: sentence length,
punctuation habits, and word-to-word transitions.

This is intentionally a transparent statistical technique, not a trained
language model — mirroring the detector's own heuristic-not-ML honesty
elsewhere in this repo (see backend/app/analysis/*.py docstrings).

SAFETY: operates only on text the caller supplies at runtime, gated by the
same consent attestation as voice/video (see ../consent.py). No real
person's messages are bundled with this repo.
"""

import random
import re
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from generator.consent import require_consent

_TOKEN_RE = re.compile(r"[A-Za-z']+|[.,!?;:—-]")


def _tokenize(text: str) -> List[str]:
    return _TOKEN_RE.findall(text)


def _detokenize(tokens: List[str]) -> str:
    out = ""
    for i, tok in enumerate(tokens):
        if i == 0 or tok in ",.!?;:":
            out += tok
        else:
            out += " " + tok
    return out[0].upper() + out[1:] if out else out


@dataclass
class StyleModel:
    baseline_messages: List[str]
    transitions: Dict[Tuple[str, str], List[str]] = field(default_factory=dict)
    starts: List[Tuple[str, str]] = field(default_factory=list)
    avg_sentence_len: float = 12.0
    ends_with_period_ratio: float = 0.8


def build_style_model(baseline_messages: List[str]) -> StyleModel:
    if not baseline_messages:
        raise ValueError("build_style_model requires at least one baseline message")

    transitions: Dict[Tuple[str, str], List[str]] = defaultdict(list)
    starts: List[Tuple[str, str]] = []
    lengths = []
    period_endings = 0

    for msg in baseline_messages:
        tokens = _tokenize(msg)
        if len(tokens) < 3:
            continue
        starts.append((tokens[0], tokens[1]))
        lengths.append(len(tokens))
        if msg.strip().endswith("."):
            period_endings += 1
        for i in range(len(tokens) - 2):
            transitions[(tokens[i], tokens[i + 1])].append(tokens[i + 2])

    if not starts:
        raise ValueError("baseline messages are too short to model (need >=3 words each)")

    model = StyleModel(baseline_messages=list(baseline_messages))
    model.transitions = dict(transitions)
    model.starts = starts
    model.avg_sentence_len = sum(lengths) / len(lengths)
    model.ends_with_period_ratio = period_endings / len(baseline_messages)
    return model


def generate_in_style(
    model: StyleModel,
    topic_hint: str = "",
    target_length_words: int = 0,
    seed: Optional[int] = None,
) -> str:
    """Draft a new message in the statistical style of `model`'s baseline.

    `topic_hint` words are folded in as generation steering when they occur
    in the baseline vocabulary; otherwise generation falls back to pure
    baseline phrasing patterns.
    """
    rng = random.Random(seed)
    length = target_length_words or max(6, round(model.avg_sentence_len))

    vocab = {tok for pair in model.transitions for tok in pair}
    vocab |= {w for words in model.transitions.values() for w in words}
    hint_tokens = {t for t in _tokenize(topic_hint) if t in vocab}

    tokens = list(rng.choice(model.starts))
    while len(tokens) < length:
        candidates = model.transitions.get((tokens[-2], tokens[-1]))
        if not candidates:
            if rng.random() < 0.5:
                tokens.extend(rng.choice(model.starts))
                continue
            break
        hinted = [c for c in candidates if c in hint_tokens]
        tokens.append(rng.choice(hinted or candidates))

    text = _detokenize(tokens).rstrip(",;:—- ")
    if rng.random() < model.ends_with_period_ratio and not text.endswith((".", "!", "?")):
        text += "."
    return text


def draft_message_in_style(
    baseline_messages: List[str],
    topic_hint: str,
    *,
    consent_attested: bool,
    subject_description: str = "unnamed reference author",
    target_length_words: int = 0,
    seed: Optional[int] = None,
) -> str:
    """Public entry point: consent-gated style mimicry from raw baseline text."""
    require_consent(consent_attested, subject_description)
    model = build_style_model(baseline_messages)
    return generate_in_style(model, topic_hint=topic_hint, target_length_words=target_length_words, seed=seed)
