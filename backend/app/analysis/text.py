"""Heuristic writing-style drift analysis (stylometry).

Compares a batch of "suspect" messages against a baseline corpus of the
same person's prior communications. It does not try to imitate anyone's
writing style; it only measures how far the suspect messages drift from
the baseline on classic stylometric markers (function-word usage,
sentence-length distribution, punctuation rate, vocabulary richness) plus
TF-IDF similarity. Swap `score_text` for a trained authorship-verification
model without touching callers.
"""

import re
from dataclasses import dataclass
from typing import List, Tuple

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from app.schemas import Signal, TextAnalysisResult

_FUNCTION_WORDS = {
    "the", "a", "an", "and", "or", "but", "if", "then", "so", "because",
    "to", "of", "in", "on", "at", "for", "with", "as", "by", "is", "are",
    "was", "were", "be", "been", "this", "that", "it", "we", "you", "i",
    "will", "would", "can", "could", "should", "must", "not",
}


@dataclass
class TextFeatures:
    tfidf_similarity: float
    sentence_len_drift: float
    function_word_drift: float
    punctuation_drift: float
    vocab_richness_drift: float


def _tokenize_words(text: str) -> List[str]:
    return re.findall(r"[a-zA-ZçğıöşüÇĞİÖŞÜ']+", text.lower())


def _split_sentences(text: str) -> List[str]:
    parts = re.split(r"[.!?]+", text)
    return [p.strip() for p in parts if p.strip()]


def _function_word_ratio(words: List[str]) -> float:
    if not words:
        return 0.0
    hits = sum(1 for w in words if w in _FUNCTION_WORDS)
    return hits / len(words)


def _punctuation_rate(text: str) -> float:
    if not text:
        return 0.0
    punct = sum(1 for c in text if c in ".,!?;:-—…")
    return punct / max(len(text), 1)


def _type_token_ratio(words: List[str]) -> float:
    if not words:
        return 0.0
    return len(set(words)) / len(words)


def extract_features(baseline_messages: List[str], suspect_messages: List[str]) -> TextFeatures:
    baseline_text = " ".join(baseline_messages)
    suspect_text = " ".join(suspect_messages)

    vectorizer = TfidfVectorizer(min_df=1)
    tfidf_matrix = vectorizer.fit_transform([baseline_text, suspect_text])
    similarity = float(cosine_similarity(tfidf_matrix[0], tfidf_matrix[1])[0][0])

    baseline_words = _tokenize_words(baseline_text)
    suspect_words = _tokenize_words(suspect_text)

    baseline_sentences = _split_sentences(baseline_text)
    suspect_sentences = _split_sentences(suspect_text)
    baseline_sent_len = np.mean([len(_tokenize_words(s)) for s in baseline_sentences]) if baseline_sentences else 0.0
    suspect_sent_len = np.mean([len(_tokenize_words(s)) for s in suspect_sentences]) if suspect_sentences else 0.0
    sentence_len_drift = abs(suspect_sent_len - baseline_sent_len) / max(baseline_sent_len, 1e-6)

    baseline_fw = _function_word_ratio(baseline_words)
    suspect_fw = _function_word_ratio(suspect_words)
    function_word_drift = abs(suspect_fw - baseline_fw) / max(baseline_fw, 1e-6)

    baseline_punct = _punctuation_rate(baseline_text)
    suspect_punct = _punctuation_rate(suspect_text)
    punctuation_drift = abs(suspect_punct - baseline_punct) / max(baseline_punct, 1e-6)

    baseline_ttr = _type_token_ratio(baseline_words)
    suspect_ttr = _type_token_ratio(suspect_words)
    vocab_richness_drift = abs(suspect_ttr - baseline_ttr) / max(baseline_ttr, 1e-6)

    return TextFeatures(
        tfidf_similarity=similarity,
        sentence_len_drift=float(min(sentence_len_drift, 5.0)),
        function_word_drift=float(min(function_word_drift, 5.0)),
        punctuation_drift=float(min(punctuation_drift, 5.0)),
        vocab_richness_drift=float(min(vocab_richness_drift, 5.0)),
    )


def _sigmoid_suspicion(value: float, midpoint: float, scale: float, invert: bool = False) -> float:
    x = (value - midpoint) / scale
    if invert:
        x = -x
    return float(1.0 / (1.0 + np.exp(-x)))


def score_features(features: TextFeatures) -> Tuple[float, List[Signal]]:
    similarity_suspicion = _sigmoid_suspicion(features.tfidf_similarity, midpoint=0.35, scale=0.15, invert=True)
    sentence_suspicion = _sigmoid_suspicion(features.sentence_len_drift, midpoint=0.5, scale=0.25)
    function_word_suspicion = _sigmoid_suspicion(features.function_word_drift, midpoint=0.5, scale=0.25)
    punctuation_suspicion = _sigmoid_suspicion(features.punctuation_drift, midpoint=0.7, scale=0.3)
    vocab_suspicion = _sigmoid_suspicion(features.vocab_richness_drift, midpoint=0.5, scale=0.25)

    weights = {
        "topical_similarity": 0.25,
        "sentence_length_drift": 0.20,
        "function_word_drift": 0.30,
        "punctuation_drift": 0.10,
        "vocabulary_richness_drift": 0.15,
    }
    confidence = (
        weights["topical_similarity"] * similarity_suspicion
        + weights["sentence_length_drift"] * sentence_suspicion
        + weights["function_word_drift"] * function_word_suspicion
        + weights["punctuation_drift"] * punctuation_suspicion
        + weights["vocabulary_richness_drift"] * vocab_suspicion
    )
    confidence = float(np.clip(confidence, 0.0, 1.0))

    signals = [
        Signal(
            name="topical_similarity",
            value=round(similarity_suspicion, 3),
            detail=f"TF-IDF cosine similarity to baseline={features.tfidf_similarity:.3f}",
        ),
        Signal(
            name="sentence_length_drift",
            value=round(sentence_suspicion, 3),
            detail=f"relative sentence-length drift={features.sentence_len_drift:.3f}",
        ),
        Signal(
            name="function_word_drift",
            value=round(function_word_suspicion, 3),
            detail=f"relative function-word ratio drift={features.function_word_drift:.3f}",
        ),
        Signal(
            name="punctuation_drift",
            value=round(punctuation_suspicion, 3),
            detail=f"relative punctuation-rate drift={features.punctuation_drift:.3f}",
        ),
        Signal(
            name="vocabulary_richness_drift",
            value=round(vocab_suspicion, 3),
            detail=f"relative type-token-ratio drift={features.vocab_richness_drift:.3f}",
        ),
    ]
    return confidence, signals


def analyze_text(baseline_messages: List[str], suspect_messages: List[str]) -> TextAnalysisResult:
    features = extract_features(baseline_messages, suspect_messages)
    confidence, signals = score_features(features)
    return TextAnalysisResult(
        synthetic_confidence=confidence,
        rubric_points=round(confidence * 100, 1),
        signals=signals,
        summary=_summarize(confidence),
    )


def _summarize(confidence: float) -> str:
    if confidence >= 0.6:
        return "Suspect messages diverge sharply from the baseline writing style across several stylometric markers."
    if confidence >= 0.3:
        return "Some stylistic drift from the baseline; not conclusive on its own."
    return "Suspect messages are broadly consistent with the baseline writing style."
