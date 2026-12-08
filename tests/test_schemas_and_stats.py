"""Unit tests for Pydantic schemas and batch statistics calculation."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from app.schemas import LLMReviewResponse, ReviewAnalysis
from app.stats import calculate_statistics


def test_llm_review_response_deduplicates_topics_and_validates_bounds() -> None:
    parsed = LLMReviewResponse(
        tone="Neutral",
        topics=["çatdırılma", "keyfiyyət", "çatdırılma"],
        sarcasm_detected=False,
        confidence=0.85,
    )
    assert parsed.topics == ["çatdırılma", "keyfiyyət"]

    with pytest.raises(ValidationError):
        LLMReviewResponse(
            tone="Unknown",  # type: ignore[arg-type]
            topics=[],
            sarcasm_detected=False,
            confidence=0.9,
        )

    with pytest.raises(ValidationError):
        LLMReviewResponse(
            tone="Positive",
            topics=["unknown_topic"],  # type: ignore[list-item]
            sarcasm_detected=False,
            confidence=0.9,
        )

    with pytest.raises(ValidationError):
        LLMReviewResponse(
            tone="Positive",
            topics=[],
            sarcasm_detected=False,
            confidence=1.5,
        )


def test_review_analysis_sets_needs_review_on_low_confidence_or_error() -> None:
    low_conf = ReviewAnalysis(
        review_text="Normaldır",
        tone="Neutral",
        topics=[],
        sarcasm_detected=False,
        confidence=0.55,
    )
    assert low_conf.needs_review is True

    high_conf = ReviewAnalysis(
        review_text="Əladır!",
        tone="Positive",
        topics=["keyfiyyət"],
        sarcasm_detected=False,
        confidence=0.92,
    )
    assert high_conf.needs_review is False

    errored = ReviewAnalysis(
        review_text="Test",
        error="API error",
    )
    assert errored.needs_review is True


def test_calculate_statistics_computes_percentages_and_topic_counts() -> None:
    items = [
        ReviewAnalysis(
            review_text="r1",
            tone="Positive",
            topics=["qiymət", "keyfiyyət"],
            sarcasm_detected=False,
            confidence=0.9,
        ),
        ReviewAnalysis(
            review_text="r2",
            tone="Positive",
            topics=["çatdırılma"],
            sarcasm_detected=False,
            confidence=0.8,
        ),
        ReviewAnalysis(
            review_text="r3",
            tone="Negative",
            topics=["çatdırılma", "xidmət"],
            sarcasm_detected=True,
            confidence=0.88,
        ),
        ReviewAnalysis(
            review_text="r4",
            tone="Neutral",
            topics=[],
            sarcasm_detected=False,
            confidence=0.5,
        ),
        ReviewAnalysis(
            review_text="r5",
            error="Invalid JSON",
        ),
    ]

    stats = calculate_statistics(items)
    assert stats.total_reviews == 5
    assert stats.successful_reviews == 4
    assert stats.failed_reviews == 1
    assert stats.needs_review_count == 2
    assert stats.sarcasm_count == 1
    assert stats.tone_counts == {"Positive": 2, "Neutral": 1, "Negative": 1}
    assert stats.tone_percentages == {"Positive": 50.0, "Neutral": 25.0, "Negative": 25.0}
    assert stats.topic_counts == {
        "qiymət": 1,
        "xidmət": 1,
        "keyfiyyət": 1,
        "çatdırılma": 2,
    }
