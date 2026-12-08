"""Batch statistics calculation for analyzed customer reviews."""

from __future__ import annotations

from typing import Sequence

from app.schemas import (
    ALLOWED_TONES,
    ALLOWED_TOPICS,
    BatchStatistics,
    ReviewAnalysis,
)


def calculate_statistics(results: Sequence[ReviewAnalysis]) -> BatchStatistics:
    """Compute overall sentiment percentages, counts, and topic counts."""
    total = len(results)
    successful = [r for r in results if r.error is None and r.tone is not None]
    failed_count = total - len(successful)

    tone_counts: dict[str, int] = {tone: 0 for tone in ALLOWED_TONES}
    topic_counts: dict[str, int] = {topic: 0 for topic in ALLOWED_TOPICS}

    needs_review_count = 0
    sarcasm_count = 0

    for item in results:
        if item.needs_review:
            needs_review_count += 1
        if item.sarcasm_detected:
            sarcasm_count += 1
        if item.error is None and item.tone is not None:
            tone_counts[item.tone] = tone_counts.get(item.tone, 0) + 1
            for topic in item.topics:
                if topic in topic_counts:
                    topic_counts[topic] += 1

    denom = len(successful)
    tone_percentages: dict[str, float] = {
        tone: round((count / denom) * 100.0, 1) if denom > 0 else 0.0
        for tone, count in tone_counts.items()
    }

    return BatchStatistics(
        total_reviews=total,
        successful_reviews=len(successful),
        failed_reviews=failed_count,
        needs_review_count=needs_review_count,
        sarcasm_count=sarcasm_count,
        tone_counts=tone_counts,
        tone_percentages=tone_percentages,
        topic_counts=topic_counts,
    )
