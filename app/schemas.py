"""Pydantic schemas and domain constants for Smart Feedback Analyzer."""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field, model_validator

Tone = Literal["Positive", "Neutral", "Negative"]
Topic = Literal["qiymət", "xidmət", "keyfiyyət", "çatdırılma"]

ALLOWED_TONES: tuple[Tone, ...] = ("Positive", "Neutral", "Negative")
ALLOWED_TOPICS: tuple[Topic, ...] = ("qiymət", "xidmət", "keyfiyyət", "çatdırılma")

LOW_CONFIDENCE_THRESHOLD: float = 0.6


class LLMReviewResponse(BaseModel):
    """Structured schema enforced on the Gemini model output."""

    tone: Tone = Field(
        description=(
            "Overall sentiment of the customer review: "
            "Positive, Neutral, or Negative."
        )
    )
    topics: list[Topic] = Field(
        ...,
        description=(
            "Zero or more applicable topics strictly from: "
            "qiymət, xidmət, keyfiyyət, çatdırılma. Return [] if none apply."
        ),
    )
    sarcasm_detected: bool = Field(
        description=(
            "True if the review uses sarcasm or irony where surface words "
            "sound positive/neutral but the real intent is negative/critical."
        )
    )
    confidence: float = Field(
        ge=0.0,
        le=1.0,
        description="Model confidence score between 0.0 and 1.0.",
    )

    @model_validator(mode="after")
    def _deduplicate_topics(self) -> "LLMReviewResponse":
        seen: set[Topic] = set()
        unique_topics: list[Topic] = []
        for topic in self.topics:
            if topic not in seen:
                seen.add(topic)
                unique_topics.append(topic)
        self.topics = unique_topics
        return self


class ReviewAnalysis(BaseModel):
    """Final validated analysis result returned to UI, CLI, and evaluators."""

    review_text: str
    tone: Optional[Tone] = None
    topics: list[Topic] = Field(default_factory=list)
    sarcasm_detected: bool = False
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    needs_review: bool = False
    error: Optional[str] = None
    cached: bool = False

    @model_validator(mode="after")
    def _normalize_flags(self) -> "ReviewAnalysis":
        seen: set[Topic] = set()
        unique_topics: list[Topic] = []
        for topic in self.topics:
            if topic not in seen:
                seen.add(topic)
                unique_topics.append(topic)
        self.topics = unique_topics

        if self.error is not None or self.tone is None or self.confidence < LOW_CONFIDENCE_THRESHOLD:
            self.needs_review = True
        return self


class BatchStatistics(BaseModel):
    """Aggregate sentiment and topic statistics across a batch of reviews."""

    total_reviews: int
    successful_reviews: int
    failed_reviews: int
    needs_review_count: int
    sarcasm_count: int
    tone_counts: dict[str, int]
    tone_percentages: dict[str, float]
    topic_counts: dict[str, int]


class BatchAnalysisOutput(BaseModel):
    """Combined batch output containing per-review results and summary statistics."""

    results: list[ReviewAnalysis]
    statistics: BatchStatistics
