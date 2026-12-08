"""Unit tests for CLI, dataset integrity, and evaluation metrics."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pytest

from app import cli
from app.schemas import BatchAnalysisOutput, ReviewAnalysis
from app.stats import calculate_statistics
from evaluate import DATASET_PATH, compute_metrics, load_test_dataset, predict_keyword_baseline


def test_test_dataset_meets_size_balance_and_category_requirements() -> None:
    rows = load_test_dataset(DATASET_PATH)
    assert len(rows) >= 60

    tone_counts = {"Positive": 0, "Neutral": 0, "Negative": 0}
    for row in rows:
        assert row.tone in tone_counts
        tone_counts[row.tone] += 1

    assert tone_counts["Positive"] == 22
    assert tone_counts["Neutral"] == 22
    assert tone_counts["Negative"] == 22
    assert sum(1 for r in rows if r.is_sarcastic) >= 10
    assert sum(1 for r in rows if r.is_mixed) >= 8
    assert sum(1 for r in rows if not r.topics) >= 5


def test_compute_metrics_perfect_predictions() -> None:
    rows = load_test_dataset(DATASET_PATH)[:4]
    preds = [
        ReviewAnalysis(
            review_text=r.review_text,
            tone=r.tone,  # type: ignore[arg-type]
            topics=list(r.topics),  # type: ignore[arg-type]
            sarcasm_detected=r.is_sarcastic,
            confidence=0.95,
        )
        for r in rows
    ]
    metrics = compute_metrics(rows, preds)
    assert metrics["tone_accuracy"] == 1.0
    assert metrics["topic_exact_match_accuracy"] == 1.0
    assert metrics["misclassified_count"] == 0


def test_keyword_baseline_runs_cleanly_on_dataset() -> None:
    rows = load_test_dataset(DATASET_PATH)
    preds = [predict_keyword_baseline(r.review_text) for r in rows]
    metrics = compute_metrics(rows, preds)
    assert 0.0 <= metrics["tone_accuracy"] <= 1.0
    assert metrics["sarcastic_subset"]["count"] >= 10


def test_cli_single_text_and_csv_mocked(
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    sample_result = ReviewAnalysis(
        review_text="Məhsul əladır",
        tone="Positive",
        topics=["keyfiyyət"],
        sarcasm_detected=False,
        confidence=0.96,
    )
    with patch("app.cli.FeedbackAnalyzer") as mock_cls:
        instance = mock_cls.return_value
        instance.analyze_review.return_value = sample_result
        exit_code = cli.main(["--text", "Məhsul əladır"])

    assert exit_code == 0
    captured = json.loads(capsys.readouterr().out)
    assert captured["tone"] == "Positive"
    assert captured["topics"] == ["keyfiyyət"]

    csv_file = tmp_path / "mini.csv"
    csv_file.write_text("review_text\nMəhsul əladır\n", encoding="utf-8")
    batch_out = BatchAnalysisOutput(
        results=[sample_result],
        statistics=calculate_statistics([sample_result]),
    )
    with patch("app.cli.FeedbackAnalyzer") as mock_cls:
        instance = mock_cls.return_value
        instance.analyze_batch.return_value = batch_out
        exit_code = cli.main(["--csv", str(csv_file)])

    assert exit_code == 0
    captured_batch = json.loads(capsys.readouterr().out)
    assert captured_batch["statistics"]["total_reviews"] == 1
