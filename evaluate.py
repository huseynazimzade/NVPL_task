"""Evaluation and ablation script for Smart Feedback Analyzer."""

from __future__ import annotations

import argparse
import csv
import json
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

from dotenv import load_dotenv

from app.analyzer import DEFAULT_MODEL, FeedbackAnalyzer, MissingAPIKeyError
from app.schemas import ALLOWED_TONES, ALLOWED_TOPICS, ReviewAnalysis

DATASET_PATH = Path("data/test_reviews.csv")
RESULTS_JSON_PATH = Path("results/evaluation.json")
RESULTS_MD_PATH = Path("results/evaluation.md")


@dataclass(frozen=True)
class GoldExample:
    """Ground-truth annotated review from data/test_reviews.csv."""

    id: int
    review_text: str
    tone: str
    topics: tuple[str, ...]
    is_sarcastic: bool
    is_mixed: bool
    notes: str


def load_test_dataset(path: Path = DATASET_PATH) -> list[GoldExample]:
    """Load ground-truth test reviews from CSV."""
    rows: list[GoldExample] = []
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            raw_topics = (row.get("topics") or "").strip()
            topics = tuple(t.strip() for t in raw_topics.split("|") if t.strip())
            rows.append(
                GoldExample(
                    id=int(row["id"]),
                    review_text=row["review_text"].strip(),
                    tone=row["tone"].strip(),
                    topics=topics,
                    is_sarcastic=row["is_sarcastic"].strip().lower() == "true",
                    is_mixed=row["is_mixed"].strip().lower() == "true",
                    notes=(row.get("notes") or "").strip(),
                )
            )
    return rows


# ---------------------------------------------------------------------------
# Simple keyword-based rules baseline (for measurable comparison against LLM)
# ---------------------------------------------------------------------------

_POSITIVE_KEYWORDS: tuple[str, ...] = (
    "əla",
    "ela",
    "super",
    "yaxşı",
    "yaxsi",
    "razı",
    "razi",
    "təşəkkür",
    "tesekkur",
    "münasib",
    "munasib",
    "sərfəli",
    "serfeli",
    "sürətli",
    "suretli",
    "möhkəm",
    "mohkem",
    "mükəmməl",
    "mukemmel",
    "tövsiyə",
    "tovsiye",
    "məsləhət",
    "meslehet",
    "bəyəndim",
    "beyendim",
    "bomba",
    "problemsiz",
    "nəzakətli",
    "nezaketli",
    "mədəni",
    "medeni",
    "xoş",
    "xosh",
    "orijinal",
    "möhtəşəm",
    "mohtesem",
    "afərin",
    "aferin",
    "bravo",
    "halal",
    "heyran",
    "sağ ol",
    "sag ol",
    "отличн",
    "быстр",
    "спасибо",
    "great",
    "fair",
    "decent",
)

_NEGATIVE_KEYWORDS: tuple[str, ...] = (
    "gecik",
    "ləng",
    "leng",
    "baha",
    "kobud",
    "qırıq",
    "qiriq",
    "bərbad",
    "berbad",
    "pis",
    "məyus",
    "meyus",
    "peşman",
    "pesman",
    "brak",
    "cırıl",
    "ciril",
    "xarab",
    "əzil",
    "ezil",
    "yoxdur",
    "tapılmadı",
    "tapilmadi",
    "verməz",
    "vermerem",
    "vermir",
    "etməyəcəyəm",
    "itki",
    "sıfır",
    "sifir",
    "yarımçıq",
    "yarimciq",
    "korlan",
    "soyuq",
    "uzandi",
    "uzandı",
    "qapatdı",
    "qapatdi",
    "плохо",
    "завышен",
    "slow",
    "bad",
)

_TOPIC_KEYWORDS: dict[str, tuple[str, ...]] = {
    "qiymət": (
        "qiymət",
        "qiymet",
        "qimet",
        "baha",
        "ucuz",
        "manat",
        "endirim",
        "büdcə",
        "budce",
        "sərfəli",
        "serfeli",
        "məbləğ",
        "mebleg",
        "pullar",
        "price",
        "цена",
    ),
    "xidmət": (
        "xidmət",
        "xidmet",
        "servis",
        "operator",
        "satıcı",
        "satici",
        "dəstək",
        "destek",
        "cavab",
        "nəzakət",
        "nezaket",
        "mədəni",
        "medeni",
        "kobud",
        "təmsilçi",
        "temsilci",
        "münasibət",
        "munasibet",
        "service",
        "support",
    ),
    "keyfiyyət": (
        "keyfiyyət",
        "keyfiyyet",
        "keyfiyet",
        "material",
        "parça",
        "parca",
        "dikiş",
        "dikis",
        "qırıq",
        "qiriq",
        "xarab",
        "cırıl",
        "ciril",
        "brak",
        "plastik",
        "orijinal",
        "işləmə",
        "isleme",
        "möhkəm",
        "mohkem",
        "rəng",
        "reng",
        "ölçü",
        "olcu",
        "качество",
        "quality",
    ),
    "çatdırılma": (
        "çatdır",
        "catdir",
        "kuryer",
        "sifariş",
        "sifaris",
        "gəldi",
        "geldi",
        "gətir",
        "getir",
        "gecik",
        "ləng",
        "leng",
        "qablaş",
        "qablas",
        "paket",
        "qutu",
        "ünvan",
        "unvan",
        "доставк",
        "delivery",
    ),
}


def predict_keyword_baseline(review_text: str) -> ReviewAnalysis:
    """Predict tone and topics using simple keyword matching rules."""
    lowered = review_text.lower()
    pos_hits = sum(1 for kw in _POSITIVE_KEYWORDS if kw in lowered)
    neg_hits = sum(1 for kw in _NEGATIVE_KEYWORDS if kw in lowered)

    if pos_hits > 0 and neg_hits > 0:
        tone = "Neutral"
    elif pos_hits > neg_hits:
        tone = "Positive"
    elif neg_hits > pos_hits:
        tone = "Negative"
    else:
        tone = "Neutral"

    topics = [
        topic
        for topic, keywords in _TOPIC_KEYWORDS.items()
        if any(kw in lowered for kw in keywords)
    ]

    return ReviewAnalysis(
        review_text=review_text,
        tone=tone,  # type: ignore[arg-type]
        topics=topics,  # type: ignore[arg-type]
        sarcasm_detected=False,
        confidence=0.65,
    )


# ---------------------------------------------------------------------------
# Metrics computation
# ---------------------------------------------------------------------------


def _safe_prf(tp: int, fp: int, fn: int) -> dict[str, float]:
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (
        (2 * precision * recall / (precision + recall))
        if (precision + recall) > 0
        else 0.0
    )
    return {
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "support": tp + fn,
    }


def compute_metrics(
    gold_rows: Sequence[GoldExample],
    predictions: Sequence[ReviewAnalysis],
) -> dict[str, Any]:
    """Compute tone, macro-F1, confusion matrix, topic, and sarcasm metrics."""
    total = len(gold_rows)
    tone_correct = 0
    error_count = 0

    confusion: dict[str, dict[str, int]] = {
        gold_t: {pred_t: 0 for pred_t in (*ALLOWED_TONES, "ERROR")}
        for gold_t in ALLOWED_TONES
    }

    sarcastic_total = 0
    sarcastic_tone_correct = 0
    sarcastic_flag_tp = 0

    topic_tp = {t: 0 for t in ALLOWED_TOPICS}
    topic_fp = {t: 0 for t in ALLOWED_TOPICS}
    topic_fn = {t: 0 for t in ALLOWED_TOPICS}
    topic_exact_match = 0

    misclassified: list[dict[str, Any]] = []

    for gold, pred in zip(gold_rows, predictions):
        pred_tone = pred.tone if (pred.error is None and pred.tone is not None) else "ERROR"
        if pred.error is not None or pred.tone is None:
            error_count += 1

        confusion[gold.tone][pred_tone] = confusion[gold.tone].get(pred_tone, 0) + 1

        tone_match = pred_tone == gold.tone
        if tone_match:
            tone_correct += 1

        if gold.is_sarcastic:
            sarcastic_total += 1
            if tone_match:
                sarcastic_tone_correct += 1
            if pred.sarcasm_detected:
                sarcastic_flag_tp += 1

        gold_topic_set = set(gold.topics)
        pred_topic_set = set(pred.topics) if pred.error is None else set()
        if gold_topic_set == pred_topic_set:
            topic_exact_match += 1

        for topic in ALLOWED_TOPICS:
            in_gold = topic in gold_topic_set
            in_pred = topic in pred_topic_set
            if in_gold and in_pred:
                topic_tp[topic] += 1
            elif in_pred and not in_gold:
                topic_fp[topic] += 1
            elif in_gold and not in_pred:
                topic_fn[topic] += 1

        if not tone_match or gold_topic_set != pred_topic_set:
            misclassified.append(
                {
                    "id": gold.id,
                    "review_text": gold.review_text,
                    "gold_tone": gold.tone,
                    "pred_tone": pred_tone,
                    "gold_topics": list(gold.topics),
                    "pred_topics": list(pred.topics),
                    "is_sarcastic": gold.is_sarcastic,
                    "pred_sarcasm_detected": pred.sarcasm_detected,
                    "confidence": pred.confidence,
                    "error": pred.error,
                }
            )

    per_class_tone: dict[str, dict[str, float]] = {}
    for cls in ALLOWED_TONES:
        tp = confusion[cls][cls]
        fp = sum(confusion[g][cls] for g in ALLOWED_TONES if g != cls)
        fn = sum(confusion[cls][p] for p in (*ALLOWED_TONES, "ERROR") if p != cls)
        per_class_tone[cls] = _safe_prf(tp, fp, fn)

    macro_f1 = round(
        sum(per_class_tone[c]["f1"] for c in ALLOWED_TONES) / len(ALLOWED_TONES),
        4,
    )

    per_topic: dict[str, dict[str, float]] = {
        topic: _safe_prf(topic_tp[topic], topic_fp[topic], topic_fn[topic])
        for topic in ALLOWED_TOPICS
    }
    topic_macro_f1 = round(
        sum(per_topic[t]["f1"] for t in ALLOWED_TOPICS) / len(ALLOWED_TOPICS),
        4,
    )

    return {
        "status": "completed",
        "total_examples": total,
        "error_count": error_count,
        "tone_accuracy": round(tone_correct / total, 4) if total > 0 else 0.0,
        "macro_f1": macro_f1,
        "per_class_tone": per_class_tone,
        "confusion_matrix": confusion,
        "topic_macro_f1": topic_macro_f1,
        "topic_exact_match_accuracy": round(topic_exact_match / total, 4) if total > 0 else 0.0,
        "per_topic": per_topic,
        "sarcastic_subset": {
            "count": sarcastic_total,
            "tone_accuracy": (
                round(sarcastic_tone_correct / sarcastic_total, 4)
                if sarcastic_total > 0
                else 0.0
            ),
            "sarcasm_flag_recall": (
                round(sarcastic_flag_tp / sarcastic_total, 4)
                if sarcastic_total > 0
                else 0.0
            ),
        },
        "misclassified_count": len(misclassified),
        "misclassified_examples": misclassified,
    }


def _format_pct(value: float | None) -> str:
    if value is None:
        return "N/A"
    return f"{value * 100:.1f}%"


def _render_markdown_report(payload: dict[str, Any]) -> str:
    systems = payload["systems"]
    baseline = systems["keyword_baseline"]
    llm_full = systems["llm_with_sarcasm"]
    llm_no_sarcasm = systems["llm_without_sarcasm"]

    lines: list[str] = [
        "# Smart Feedback Analyzer — Qiymətləndirmə Hesabatı",
        "",
        f"- **Tarix (UTC):** {payload['timestamp_utc']}",
        f"- **Test dəsti:** `{payload['dataset_path']}` ({payload['dataset_summary']['total']} rəy: "
        f"{payload['dataset_summary']['tone_distribution']}, "
        f"{payload['dataset_summary']['sarcastic_count']} sarkastik, "
        f"{payload['dataset_summary']['mixed_count']} qarışıq, "
        f"{payload['dataset_summary']['no_topic_count']} mövzusuz)",
        f"- **Model:** `{payload['model']}`",
        "",
        "## 1. Ümumi Müqayisə (LLM vs Keyword Baseline vs Ablation)",
        "",
        "| Sistem | Status | Ton Dəqiqliyi | Macro-F1 | Mövzu Macro-F1 | Sarkastik Alt-dəst Dəqiqliyi |",
        "|---|---|---:|---:|---:|---:|",
    ]

    for label, entry in (
        ("Keyword Rules Baseline", baseline),
        ("LLM (Sarkazm təlimatı OLMADAN — Ablation)", llm_no_sarcasm),
        ("LLM (Sarkazm təlimatı İLƏ — Tam sistem)", llm_full),
    ):
        if entry["status"] != "completed":
            lines.append(
                f"| {label} | {entry['status']} | N/A (API açarı tələb olunur) | N/A | N/A | N/A |"
            )
        else:
            lines.append(
                f"| {label} | completed | {_format_pct(entry['tone_accuracy'])} | "
                f"{entry['macro_f1']:.4f} | {entry['topic_macro_f1']:.4f} | "
                f"{_format_pct(entry['sarcastic_subset']['tone_accuracy'])} |"
            )

    if llm_full["status"] != "completed":
        lines.extend(
            [
                "",
                "> **Qeyd:** Real `GEMINI_API_KEY` mühitdə təyin olunmadığı üçün LLM və sarkazm ablasiya "
                "nəticələri hələ icra edilməyib. Uydurma rəqəmlər əlavə edilməyib. "
                "`.env` faylına `GEMINI_API_KEY` əlavə edib `python evaluate.py` işə saldıqda bu cədvəl real nəticələrlə yenilənəcək.",
            ]
        )

    for section_title, entry in (
        ("2. Keyword Rules Baseline — Detallı Nəticələr", baseline),
        ("3. LLM (Sarkazm təlimatı OLMADAN) — Detallı Nəticələr", llm_no_sarcasm),
        ("4. LLM (Sarkazm təlimatı İLƏ) — Detallı Nəticələr", llm_full),
    ):
        lines.extend(["", f"## {section_title}", ""])
        if entry["status"] != "completed":
            lines.append(f"Status: `{entry['status']}` — icra edilməyib.")
            continue

        lines.extend(
            [
                "### Sinif üzrə Ton Metrikaları",
                "",
                "| Sinif | Precision | Recall | F1 | Dəstək (Support) |",
                "|---|---:|---:|---:|---:|",
            ]
        )
        for cls in ALLOWED_TONES:
            m = entry["per_class_tone"][cls]
            lines.append(
                f"| {cls} | {m['precision']:.4f} | {m['recall']:.4f} | {m['f1']:.4f} | {m['support']} |"
            )

        lines.extend(
            [
                "",
                "### Qarışıqlıq Matrisi (Confusion Matrix: Sətir = Real, Sütun = Proqnoz)",
                "",
                "| Real \\ Proqnoz | Positive | Neutral | Negative | ERROR |",
                "|---|---:|---:|---:|---:|",
            ]
        )
        cm = entry["confusion_matrix"]
        for cls in ALLOWED_TONES:
            row = cm[cls]
            lines.append(
                f"| {cls} | {row['Positive']} | {row['Neutral']} | {row['Negative']} | {row.get('ERROR', 0)} |"
            )

        lines.extend(
            [
                "",
                "### Mövzu üzrə Multi-label Metrikalar",
                "",
                f"Dəqiq mövzu dəsti uyğunluğu (Exact Match): {_format_pct(entry['topic_exact_match_accuracy'])}",
                "",
                "| Mövzu | Precision | Recall | F1 | Dəstək |",
                "|---|---:|---:|---:|---:|",
            ]
        )
        for topic in ALLOWED_TOPICS:
            tm = entry["per_topic"][topic]
            lines.append(
                f"| {topic} | {tm['precision']:.4f} | {tm['recall']:.4f} | {tm['f1']:.4f} | {tm['support']} |"
            )

        lines.extend(
            [
                "",
                "### Səhv Təsnif Edilmiş Nümunələr",
                "",
            ]
        )
        mis = entry["misclassified_examples"]
        if not mis:
            lines.append("Səhv təsnif edilmiş nümunə yoxdur.")
        else:
            lines.append(
                f"Cəmi {len(mis)} nümunədə ton və ya mövzu uyğunsuzluğu aşkarlandı (ilk 25 göstərilir):"
            )
            lines.append("")
            lines.append("| ID | Rəy | Real Ton / Mövzular | Proqnoz Ton / Mövzular | Sarkazm |")
            lines.append("|---:|---|---|---|---|")
            for item in mis[:25]:
                short_text = item["review_text"].replace("|", "\\|")
                gold_desc = f"{item['gold_tone']} / {', '.join(item['gold_topics']) or '—'}"
                pred_desc = f"{item['pred_tone']} / {', '.join(item['pred_topics']) or '—'}"
                sarc_desc = "Bəli" if item["is_sarcastic"] else "Xeyr"
                lines.append(
                    f"| {item['id']} | {short_text} | {gold_desc} | {pred_desc} | {sarc_desc} |"
                )

    lines.append("")
    return "\n".join(lines)


def run_evaluation(
    dataset_path: Path = DATASET_PATH,
    results_json_path: Path = RESULTS_JSON_PATH,
    results_md_path: Path = RESULTS_MD_PATH,
    model: str | None = None,
    require_llm: bool = False,
    skip_llm: bool = False,
) -> dict[str, Any]:
    """Run baseline, full LLM, and no-sarcasm ablation evaluations."""
    load_dotenv(override=False)
    resolved_model = (model or os.getenv("LLM_MODEL") or DEFAULT_MODEL).strip()
    gold_rows = load_test_dataset(dataset_path)

    tone_dist = {
        tone: sum(1 for r in gold_rows if r.tone == tone) for tone in ALLOWED_TONES
    }
    dataset_summary = {
        "total": len(gold_rows),
        "tone_distribution": tone_dist,
        "sarcastic_count": sum(1 for r in gold_rows if r.is_sarcastic),
        "mixed_count": sum(1 for r in gold_rows if r.is_mixed),
        "no_topic_count": sum(1 for r in gold_rows if not r.topics),
    }

    # 1. Keyword baseline (always runs locally)
    baseline_preds = [predict_keyword_baseline(r.review_text) for r in gold_rows]
    baseline_metrics = compute_metrics(gold_rows, baseline_preds)

    # 2. LLM full + ablation (runs if API key is present and not skipped)
    llm_full_metrics: dict[str, Any] = {"status": "not_run_skipped"}
    llm_no_sarcasm_metrics: dict[str, Any] = {"status": "not_run_skipped"}

    if not skip_llm:
        try:
            full_analyzer = FeedbackAnalyzer(
                model=resolved_model,
                include_sarcasm_instructions=True,
            )
            ablation_analyzer = FeedbackAnalyzer(
                model=resolved_model,
                include_sarcasm_instructions=False,
            )
            full_preds = [
                full_analyzer.analyze_review(r.review_text) for r in gold_rows
            ]
            ablation_preds = [
                ablation_analyzer.analyze_review(r.review_text) for r in gold_rows
            ]
            llm_full_metrics = compute_metrics(gold_rows, full_preds)
            llm_no_sarcasm_metrics = compute_metrics(gold_rows, ablation_preds)
        except MissingAPIKeyError:
            if require_llm:
                raise
            llm_full_metrics = {"status": "not_run_missing_api_key"}
            llm_no_sarcasm_metrics = {"status": "not_run_missing_api_key"}

    payload: dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_path": str(dataset_path).replace("\\", "/"),
        "model": resolved_model,
        "dataset_summary": dataset_summary,
        "systems": {
            "keyword_baseline": baseline_metrics,
            "llm_without_sarcasm": llm_no_sarcasm_metrics,
            "llm_with_sarcasm": llm_full_metrics,
        },
    }

    results_json_path.parent.mkdir(parents=True, exist_ok=True)
    results_json_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    results_md_path.write_text(_render_markdown_report(payload), encoding="utf-8")
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Smart Feedback Analyzer evaluation.")
    parser.add_argument("--model", type=str, default=None, help="Override LLM_MODEL.")
    parser.add_argument(
        "--skip-llm",
        action="store_true",
        help="Run only the local keyword-rules baseline.",
    )
    parser.add_argument(
        "--require-llm",
        action="store_true",
        help="Exit non-zero if GEMINI_API_KEY is missing.",
    )
    args = parser.parse_args()

    try:
        payload = run_evaluation(
            model=args.model,
            require_llm=args.require_llm,
            skip_llm=args.skip_llm,
        )
    except MissingAPIKeyError as exc:
        print(f"ERROR: {exc}")
        return 2

    baseline = payload["systems"]["keyword_baseline"]
    llm_full = payload["systems"]["llm_with_sarcasm"]
    llm_abl = payload["systems"]["llm_without_sarcasm"]

    print("=== Evaluation Summary ===")
    print(
        f"Keyword Baseline: tone_acc={baseline['tone_accuracy']:.4f}, "
        f"macro_f1={baseline['macro_f1']:.4f}, "
        f"topic_f1={baseline['topic_macro_f1']:.4f}, "
        f"sarcastic_acc={baseline['sarcastic_subset']['tone_accuracy']:.4f}"
    )
    if llm_full["status"] == "completed":
        print(
            f"LLM (no sarcasm): tone_acc={llm_abl['tone_accuracy']:.4f}, "
            f"macro_f1={llm_abl['macro_f1']:.4f}, "
            f"topic_f1={llm_abl['topic_macro_f1']:.4f}, "
            f"sarcastic_acc={llm_abl['sarcastic_subset']['tone_accuracy']:.4f}"
        )
        print(
            f"LLM (with sarcasm): tone_acc={llm_full['tone_accuracy']:.4f}, "
            f"macro_f1={llm_full['macro_f1']:.4f}, "
            f"topic_f1={llm_full['topic_macro_f1']:.4f}, "
            f"sarcastic_acc={llm_full['sarcastic_subset']['tone_accuracy']:.4f}"
        )
    else:
        print(f"LLM evaluation skipped ({llm_full['status']}). Placeholder written to results/.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
