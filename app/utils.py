"""Input sanitization, CSV parsing, and security utility helpers."""

from __future__ import annotations

import csv
import io
import re
from pathlib import Path
from typing import Iterable

MAX_REVIEW_LENGTH: int = 1000
MAX_BATCH_SIZE: int = 200
MAX_CSV_SIZE_BYTES: int = 2 * 1024 * 1024  # 2 MB

# Matches ASCII C0 and C1 control characters while preserving \t (0x09) and \n (0x0A).
_CONTROL_CHAR_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]")

_PREFERRED_CSV_COLUMNS: tuple[str, ...] = (
    "review_text",
    "review",
    "text",
    "comment",
    "feedback",
    "rəy",
    "rey",
    "mətn",
    "metn",
)


def strip_control_chars(text: str) -> str:
    """Remove unsafe control characters and normalize line endings."""
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    return _CONTROL_CHAR_RE.sub("", normalized)


def validate_review_text(text: str, max_length: int = MAX_REVIEW_LENGTH) -> str:
    """Sanitize and validate a single review string.

    Raises:
        ValueError: If the review is not a string, is empty after cleaning,
            or exceeds ``max_length`` characters.
    """
    if not isinstance(text, str):
        raise ValueError("Rəy mətni sətir (string) formatında olmalıdır.")

    cleaned = strip_control_chars(text).strip()
    if not cleaned:
        raise ValueError("Rəy mətni boş ola bilməz.")

    if len(cleaned) > max_length:
        raise ValueError(
            f"Rəy mətni maksimum {max_length} simvol ola bilər "
            f"(daxil edilən: {len(cleaned)})."
        )

    return cleaned


def validate_batch_reviews(
    reviews: Iterable[str],
    max_batch_size: int = MAX_BATCH_SIZE,
    max_length: int = MAX_REVIEW_LENGTH,
) -> list[str]:
    """Validate and clean a batch of raw review strings.

    Blank items are skipped. Enforces batch size and per-review length limits.
    """
    cleaned_reviews: list[str] = []
    for idx, raw in enumerate(reviews, start=1):
        if not isinstance(raw, str):
            raise ValueError(f"{idx}-ci sətir mətn formatında deyil.")
        stripped = strip_control_chars(raw).strip()
        if not stripped:
            continue
        if len(stripped) > max_length:
            raise ValueError(
                f"{idx}-ci rəy maksimum {max_length} simvol limitini aşır "
                f"({len(stripped)} simvol)."
            )
        cleaned_reviews.append(stripped)
        if len(cleaned_reviews) > max_batch_size:
            raise ValueError(
                f"Bir dəfədə maksimum {max_batch_size} rəy analiz edilə bilər."
            )

    if not cleaned_reviews:
        raise ValueError("Analiz üçün ən azı bir rəy daxil edilməlidir.")

    return cleaned_reviews


def wrap_untrusted_review(text: str) -> str:
    """Wrap untrusted review text in explicit XML delimiters to deter prompt injection."""
    escaped = text.replace("</review_text>", "</review_text_escaped>")
    escaped = escaped.replace("<review_text>", "<review_text_escaped>")
    return f"<review_text>\n{escaped}\n</review_text>"


def parse_reviews_csv(
    source: bytes | str | Path,
    filename: str | None = None,
    max_bytes: int = MAX_CSV_SIZE_BYTES,
    max_batch_size: int = MAX_BATCH_SIZE,
    max_length: int = MAX_REVIEW_LENGTH,
) -> list[str]:
    """Parse and validate reviews from CSV bytes or a CSV file path.

    Supports UTF-8 (with or without BOM). Looks for a standard review column
    (e.g. ``review_text``, ``review``, ``text``, ``rəy``) or uses the single
    column if the CSV contains only one column.
    """
    if isinstance(source, (str, Path)):
        path = Path(source)
        if filename is None:
            filename = path.name
        if not path.exists() or not path.is_file():
            raise ValueError(f"CSV faylı tapılmadı: {path}")
        if path.stat().st_size > max_bytes:
            raise ValueError(
                f"CSV faylının ölçüsü maksimum {max_bytes // (1024 * 1024)} MB ola bilər."
            )
        raw_bytes = path.read_bytes()
    elif isinstance(source, (bytes, bytearray)):
        raw_bytes = bytes(source)
    else:
        raise ValueError("CSV mənbəyi bytes və ya fayl yolu olmalıdır.")

    if filename is not None and not filename.lower().endswith(".csv"):
        raise ValueError("Yalnız .csv uzantılı fayllar qəbul olunur.")

    if not raw_bytes:
        raise ValueError("CSV faylı boşdur.")

    if len(raw_bytes) > max_bytes:
        raise ValueError(
            f"CSV faylının ölçüsü maksimum {max_bytes // (1024 * 1024)} MB ola bilər."
        )

    try:
        decoded = raw_bytes.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValueError("CSV faylı UTF-8 kodlaşdırmasında olmalıdır.") from exc

    reader = csv.DictReader(io.StringIO(decoded))
    if not reader.fieldnames:
        raise ValueError("CSV faylında başlıq (header) sətri tapılmadı.")

    normalized_headers = {
        (name or "").strip().lower(): name
        for name in reader.fieldnames
        if name is not None
    }

    target_column: str | None = None
    for candidate in _PREFERRED_CSV_COLUMNS:
        if candidate in normalized_headers:
            target_column = normalized_headers[candidate]
            break

    if target_column is None:
        if len(reader.fieldnames) == 1:
            target_column = reader.fieldnames[0]
        else:
            raise ValueError(
                "CSV faylında rəy sütunu tapılmadı. "
                "Gözlənilən sütun adları: review_text, review, text, comment, feedback, rəy."
            )

    raw_reviews: list[str] = []
    for row in reader:
        value = row.get(target_column)
        if value is not None and value.strip():
            raw_reviews.append(value)

    return validate_batch_reviews(
        raw_reviews,
        max_batch_size=max_batch_size,
        max_length=max_length,
    )
