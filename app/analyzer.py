"""Core LLM-based feedback analyzer with caching, retries, and validation."""

from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import time
from pathlib import Path
from typing import Any, Callable, Sequence

from dotenv import load_dotenv
from google import genai
from google.genai import errors as genai_errors
from pydantic import ValidationError

from app.prompts import build_system_prompt, build_user_prompt
from app.schemas import BatchAnalysisOutput, LLMReviewResponse, ReviewAnalysis
from app.stats import calculate_statistics
from app.utils import validate_batch_reviews, validate_review_text

DEFAULT_MODEL: str = "gemini-4-hydrogen"
_PLACEHOLDER_KEYS: frozenset[str] = frozenset({"", "your_key_here", "YOUR_API_KEY"})
_CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)


class MissingAPIKeyError(RuntimeError):
    """Raised when GEMINI_API_KEY is missing or left as a placeholder."""


class ReviewCache:
    """Thread-safe in-memory and optional on-disk JSON cache for review analyses."""

    def __init__(self, cache_path: Path | str | None = ".cache/reviews_cache.json") -> None:
        self._path: Path | None = Path(cache_path) if cache_path is not None else None
        self._lock = threading.Lock()
        self._store: dict[str, dict[str, Any]] = {}
        self._load()

    @staticmethod
    def make_key(model: str, include_sarcasm: bool, review_text: str) -> str:
        payload = f"{model}|{int(include_sarcasm)}|{review_text}"
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def _load(self) -> None:
        if self._path is None or not self._path.exists():
            return
        try:
            raw = json.loads(self._path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                self._store = {
                    str(k): v for k, v in raw.items() if isinstance(v, dict)
                }
        except (OSError, json.JSONDecodeError):
            # Ignore corrupted cache files and rebuild cleanly.
            self._store = {}

    def _persist(self) -> None:
        if self._path is None:
            return
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._path.write_text(
            json.dumps(self._store, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def get(self, key: str) -> ReviewAnalysis | None:
        with self._lock:
            entry = self._store.get(key)
            if entry is None:
                return None
            try:
                item = ReviewAnalysis.model_validate(entry)
                return item.model_copy(update={"cached": True})
            except ValidationError:
                return None

    def set(self, key: str, result: ReviewAnalysis) -> None:
        if result.error is not None:
            return
        with self._lock:
            self._store[key] = result.model_copy(update={"cached": False}).model_dump()
            self._persist()


def _strip_json_fences(raw_text: str) -> str:
    return _CODE_FENCE_RE.sub("", raw_text.strip()).strip()


def _is_retryable_api_error(exc: Exception) -> bool:
    if isinstance(exc, genai_errors.ServerError):
        return True
    if isinstance(exc, genai_errors.ClientError):
        code = getattr(exc, "code", None)
        return code in (408, 429)
    if isinstance(exc, (TimeoutError, ConnectionError, OSError)):
        return True
    return False


class FeedbackAnalyzer:
    """Analyzes customer reviews using Google Gemini structured JSON output."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        cache_path: Path | str | None = ".cache/reviews_cache.json",
        include_sarcasm_instructions: bool = True,
        max_api_retries: int = 3,
        base_backoff: float = 1.0,
        client: Any = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        load_dotenv(override=False)

        self.model: str = (model or os.getenv("LLM_MODEL") or DEFAULT_MODEL).strip()
        self.include_sarcasm_instructions = include_sarcasm_instructions
        self.max_api_retries = max(0, max_api_retries)
        self.base_backoff = max(0.0, base_backoff)
        self._sleep = sleep_fn
        self._cache = ReviewCache(cache_path=cache_path)

        if client is not None:
            self._client = client
        else:
            resolved_key = (api_key or os.getenv("GEMINI_API_KEY") or "").strip()
            if resolved_key in _PLACEHOLDER_KEYS:
                raise MissingAPIKeyError(
                    "GEMINI_API_KEY tapılmadı. Zəhmət olmasa `.env` faylında "
                    "`GEMINI_API_KEY` dəyərini təyin edin (nümunə: `.env.example`)."
                )
            self._client = genai.Client(api_key=resolved_key)

    def _build_generation_config(self) -> dict[str, Any]:
        # Gemini 4 models deprecate sampling parameters (temperature/top_p/top_k)
        # and use thinking_level instead; pass temperature=0.0 for earlier models.
        if self.model.startswith("gemini-4-"):
            return {"thinking_level": "low"}
        return {"temperature": 0.0}

    def _call_model_with_backoff(self, system_instruction: str, user_prompt: str) -> str:
        last_exc: Exception | None = None
        for attempt in range(self.max_api_retries + 1):
            try:
                interaction = self._client.interactions.create(
                    model=self.model,
                    system_instruction=system_instruction,
                    input=user_prompt,
                    generation_config=self._build_generation_config(),
                    response_format={
                        "type": "text",
                        "mime_type": "application/json",
                        "schema": LLMReviewResponse.model_json_schema(),
                    },
                    store=False,
                )
                return getattr(interaction, "output_text", None) or ""
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
                if attempt < self.max_api_retries and _is_retryable_api_error(exc):
                    delay = self.base_backoff * (2 ** attempt)
                    if delay > 0:
                        self._sleep(delay)
                    continue
                raise

        if last_exc is not None:
            raise last_exc
        return ""

    def analyze_review(self, review_text: str) -> ReviewAnalysis:
        """Analyze a single customer review with cache, validation, and safe fallback."""
        cleaned = validate_review_text(review_text)
        cache_key = ReviewCache.make_key(
            self.model,
            self.include_sarcasm_instructions,
            cleaned,
        )
        cached_result = self._cache.get(cache_key)
        if cached_result is not None:
            return cached_result

        system_instruction = build_system_prompt(
            include_sarcasm_instructions=self.include_sarcasm_instructions
        )
        base_prompt = build_user_prompt(cleaned)

        last_validation_error: str | None = None
        # Try once, and if the model returns invalid JSON/schema, retry once.
        for parse_attempt in range(2):
            prompt = base_prompt
            if parse_attempt == 1:
                prompt = (
                    f"{base_prompt}\n\n"
                    "IMPORTANT: Your previous response was not valid JSON matching the schema. "
                    "Return ONLY a valid JSON object with keys: tone, topics, sarcasm_detected, confidence."
                )
            try:
                raw_output = self._call_model_with_backoff(system_instruction, prompt)
            except genai_errors.APIError as exc:
                code = getattr(exc, "code", "unknown")
                return ReviewAnalysis(
                    review_text=cleaned,
                    error=f"Gemini API xətası (kod: {code}). Zəhmət olmasa yenidən cəhd edin.",
                )
            except Exception as exc:  # noqa: BLE001
                return ReviewAnalysis(
                    review_text=cleaned,
                    error=f"Gözlənilməz API xətası: {type(exc).__name__}",
                )

            try:
                normalized_json = _strip_json_fences(raw_output)
                parsed = LLMReviewResponse.model_validate_json(normalized_json)
                result = ReviewAnalysis(
                    review_text=cleaned,
                    tone=parsed.tone,
                    topics=parsed.topics,
                    sarcasm_detected=parsed.sarcasm_detected,
                    confidence=parsed.confidence,
                    cached=False,
                )
                self._cache.set(cache_key, result)
                return result
            except ValidationError as exc:
                last_validation_error = f"Etibarsız model cavabı (Pydantic): {exc.error_count()} xəta"
            except Exception as exc:  # noqa: BLE001
                last_validation_error = f"Etibarsız JSON cavabı: {type(exc).__name__}"

        return ReviewAnalysis(
            review_text=cleaned,
            error=last_validation_error or "Model etibarlı JSON qaytarmadı.",
        )

    def analyze_batch(
        self,
        reviews: Sequence[str],
        on_progress: Callable[[int, int], None] | None = None,
    ) -> BatchAnalysisOutput:
        """Analyze a batch of reviews and return results with aggregate statistics."""
        cleaned_reviews = validate_batch_reviews(reviews)
        total = len(cleaned_reviews)
        results: list[ReviewAnalysis] = []

        for idx, text in enumerate(cleaned_reviews, start=1):
            results.append(self.analyze_review(text))
            if on_progress is not None:
                on_progress(idx, total)

        stats = calculate_statistics(results)
        return BatchAnalysisOutput(results=results, statistics=stats)
