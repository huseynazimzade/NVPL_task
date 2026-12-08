"""Command-line interface for Smart Feedback Analyzer."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

from app.analyzer import FeedbackAnalyzer, MissingAPIKeyError
from app.utils import parse_reviews_csv, validate_batch_reviews


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="python -m app.cli",
        description="Smart Feedback Analyzer CLI (JSON output).",
    )
    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument(
        "--text",
        type=str,
        help="Single customer review text to analyze.",
    )
    input_group.add_argument(
        "--lines",
        nargs="+",
        help="Multiple review texts passed as separate arguments.",
    )
    input_group.add_argument(
        "--csv",
        type=Path,
        help="Path to a CSV file containing customer reviews.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Override LLM_MODEL from environment.",
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Disable on-disk/in-memory cache for this run.",
    )
    parser.add_argument(
        "--no-sarcasm-prompt",
        action="store_true",
        help="Disable sarcasm-handling instructions (ablation mode).",
    )
    parser.add_argument(
        "--pretty",
        action="store_true",
        help="Pretty-print JSON with indentation.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the CLI entrypoint and print JSON output to stdout."""
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        analyzer = FeedbackAnalyzer(
            model=args.model,
            cache_path=None if args.no_cache else ".cache/reviews_cache.json",
            include_sarcasm_instructions=not args.no_sarcasm_prompt,
        )
        indent = 2 if args.pretty else None

        if args.text is not None:
            result = analyzer.analyze_review(args.text)
            payload = result.model_dump()
            print(json.dumps(payload, ensure_ascii=False, indent=indent))
            return 0 if result.error is None else 1

        if args.lines is not None:
            reviews = validate_batch_reviews(args.lines)
        else:
            reviews = parse_reviews_csv(args.csv)

        batch_output = analyzer.analyze_batch(reviews)
        print(
            json.dumps(
                batch_output.model_dump(),
                ensure_ascii=False,
                indent=indent,
            )
        )
        return 0
    except MissingAPIKeyError as exc:
        print(json.dumps({"error": str(exc)}, ensure_ascii=False), file=sys.stderr)
        return 2
    except ValueError as exc:
        print(json.dumps({"error": str(exc)}, ensure_ascii=False), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
