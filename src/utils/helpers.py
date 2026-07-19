"""Shared helper utilities."""

from __future__ import annotations

import json
import logging
import re
from typing import Any


def setup_logging(level: int = logging.INFO) -> None:
    """Configure root logger for the application."""
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def extract_json_from_text(text: str) -> dict[str, Any] | list[Any] | None:
    """Extract JSON object or array from LLM response text."""
    text = text.strip()

    # Direct parse
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # Markdown code block
    code_block = re.search(r"```(?:json)?\s*([\s\S]*?)```", text)
    if code_block:
        try:
            return json.loads(code_block.group(1).strip())
        except json.JSONDecodeError:
            pass

    # First JSON object/array in text
    for pattern in (r"\{[\s\S]*\}", r"\[[\s\S]*\]"):
        match = re.search(pattern, text)
        if match:
            try:
                return json.loads(match.group(0))
            except json.JSONDecodeError:
                continue

    return None


def normalize_sport(sport: str) -> str:
    """Normalize sport name for metadata filtering."""
    return sport.strip().lower()


def format_options_for_display(options: list[str]) -> list[str]:
    """Prefix options with A., B., C., D. if not already prefixed."""
    labels = ["A", "B", "C", "D"]
    formatted = []
    for label, option in zip(labels, options):
        opt = option.strip()
        if not opt.upper().startswith(f"{label}."):
            formatted.append(f"{label}. {opt}")
        else:
            formatted.append(opt)
    return formatted


def letter_from_answer(correct_answer: str, options: list[str]) -> str | None:
    """Return the letter (A-D) corresponding to the correct answer."""
    answer = correct_answer.strip()
    letter_map = {"a": "A", "b": "B", "c": "C", "d": "D"}
    if len(answer) == 1 and answer.lower() in letter_map:
        return letter_map[answer.lower()]
    if answer[:2].upper().startswith(("A.", "B.", "C.", "D.")):
        return answer[0].upper()

    answer_lower = answer.lower()
    for i, opt in enumerate(options):
        opt_lower = opt.lower()
        if answer_lower == opt_lower or answer_lower in opt_lower or opt_lower in answer_lower:
            return ["A", "B", "C", "D"][i]
    return None


def is_duplicate_question(q1: str, q2: str) -> bool:
    """Simple duplicate detection based on normalized text."""
    def normalize(s: str) -> str:
        return re.sub(r"[^a-z0-9]+", "", s.lower())

    n1, n2 = normalize(q1), normalize(q2)
    if not n1 or not n2:
        return False
    return n1 == n2 or n1 in n2 or n2 in n1
