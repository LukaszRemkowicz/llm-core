"""Helpers for extracting structured JSON from model text output."""

from __future__ import annotations

import json
import re
from typing import Any

from .exceptions import StructuredOutputError

_FENCED_BLOCK_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)


def extract_json_string(text: str) -> str:
    """Extract the first JSON object or array from raw model output."""
    if not text or not text.strip():
        raise StructuredOutputError("Cannot extract JSON from empty text")

    for block in _FENCED_BLOCK_RE.findall(text):
        candidate = block.strip()
        if _looks_like_json(candidate):
            _validate_json(candidate)
            return candidate

    compact_text = text.strip()
    extracted = _extract_balanced_json(compact_text)
    _validate_json(extracted)
    return extracted


def parse_json_response(text: str) -> Any:
    """Parse the first valid JSON object or array from raw model output."""
    return json.loads(extract_json_string(text))


def _looks_like_json(candidate: str) -> bool:
    return candidate.startswith("{") or candidate.startswith("[")


def _validate_json(candidate: str) -> None:
    try:
        json.loads(candidate)
    except json.JSONDecodeError as exc:
        raise StructuredOutputError("Failed to decode JSON output") from exc


def _extract_balanced_json(text: str) -> str:
    start_index = None
    opening_char = ""
    stack: list[str] = []
    in_string = False
    escaped = False

    for index, char in enumerate(text):
        if start_index is None and char in "{[":
            start_index = index
            opening_char = char
            stack.append("}" if char == "{" else "]")
            continue

        if start_index is None:
            continue

        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue

        if char == '"':
            in_string = True
            continue

        if char in "{[":
            stack.append("}" if char == "{" else "]")
            continue

        if char in "}]":
            if not stack or char != stack[-1]:
                break
            stack.pop()
            if not stack and start_index is not None:
                return text[start_index : index + 1]

    if start_index is not None and opening_char:
        raise StructuredOutputError("Found the start of JSON output but could not find a valid end")

    raise StructuredOutputError("No JSON object or array found in model output")
