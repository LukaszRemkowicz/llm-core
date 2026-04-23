"""Usage metadata helpers shared across providers."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping


@dataclass(frozen=True, slots=True)
class Usage:
    """Normalized token and cost metadata."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    cost_usd: float | None = None
    raw: Mapping[str, Any] = field(default_factory=dict)


def normalise_usage_payload(payload: Mapping[str, Any] | None) -> Usage | None:
    """Normalize provider-specific usage fields into a stable shape."""
    if payload is None:
        return None

    prompt_tokens = int(payload.get("input_tokens", payload.get("prompt_tokens", 0)) or 0)
    completion_tokens = int(payload.get("output_tokens", payload.get("completion_tokens", 0)) or 0)
    total_tokens = int(payload.get("total_tokens", prompt_tokens + completion_tokens) or 0)

    cost_raw = payload.get("cost_usd")
    cost_usd = float(cost_raw) if cost_raw is not None else None

    return Usage(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=total_tokens,
        cost_usd=cost_usd,
        raw=dict(payload),
    )
