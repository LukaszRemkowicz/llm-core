"""Behavioral protocols for LLM providers."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from .types import LLMRequest, LLMResponse


@runtime_checkable
class LLMProvider(Protocol):
    """Provider protocol shared by all concrete adapters."""

    name: str

    def generate(self, request: LLMRequest) -> LLMResponse:
        """Execute a single LLM request and return a normalized response."""
        ...
