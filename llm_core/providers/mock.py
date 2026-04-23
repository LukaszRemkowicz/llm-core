"""Mock provider used by tests and local development flows."""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable
from typing import Any

from ..exceptions import ProviderExecutionError
from ..types import LLMRequest, LLMResponse, Usage


class MockProvider:
    """Queue-driven mock provider for deterministic tests."""

    name = "mock"

    def __init__(self, responses: Iterable[LLMResponse] | None = None) -> None:
        self._responses = deque(responses or [])
        self.requests: list[LLMRequest] = []

    def queue_response(self, response: LLMResponse) -> None:
        """Append a normalized response to the queue."""
        self._responses.append(response)

    def queue_text_response(
        self,
        text: str,
        *,
        structured_output: Any = None,
        usage: Usage | None = None,
    ) -> None:
        """Append a convenience text response to the queue."""
        self.queue_response(
            LLMResponse(
                text=text,
                structured_output=structured_output,
                usage=usage,
                provider_name=self.name,
            )
        )

    def generate(self, request: LLMRequest) -> LLMResponse:
        """Return the next queued response."""
        self.requests.append(request)
        if not self._responses:
            raise ProviderExecutionError("MockProvider has no queued responses")
        return self._responses.popleft()
