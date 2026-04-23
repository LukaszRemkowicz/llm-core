from __future__ import annotations

import unittest

from llm_core.exceptions import ProviderExecutionError
from llm_core.providers.mock import MockProvider
from llm_core.types import LLMRequest, Message


class MockProviderTests(unittest.TestCase):
    def test_returns_queued_response(self) -> None:
        provider = MockProvider()
        provider.queue_text_response("hello")

        response = provider.generate(LLMRequest(messages=(Message.from_text("user", "ping"),)))

        self.assertEqual("hello", response.text)
        self.assertEqual(1, len(provider.requests))

    def test_raises_when_response_queue_is_empty(self) -> None:
        provider = MockProvider()

        with self.assertRaises(ProviderExecutionError):
            provider.generate(LLMRequest(messages=(Message.from_text("user", "ping"),)))
