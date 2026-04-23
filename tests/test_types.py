from __future__ import annotations

import unittest

from llm_core.types import GenerationOptions, LLMRequest, Message


class TypesTests(unittest.TestCase):
    def test_message_requires_supported_role(self) -> None:
        with self.assertRaises(ValueError):
            Message.from_text("invalid", "hello")

    def test_request_requires_at_least_one_message(self) -> None:
        with self.assertRaises(ValueError):
            LLMRequest(messages=())

    def test_generation_options_validate_bounds(self) -> None:
        with self.assertRaises(ValueError):
            GenerationOptions(temperature=3.0)
