from __future__ import annotations

import unittest

from llm_core.exceptions import ProviderAlreadyRegisteredError, ProviderNotRegisteredError
from llm_core.providers.mock import MockProvider
from llm_core.registry import LLMProviderRegistry


class RegistryTests(unittest.TestCase):
    def setUp(self) -> None:
        LLMProviderRegistry.clear()

    def tearDown(self) -> None:
        LLMProviderRegistry.clear()

    def test_register_and_create_provider(self) -> None:
        LLMProviderRegistry.register("mock", lambda: MockProvider())

        provider = LLMProviderRegistry.create("mock")

        self.assertIsInstance(provider, MockProvider)
        self.assertEqual(["mock"], LLMProviderRegistry.list_available())

    def test_duplicate_provider_registration_raises(self) -> None:
        LLMProviderRegistry.register("mock", lambda: MockProvider())

        with self.assertRaises(ProviderAlreadyRegisteredError):
            LLMProviderRegistry.register("mock", lambda: MockProvider())

    def test_unknown_provider_raises_helpful_error(self) -> None:
        with self.assertRaises(ProviderNotRegisteredError) as context:
            LLMProviderRegistry.create("missing")

        self.assertIn("missing", str(context.exception))
