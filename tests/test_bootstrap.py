from __future__ import annotations

import unittest

from llm_core.bootstrap import BuiltinProviderDefinition, register_builtin_providers
from llm_core.exceptions import ProviderConfigurationError
from llm_core.providers.mock import MockProvider
from llm_core.providers.openai import OpenAIProvider
from llm_core.registry import LLMProviderRegistry


class BootstrapTests(unittest.TestCase):
    def setUp(self) -> None:
        LLMProviderRegistry.clear()

    def tearDown(self) -> None:
        LLMProviderRegistry.clear()

    def test_registers_multiple_builtin_provider_profiles(self) -> None:
        register_builtin_providers(
            [
                {
                    "name": "openai-fast",
                    "provider": "openai",
                    "model": "gpt-4.1-mini",
                    "api_key": "test-key",
                },
                {
                    "name": "mock",
                    "provider": "mock",
                },
            ]
        )

        openai_provider = LLMProviderRegistry.create("openai-fast")
        mock_provider = LLMProviderRegistry.create("mock")

        self.assertIsInstance(openai_provider, OpenAIProvider)
        self.assertEqual("gpt-4.1-mini", openai_provider.config.model)
        self.assertIsInstance(mock_provider, MockProvider)

    def test_supports_definition_dataclass(self) -> None:
        register_builtin_providers(
            [
                BuiltinProviderDefinition(
                    name="openai-strong",
                    provider="openai",
                    config={"api_key": "key", "model": "gpt-5"},
                )
            ]
        )

        provider = LLMProviderRegistry.create("openai-strong")

        self.assertIsInstance(provider, OpenAIProvider)
        self.assertEqual("gpt-5", provider.config.model)

    def test_clear_existing_replaces_previous_registry_state(self) -> None:
        register_builtin_providers([{"name": "mock", "provider": "mock"}])
        register_builtin_providers(
            [{"name": "openai-fast", "provider": "openai", "api_key": "key"}],
            clear_existing=True,
        )

        self.assertEqual(["openai-fast"], LLMProviderRegistry.list_available())

    def test_unsupported_provider_type_raises(self) -> None:
        with self.assertRaises(ProviderConfigurationError):
            register_builtin_providers([{"name": "gemini", "provider": "gemini"}])
