"""Shared exception hierarchy for llm-core."""


class LLMCoreError(Exception):
    """Base exception for the shared LLM core package."""


class ProviderAlreadyRegisteredError(LLMCoreError):
    """Raised when a provider name is registered more than once."""


class ProviderNotRegisteredError(LLMCoreError):
    """Raised when code asks for an unknown provider."""


class ProviderConfigurationError(LLMCoreError):
    """Raised when a provider is missing required configuration."""


class ProviderExecutionError(LLMCoreError):
    """Raised when a provider request fails."""


class StructuredOutputError(LLMCoreError):
    """Raised when structured JSON output cannot be extracted or parsed."""
