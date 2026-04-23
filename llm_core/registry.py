"""Registry for provider factories."""

from __future__ import annotations

from collections.abc import Callable

from .exceptions import ProviderAlreadyRegisteredError, ProviderNotRegisteredError
from .protocols import LLMProvider

ProviderFactory = Callable[[], LLMProvider]


class LLMProviderRegistry:
    """Global registry for provider factories."""

    _providers: dict[str, ProviderFactory] = {}

    @classmethod
    def register(cls, name: str, factory: ProviderFactory) -> None:
        """Register a provider factory under a stable name."""
        normalized_name = name.strip().lower()
        if not normalized_name:
            raise ValueError("Provider name must be a non-empty string")
        if normalized_name in cls._providers:
            raise ProviderAlreadyRegisteredError(f"Provider '{normalized_name}' is already registered")
        cls._providers[normalized_name] = factory

    @classmethod
    def create(cls, name: str) -> LLMProvider:
        """Create a provider instance from a registered factory."""
        normalized_name = name.strip().lower()
        factory = cls._providers.get(normalized_name)
        if factory is None:
            available = ", ".join(sorted(cls._providers)) or "none"
            raise ProviderNotRegisteredError(
                f"Provider '{normalized_name}' is not registered. Available providers: {available}"
            )

        provider = factory()
        if not isinstance(provider, LLMProvider):
            raise TypeError(
                f"Factory for '{normalized_name}' returned an object that does not satisfy LLMProvider"
            )
        return provider

    @classmethod
    def list_available(cls) -> list[str]:
        """Return registered provider names in sorted order."""
        return sorted(cls._providers)

    @classmethod
    def is_registered(cls, name: str) -> bool:
        """Check whether a provider is registered."""
        return name.strip().lower() in cls._providers

    @classmethod
    def clear(cls) -> None:
        """Clear registered providers. Mainly useful in tests."""
        cls._providers.clear()
