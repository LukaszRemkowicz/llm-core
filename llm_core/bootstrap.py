"""Convenience helpers for registering builtin providers."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

from .exceptions import ProviderConfigurationError
from .providers.mock import MockProvider
from .providers.openai import OpenAIProvider, OpenAIProviderConfig
from .registry import LLMProviderRegistry, ProviderFactory


@dataclass(frozen=True, slots=True)
class BuiltinProviderDefinition:
    """Project-level registration config for a builtin provider."""

    name: str
    provider: str
    config: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("BuiltinProviderDefinition.name must be a non-empty string")
        if not self.provider.strip():
            raise ValueError("BuiltinProviderDefinition.provider must be a non-empty string")


def register_builtin_providers(
    providers: Iterable[BuiltinProviderDefinition | Mapping[str, Any]],
    *,
    clear_existing: bool = False,
    registry: type[LLMProviderRegistry] = LLMProviderRegistry,
) -> None:
    """Register builtin providers from a list of project-level definitions."""
    if clear_existing:
        registry.clear()

    for raw_definition in providers:
        definition = _coerce_definition(raw_definition)
        registry.register(definition.name, _build_factory(definition))


def _coerce_definition(raw_definition: BuiltinProviderDefinition | Mapping[str, Any]) -> BuiltinProviderDefinition:
    if isinstance(raw_definition, BuiltinProviderDefinition):
        return raw_definition

    if not isinstance(raw_definition, Mapping):
        raise TypeError("Provider definitions must be mappings or BuiltinProviderDefinition instances")

    name = raw_definition.get("name")
    provider = raw_definition.get("provider")
    if not isinstance(name, str) or not isinstance(provider, str):
        raise ValueError("Provider definitions must include string 'name' and 'provider' fields")

    nested_config = raw_definition.get("config", {})
    if nested_config is None:
        nested_config = {}
    if not isinstance(nested_config, Mapping):
        raise ValueError("Provider definition 'config' must be a mapping when provided")

    merged_config = dict(nested_config)
    for key, value in raw_definition.items():
        if key in {"name", "provider", "config"}:
            continue
        merged_config[key] = value

    return BuiltinProviderDefinition(name=name, provider=provider, config=merged_config)


def _build_factory(definition: BuiltinProviderDefinition) -> ProviderFactory:
    provider_kind = definition.provider.strip().lower()
    config = dict(definition.config)

    if provider_kind == "mock":
        responses = config.get("responses")
        return lambda responses=responses: MockProvider(responses=responses)

    if provider_kind == "openai":
        openai_config = OpenAIProviderConfig(
            api_key=_optional_string(config.get("api_key")),
            model=_optional_string(config.get("model")) or OpenAIProviderConfig.model,
            base_url=_optional_string(config.get("base_url")),
        )
        client = config.get("client")
        return lambda openai_config=openai_config, client=client: OpenAIProvider(
            openai_config,
            client=client,
        )

    raise ProviderConfigurationError(f"Unsupported builtin provider type: {definition.provider}")


def _optional_string(value: Any) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError("Expected a string value or None")
    return value
