"""Shared typed request and response models for provider calls."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Mapping

from .usage import Usage

_ALLOWED_ROLES = {"system", "developer", "user", "assistant"}


class ResponseFormat(str, Enum):
    """Response formatting preferences for providers."""

    TEXT = "text"
    JSON_OBJECT = "json_object"


class ImageSourceType(str, Enum):
    """Supported image source types."""

    PATH = "path"
    URL = "url"
    DATA_URL = "data_url"


class ImageDetail(str, Enum):
    """OpenAI-compatible image detail hints."""

    AUTO = "auto"
    LOW = "low"
    HIGH = "high"


@dataclass(frozen=True, slots=True)
class TextPart:
    """Text content inside an LLM message."""

    text: str

    def __post_init__(self) -> None:
        if not self.text.strip():
            raise ValueError("TextPart.text must be a non-empty string")


@dataclass(frozen=True, slots=True)
class ImagePart:
    """Image content inside an LLM message."""

    source: str
    source_type: ImageSourceType = ImageSourceType.PATH
    media_type: str | None = None
    detail: ImageDetail = ImageDetail.AUTO

    def __post_init__(self) -> None:
        if not self.source.strip():
            raise ValueError("ImagePart.source must be a non-empty string")


ContentPart = TextPart | ImagePart


@dataclass(frozen=True, slots=True)
class Message:
    """Role-tagged prompt message."""

    role: str
    parts: tuple[ContentPart, ...]
    name: str | None = None

    def __post_init__(self) -> None:
        if self.role not in _ALLOWED_ROLES:
            raise ValueError(f"Unsupported message role: {self.role}")
        if not self.parts:
            raise ValueError("Message.parts must contain at least one content part")

    @classmethod
    def from_text(cls, role: str, text: str, name: str | None = None) -> "Message":
        """Convenience constructor for text-only messages."""
        return cls(role=role, parts=(TextPart(text=text),), name=name)


@dataclass(frozen=True, slots=True)
class GenerationOptions:
    """Generic generation settings."""

    temperature: float | None = 0.0
    max_output_tokens: int | None = None
    response_format: ResponseFormat = ResponseFormat.TEXT

    def __post_init__(self) -> None:
        if self.temperature is not None and not 0.0 <= self.temperature <= 2.0:
            raise ValueError("temperature must be between 0.0 and 2.0")
        if self.max_output_tokens is not None and self.max_output_tokens <= 0:
            raise ValueError("max_output_tokens must be positive when provided")


@dataclass(frozen=True, slots=True)
class LLMRequest:
    """Normalized request object passed to providers."""

    messages: tuple[Message, ...]
    model: str | None = None
    options: GenerationOptions = field(default_factory=GenerationOptions)
    metadata: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.messages:
            raise ValueError("LLMRequest.messages must contain at least one message")


@dataclass(frozen=True, slots=True)
class LLMResponse:
    """Normalized provider response."""

    text: str | None
    structured_output: Any = None
    usage: Usage | None = None
    provider_name: str | None = None
    model_name: str | None = None
    raw_response: Mapping[str, Any] | None = None
