"""OpenAI provider skeleton shared by application repositories."""

from __future__ import annotations

import base64
import mimetypes
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from ..exceptions import ProviderConfigurationError, ProviderExecutionError, StructuredOutputError
from ..structured_output import parse_json_response
from ..types import (
    GenerationOptions,
    ImagePart,
    ImageSourceType,
    LLMRequest,
    LLMResponse,
    Message,
    ResponseFormat,
    TextPart,
)
from ..usage import Usage, normalise_usage_payload


@dataclass(frozen=True, slots=True)
class OpenAIProviderConfig:
    """Configuration for the shared OpenAI provider."""

    api_key: str | None = None
    model: str = "gpt-4.1-mini"
    base_url: str | None = None


class OpenAIProvider:
    """OpenAI Responses API provider with a narrow shared contract."""

    name = "openai"

    def __init__(self, config: OpenAIProviderConfig, client: Any | None = None) -> None:
        self.config = config
        self._client = client

    def generate(self, request: LLMRequest) -> LLMResponse:
        """Build a Responses API payload, execute it, and normalize the result."""
        client = self._resolve_client()
        payload = self.build_request_payload(request)

        try:
            response = client.responses.create(**payload)
        except StructuredOutputError:
            raise
        except Exception as exc:
            raise ProviderExecutionError("OpenAI provider request failed") from exc

        return self.parse_response_payload(response, options=request.options)

    def build_request_payload(self, request: LLMRequest) -> dict[str, Any]:
        """Convert the shared request type into an OpenAI Responses API payload."""
        model = request.model or self.config.model
        if not model:
            raise ProviderConfigurationError("OpenAI provider requires a model name")

        payload: dict[str, Any] = {
            "model": model,
            "input": [self._message_to_input_item(message) for message in request.messages],
        }

        if request.options.temperature is not None:
            payload["temperature"] = request.options.temperature
        if request.options.max_output_tokens is not None:
            payload["max_output_tokens"] = request.options.max_output_tokens
        if request.options.response_format is ResponseFormat.JSON_OBJECT:
            payload["text"] = {"format": {"type": "json_object"}}

        return payload

    def parse_response_payload(
        self,
        payload: Any,
        *,
        options: GenerationOptions = GenerationOptions(),
    ) -> LLMResponse:
        """Normalize an OpenAI response payload into the shared response type."""
        response_data = _to_mapping(payload)

        error = response_data.get("error")
        if error:
            message = error.get("message", "OpenAI provider returned an error")
            raise ProviderExecutionError(message)

        text = _extract_output_text(payload, response_data)
        structured_output = None
        if options.response_format is ResponseFormat.JSON_OBJECT and text is not None:
            structured_output = parse_json_response(text)

        usage: Usage | None = normalise_usage_payload(_extract_usage(payload, response_data))

        return LLMResponse(
            text=text,
            structured_output=structured_output,
            usage=usage,
            provider_name=self.name,
            model_name=_extract_model(payload, response_data),
            raw_response=response_data or None,
        )

    def _resolve_client(self) -> Any:
        if self._client is not None:
            return self._client
        if not self.config.api_key:
            raise ProviderConfigurationError("OpenAI API key is required when no client is injected")

        try:
            from openai import OpenAI
        except ImportError as exc:
            raise ProviderConfigurationError(
                "Install llm-core[openai] to use OpenAIProvider without an injected client"
            ) from exc

        return OpenAI(api_key=self.config.api_key, base_url=self.config.base_url)

    def _message_to_input_item(self, message: Message) -> dict[str, Any]:
        item: dict[str, Any] = {
            "role": message.role,
            "content": [self._part_to_input_part(part) for part in message.parts],
        }
        if message.name:
            item["name"] = message.name
        return item

    def _part_to_input_part(self, part: TextPart | ImagePart) -> dict[str, Any]:
        if isinstance(part, TextPart):
            return {"type": "input_text", "text": part.text}

        image_payload: dict[str, Any] = {
            "type": "input_image",
            "detail": part.detail.value,
            "image_url": self._resolve_image_source(part),
        }
        return image_payload

    def _resolve_image_source(self, part: ImagePart) -> str:
        if part.source_type is ImageSourceType.URL:
            return part.source
        if part.source_type is ImageSourceType.DATA_URL:
            return part.source
        return _path_to_data_url(part.source, media_type=part.media_type)


def _path_to_data_url(path: str, *, media_type: str | None = None) -> str:
    resolved_path = Path(path)
    if not resolved_path.exists():
        raise ProviderConfigurationError(f"Image path does not exist: {resolved_path}")

    raw_bytes = resolved_path.read_bytes()
    detected_type = media_type or mimetypes.guess_type(str(resolved_path))[0] or "application/octet-stream"
    encoded = base64.b64encode(raw_bytes).decode("ascii")
    return f"data:{detected_type};base64,{encoded}"


def _to_mapping(payload: Any) -> dict[str, Any]:
    if payload is None:
        return {}
    if isinstance(payload, dict):
        return dict(payload)
    if hasattr(payload, "model_dump"):
        dumped = payload.model_dump()
        if isinstance(dumped, dict):
            return dumped
    if hasattr(payload, "to_dict"):
        dumped = payload.to_dict()
        if isinstance(dumped, dict):
            return dumped
    return {}


def _extract_output_text(payload: Any, response_data: Mapping[str, Any]) -> str | None:
    output_text = getattr(payload, "output_text", None)
    if isinstance(output_text, str) and output_text:
        return output_text

    output_text = response_data.get("output_text")
    if isinstance(output_text, str) and output_text:
        return output_text

    output_items = response_data.get("output", [])
    collected_parts: list[str] = []
    if isinstance(output_items, list):
        for item in output_items:
            if not isinstance(item, dict):
                continue
            if item.get("type") != "message":
                continue
            content = item.get("content", [])
            if not isinstance(content, list):
                continue
            for content_item in content:
                if not isinstance(content_item, dict):
                    continue
                item_type = content_item.get("type")
                if item_type in {"output_text", "text"}:
                    text = content_item.get("text")
                    if isinstance(text, str) and text:
                        collected_parts.append(text)

    if collected_parts:
        return "\n".join(collected_parts)

    return None


def _extract_usage(payload: Any, response_data: Mapping[str, Any]) -> Mapping[str, Any] | None:
    usage = getattr(payload, "usage", None)
    if isinstance(usage, dict):
        return usage
    if hasattr(usage, "model_dump"):
        dumped = usage.model_dump()
        if isinstance(dumped, dict):
            return dumped

    usage = response_data.get("usage")
    if isinstance(usage, dict):
        return usage
    return None


def _extract_model(payload: Any, response_data: Mapping[str, Any]) -> str | None:
    model = getattr(payload, "model", None)
    if isinstance(model, str) and model:
        return model

    model = response_data.get("model")
    if isinstance(model, str) and model:
        return model
    return None
