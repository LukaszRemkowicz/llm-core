from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from llm_core.providers.openai import OpenAIProvider, OpenAIProviderConfig
from llm_core.types import (
    GenerationOptions,
    ImagePart,
    LLMRequest,
    Message,
    ResponseFormat,
    TextPart,
)


class _FakeResponsesAPI:
    def __init__(self, payload: dict) -> None:
        self.payload = payload
        self.calls: list[dict] = []

    def create(self, **kwargs):  # noqa: ANN003
        self.calls.append(kwargs)
        return self.payload


class _FakeClient:
    def __init__(self, payload: dict) -> None:
        self.responses = _FakeResponsesAPI(payload)


class OpenAIProviderTests(unittest.TestCase):
    def test_build_request_payload_supports_text_and_local_image(self) -> None:
        with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as handle:
            handle.write(b"\xff\xd8\xff\xe0\x00\x10JFIF")
            image_path = Path(handle.name)

        try:
            provider = OpenAIProvider(
                config=OpenAIProviderConfig(api_key="test-key"),
                client=_FakeClient({"output_text": "ok"}),
            )
            request = LLMRequest(
                messages=(
                    Message(
                        role="user",
                        parts=(
                            TextPart("Analyze this map"),
                            ImagePart(source=str(image_path)),
                        ),
                    ),
                )
            )

            payload = provider.build_request_payload(request)

            self.assertEqual("gpt-4.1-mini", payload["model"])
            content = payload["input"][0]["content"]
            self.assertEqual("input_text", content[0]["type"])
            self.assertEqual("input_image", content[1]["type"])
            self.assertTrue(content[1]["image_url"].startswith("data:image/jpeg;base64,"))
        finally:
            image_path.unlink(missing_ok=True)

    def test_generate_normalizes_json_output_and_usage(self) -> None:
        fake_payload = {
            "output_text": '{"items": [{"name": "chleb"}]}',
            "model": "gpt-4.1-mini",
            "usage": {"input_tokens": 11, "output_tokens": 7, "total_tokens": 18},
        }
        client = _FakeClient(fake_payload)
        provider = OpenAIProvider(
            config=OpenAIProviderConfig(api_key="test-key"),
            client=client,
        )
        request = LLMRequest(
            messages=(Message.from_text("user", "Return JSON"),),
            options=GenerationOptions(response_format=ResponseFormat.JSON_OBJECT),
        )

        response = provider.generate(request)

        self.assertEqual({"items": [{"name": "chleb"}]}, response.structured_output)
        self.assertEqual(11, response.usage.prompt_tokens)
        self.assertEqual(7, response.usage.completion_tokens)
        self.assertEqual("json_object", client.responses.calls[0]["text"]["format"]["type"])
