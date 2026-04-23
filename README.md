# llm-core

Shared LLM core library for reusable provider infrastructure across projects.

## Purpose

This package is intentionally narrow. It contains the generic pieces that should
not be copied between application repositories.

Included:

- provider protocols
- provider registry
- shared request and response types
- structured JSON parsing helpers
- usage metadata normalization
- shared exceptions
- mock provider for tests
- OpenAI provider skeleton

Not included:

- shopping-list prompts
- shop-map workflows
- Celery tasks
- database persistence
- project-specific settings

## Repository layout

```text
llm-core/
├── llm_core/
│   ├── __init__.py
│   ├── bootstrap.py
│   ├── exceptions.py
│   ├── protocols.py
│   ├── registry.py
│   ├── structured_output.py
│   ├── types.py
│   ├── usage.py
│   └── providers/
│       ├── __init__.py
│       ├── mock.py
│       └── openai.py
└── tests/
```

## Development

Run the unit tests:

```bash
python3 -m unittest discover -s tests -v
```

## Public surface

Prefer explicit module imports over one large package-level import.

```python
from llm_core.exceptions import LLMCoreError
from llm_core.protocols import LLMProvider
from llm_core.providers.mock import MockProvider
from llm_core.providers.openai import OpenAIProvider, OpenAIProviderConfig
from llm_core.registry import LLMProviderRegistry
from llm_core.structured_output import parse_json_response
from llm_core.types import (
    GenerationOptions,
    ImagePart,
    ImageSourceType,
    LLMRequest,
    LLMResponse,
    Message,
    ResponseFormat,
    TextPart,
)
from llm_core.usage import Usage
```

Project startup can also use the builtin registration helper:

```python
from llm_core.bootstrap import register_builtin_providers

register_builtin_providers(
    [
        {
            "name": "openai-fast",
            "provider": "openai",
            "model": "gpt-4.1-mini",
            "api_key": "env-or-runtime-value",
        },
        {
            "name": "openai-strong",
            "provider": "openai",
            "model": "gpt-5",
            "api_key": "env-or-runtime-value",
        },
        {
            "name": "mock",
            "provider": "mock",
        },
    ]
)
```

This keeps provider implementations shared while leaving actual registration
policy in each consuming project.
