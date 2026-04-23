from __future__ import annotations

import unittest

from llm_core.exceptions import StructuredOutputError
from llm_core.structured_output import extract_json_string, parse_json_response


class StructuredOutputTests(unittest.TestCase):
    def test_extracts_fenced_json(self) -> None:
        text = "Here is the result:\n```json\n{\"items\": [1, 2]}\n```"

        extracted = extract_json_string(text)

        self.assertEqual('{"items": [1, 2]}', extracted)

    def test_extracts_inline_json_object(self) -> None:
        text = 'Result: {"name": "tomato", "qty": 2} done.'

        extracted = parse_json_response(text)

        self.assertEqual({"name": "tomato", "qty": 2}, extracted)

    def test_raises_when_no_json_is_present(self) -> None:
        with self.assertRaises(StructuredOutputError):
            parse_json_response("plain text only")
