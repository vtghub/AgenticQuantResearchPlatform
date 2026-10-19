"""Tests for JSON extraction from raw model replies (aqp.llm.router.extract_json)."""

from __future__ import annotations

import pytest
from pydantic import BaseModel

from aqp.llm.router import extract_json, schema_instructions


class _Tiny(BaseModel):
    a: int


def test_plain_json_object() -> None:
    assert extract_json('{"a": 1}') == {"a": 1}


def test_plain_json_with_surrounding_whitespace() -> None:
    assert extract_json('\n  {"a": 1}  \n') == {"a": 1}


def test_json_fenced_block() -> None:
    assert extract_json('```json\n{"a": 1}\n```') == {"a": 1}


def test_unlabelled_fence_with_array() -> None:
    assert extract_json("```\n[1, 2]\n```") == [1, 2]


def test_leading_prose_is_skipped() -> None:
    assert extract_json('Sure! Here you go: {"a": 1} hope it helps') == {"a": 1}


def test_leading_prose_with_nested_object() -> None:
    assert extract_json('Result: {"a": {"b": 2}} done.') == {"a": {"b": 2}}


def test_prose_before_fenced_block() -> None:
    assert extract_json('Here is the answer:\n```json\n{"a": 3}\n```\nThanks') == {"a": 3}


def test_no_json_raises_value_error() -> None:
    with pytest.raises(ValueError, match="no JSON"):
        extract_json("I cannot help with that.")


def test_malformed_json_raises_value_error() -> None:
    with pytest.raises(ValueError):
        extract_json("{not json")


def test_bracket_in_leading_prose_does_not_hide_object() -> None:
    assert extract_json('Note [1]: {"a": 1}') == {"a": 1}


def test_schema_instructions_embed_the_json_schema() -> None:
    text = schema_instructions(_Tiny)
    assert "ONLY a single JSON object" in text
    assert '"properties":{"a":{"title":"A","type":"integer"}}' in text
