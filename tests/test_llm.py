"""Tests for the Ollama JSON-mode wrapper.

We never call the real Ollama daemon — a small fake client returns canned
chat responses so we can drive the validation + repair-retry path
deterministically.
"""

from __future__ import annotations

import json

import pytest
from pydantic import BaseModel, Field

from ren_sec.agents.llm import LLMValidationError, OllamaJSONClient


class _Echo(BaseModel):
    value: str = Field(min_length=1)
    count: int


class _FakeOllama:
    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)
        self.calls: list[list[dict]] = []

    def chat(self, *, model, messages, format, options):
        assert format == "json"
        self.calls.append(messages)
        if not self._responses:
            raise RuntimeError("no more canned responses")
        text = self._responses.pop(0)
        return {"message": {"content": text}}


def test_returns_validated_pydantic_on_first_success():
    fake = _FakeOllama([json.dumps({"value": "hello", "count": 3})])
    llm = OllamaJSONClient(client=fake)
    out = llm.generate_json("anything", _Echo)
    assert isinstance(out, _Echo)
    assert out.value == "hello"
    assert out.count == 3
    assert len(fake.calls) == 1


def test_repairs_on_validation_failure():
    # First response: missing required field. Second: valid.
    fake = _FakeOllama([
        json.dumps({"value": "only-value"}),  # missing 'count'
        json.dumps({"value": "ok", "count": 7}),
    ])
    llm = OllamaJSONClient(client=fake)
    out = llm.generate_json("anything", _Echo)
    assert out.count == 7
    assert len(fake.calls) == 2
    # The repair message should reference the validation error.
    repair_user_msg = fake.calls[1][-1]["content"]
    assert "failed schema validation" in repair_user_msg


def test_raises_after_two_failures():
    fake = _FakeOllama([
        "not even json",
        json.dumps({"value": ""}),  # still invalid
    ])
    llm = OllamaJSONClient(client=fake)
    with pytest.raises(LLMValidationError):
        llm.generate_json("anything", _Echo)
    assert len(fake.calls) == 2


def test_system_prompt_is_prepended_with_schema_hint():
    fake = _FakeOllama([json.dumps({"value": "x", "count": 1})])
    llm = OllamaJSONClient(client=fake)
    llm.generate_json("user prompt", _Echo, system="custom system text")
    sent_system = fake.calls[0][0]
    assert sent_system["role"] == "system"
    assert "custom system text" in sent_system["content"]
    assert "JSON Schema" in sent_system["content"]
