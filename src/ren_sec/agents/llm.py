"""Ollama JSON-mode client.

Local LLMs are imperfect at structured output. We defend against that with:
- `format="json"` to force JSON-shaped responses,
- Pydantic validation against a known schema,
- Exactly one repair retry that feeds the validation error back so the model
  can correct itself.

If the second attempt still fails we surface the error rather than papering
over it — a structurally broken response is a real problem the orchestrator
needs to know about.
"""

from __future__ import annotations

import json
import logging
from typing import TYPE_CHECKING, TypeVar

from pydantic import BaseModel, ValidationError

from ren_sec.config import settings

if TYPE_CHECKING:  # pragma: no cover
    import ollama

log = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)

_DEFAULT_TEMPERATURE = 0.1
_REPAIR_TEMPERATURE = 0.0


class LLMValidationError(RuntimeError):
    """Raised when the model fails to return schema-valid JSON after one repair."""


class OllamaJSONClient:
    """Thin wrapper that produces validated Pydantic instances from Ollama."""

    def __init__(
        self,
        model: str | None = None,
        host: str | None = None,
        client: object | None = None,
    ) -> None:
        self._model = model or settings.ollama_model
        self._host = host or settings.ollama_host
        # `client` is duck-typed so tests can pass a fake without importing ollama.
        self._client = client
        self._owns_client = client is None

    @property
    def client(self):
        if self._client is None:
            import ollama

            self._client = ollama.Client(host=self._host)
        return self._client

    @property
    def model_name(self) -> str:
        return self._model

    # ------------------------------------------------------------------------

    def generate_json(
        self,
        user_prompt: str,
        schema: type[T],
        *,
        system: str | None = None,
        temperature: float = _DEFAULT_TEMPERATURE,
    ) -> T:
        """Run a single JSON generation, validate, and return the Pydantic instance.

        Raises:
            LLMValidationError: if the response can't be parsed/validated even
                after one repair attempt.
        """
        schema_hint = _schema_prompt(schema)
        full_system = (system + "\n\n" if system else "") + schema_hint

        messages: list[dict[str, str]] = [
            {"role": "system", "content": full_system},
            {"role": "user", "content": user_prompt},
        ]

        raw = self._chat(messages, temperature)
        try:
            return schema.model_validate_json(raw)
        except (ValidationError, json.JSONDecodeError) as first_err:
            log.warning("LLM JSON validation failed; attempting repair: %s", first_err)
            repair_messages = messages + [
                {"role": "assistant", "content": raw},
                {
                    "role": "user",
                    "content": (
                        "Your previous response failed schema validation with this "
                        f"error:\n\n{first_err}\n\n"
                        "Return ONLY a JSON object that matches the schema. No prose, "
                        "no markdown fences, no explanation."
                    ),
                },
            ]
            repaired = self._chat(repair_messages, _REPAIR_TEMPERATURE)
            try:
                return schema.model_validate_json(repaired)
            except (ValidationError, json.JSONDecodeError) as second_err:
                raise LLMValidationError(
                    f"LLM failed to produce valid {schema.__name__} after repair: "
                    f"{second_err}\n\nLast output: {repaired[:500]}"
                ) from second_err

    # ------------------------------------------------------------------------

    def _chat(self, messages: list[dict[str, str]], temperature: float) -> str:
        resp = self.client.chat(
            model=self._model,
            messages=messages,
            format="json",
            options={"temperature": temperature},
        )
        # Ollama returns either {"message": {"content": "..."}} (dict-like)
        # or a typed object; access defensively.
        msg = resp["message"] if isinstance(resp, dict) else resp.message
        content = msg["content"] if isinstance(msg, dict) else msg.content
        return str(content).strip()


def _schema_prompt(schema: type[BaseModel]) -> str:
    """Render a compact schema description suitable for the system prompt."""
    js = schema.model_json_schema()
    return (
        "You must respond with a single JSON object that conforms exactly to "
        "this JSON Schema. Do not include prose, code fences, or extra fields:\n\n"
        f"{json.dumps(js, indent=2)}"
    )
