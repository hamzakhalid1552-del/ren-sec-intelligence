"""Tests for the Analyst — deterministic diff + LLM narrative."""

from __future__ import annotations

import json

import numpy as np

from ren_sec.agents.analyst import Analyst
from ren_sec.agents.llm import OllamaJSONClient
from ren_sec.agents.schemas import Risk, RiskCategory


class _SeededEmbedder:
    """Returns deterministic vectors keyed by a substring of the text.

    Each test seeds enough overlap (or lack thereof) between current and
    prior risk texts to drive a known similarity outcome.
    """

    dimension = 8

    def __init__(self, seeds: dict[str, np.ndarray]) -> None:
        self._seeds = {k: _normalize(v) for k, v in seeds.items()}

    def encode_passages(self, texts: list[str]) -> np.ndarray:
        out = []
        for t in texts:
            vec = None
            for key, v in self._seeds.items():
                if key in t:
                    vec = v
                    break
            if vec is None:
                vec = _normalize(np.array([0.5] * self.dimension, dtype=np.float32))
            out.append(vec)
        return np.stack(out)

    def encode_query(self, text: str) -> np.ndarray:  # pragma: no cover - unused here
        return self.encode_passages([text])[0]


def _normalize(v: np.ndarray) -> np.ndarray:
    v = v.astype(np.float32)
    n = np.linalg.norm(v) or 1.0
    return v / n


class _StubOllama:
    def __init__(self, narrative: str = "Risk profile shifted modestly across the period.") -> None:
        self.narrative = narrative

    def chat(self, *, model, messages, format, options):
        return {"message": {"content": json.dumps({"narrative": self.narrative})}}


def _risk(rid: str, title: str, desc: str = "Some description with enough length to validate.") -> Risk:
    return Risk(
        risk_id=rid,
        category=RiskCategory.OPERATIONAL,
        title=title,
        description=desc,
        source_span="x" * 30,
    )


def _analyst(seeds: dict[str, np.ndarray]) -> Analyst:
    return Analyst(
        llm=OllamaJSONClient(client=_StubOllama()),
        embedder=_SeededEmbedder(seeds),
    )


def test_added_when_no_prior_match():
    cur = [_risk("c1", "AI infrastructure cybersecurity exposure")]
    prior = [_risk("p1", "Lithium dependency in supply chain")]
    seeds = {
        "AI infrastructure": np.array([1, 0, 0, 0, 0, 0, 0, 0], dtype=np.float32),
        "Lithium dependency": np.array([0, 1, 0, 0, 0, 0, 0, 0], dtype=np.float32),
    }
    report = _analyst(seeds).compare(
        ticker="X", current_year=2024, prior_year=2023,
        current_risks=cur, prior_risks=prior,
    )
    kinds = {c.kind for c in report.changes}
    assert "added" in kinds
    assert "removed" in kinds


def test_unchanged_when_titles_and_descriptions_are_identical():
    same_text = "Cybersecurity attacks risk"
    cur = [_risk("c1", same_text, desc="Identical description text used in both years.")]
    prior = [_risk("p1", same_text, desc="Identical description text used in both years.")]
    seeds = {same_text: np.array([1, 0, 0, 0, 0, 0, 0, 0], dtype=np.float32)}

    report = _analyst(seeds).compare(
        ticker="X", current_year=2024, prior_year=2023,
        current_risks=cur, prior_risks=prior,
    )
    kinds = [c.kind for c in report.changes]
    assert kinds == ["unchanged"]


def test_reworded_when_match_is_strong_but_text_differs():
    cur = [_risk("c1", "Reworded title shape changed", desc="New description text v2.")]
    prior = [_risk("p1", "Original title shape", desc="Original description text v1.")]
    # Same vector for both => similarity = 1.0 => match; text differs => reworded.
    seeds = {
        "Reworded": np.array([1, 0, 0, 0, 0, 0, 0, 0], dtype=np.float32),
        "Original": np.array([1, 0, 0, 0, 0, 0, 0, 0], dtype=np.float32),
    }
    report = _analyst(seeds).compare(
        ticker="X", current_year=2024, prior_year=2023,
        current_risks=cur, prior_risks=prior,
    )
    assert any(c.kind == "reworded" for c in report.changes)


def test_no_prior_means_everything_added():
    cur = [_risk("c1", "Anything"), _risk("c2", "Else")]
    seeds = {}
    report = _analyst(seeds).compare(
        ticker="X", current_year=2024, prior_year=2023,
        current_risks=cur, prior_risks=[],
    )
    assert all(c.kind == "added" for c in report.changes)
    assert len(report.changes) == 2


def test_narrative_is_populated_from_llm():
    cur = [_risk("c1", "Any title")]
    seeds = {}
    a = Analyst(
        llm=OllamaJSONClient(client=_StubOllama(narrative="Custom narrative response from stub.")),
        embedder=_SeededEmbedder({}),
    )
    report = a.compare(
        ticker="X", current_year=2024, prior_year=2023,
        current_risks=cur, prior_risks=[],
    )
    assert "Custom narrative" in report.narrative
