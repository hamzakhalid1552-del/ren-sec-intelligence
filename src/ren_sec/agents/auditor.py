"""Auditor agent — the anti-hallucination harness.

For every Risk the Structurer emits, we verify that its `source_span` field
actually appears (verbatim, modulo trivial whitespace and smart-quote
normalization) in the original Item 1A text. If a span can't be grounded,
the claim is rejected.

The Auditor never rewrites claims; it only judges them. Re-running the
Structurer is the orchestrator's job.

Why fuzzy match, not strict equality:
- Filings use curly quotes, en dashes, and irregular whitespace that LLMs
  often normalize when echoing.
- Sentence breaks introduced by HTML rendering can change a single space
  into a newline.

We use rapidfuzz `partial_ratio` ≥ 90 as a permissive-but-grounded test:
the LLM may have lightly normalized the text, but it cannot have *invented*
the substance.
"""

from __future__ import annotations

import re

from rapidfuzz import fuzz

from ren_sec.agents.schemas import AuditVerdict, Risk

_DEFAULT_THRESHOLD = 90


class Auditor:
    """Verifies Structurer claims against the verbatim filing text."""

    def __init__(self, fuzzy_threshold: int = _DEFAULT_THRESHOLD) -> None:
        self._threshold = fuzzy_threshold

    def audit_risks(self, risks: list[Risk], source_text: str) -> AuditVerdict:
        """Return an AuditVerdict for the batch.

        A batch is accepted only if every risk's source_span can be located
        in the source. Partial acceptance is intentionally not supported —
        the orchestrator either trusts the whole structurer pass or asks
        for a fresh one.
        """
        if not risks:
            return AuditVerdict(accepted=True, reason="No risks to audit")

        normalized_source = _normalize(source_text)
        rejected: list[str] = []

        for risk in risks:
            if not _is_grounded(risk.source_span, normalized_source, self._threshold):
                rejected.append(risk.risk_id)

        accepted = not rejected
        if accepted:
            reason = f"All {len(risks)} risks verified against source text"
        else:
            reason = (
                f"{len(rejected)} of {len(risks)} risk source_spans could not be "
                f"located in the filing (fuzzy threshold {self._threshold})"
            )
        return AuditVerdict(accepted=accepted, rejected_claim_ids=rejected, reason=reason)


def _is_grounded(span: str, normalized_source: str, threshold: int) -> bool:
    """Cheap exact-substring path, fuzzy path on miss."""
    normalized_span = _normalize(span)
    if not normalized_span:
        return False
    if normalized_span in normalized_source:
        return True
    score = fuzz.partial_ratio(normalized_span, normalized_source)
    return score >= threshold


def _normalize(text: str) -> str:
    """Whitespace + smart-quote normalization for grounding comparison."""
    # Smart quotes -> straight
    text = (
        text.replace("‘", "'")
        .replace("’", "'")
        .replace("“", '"')
        .replace("”", '"')
    )
    # En/em dash -> hyphen
    text = text.replace("–", "-").replace("—", "-")
    # Non-breaking and other unicode whitespace -> regular space
    text = text.replace("\xa0", " ")
    # Collapse runs of whitespace
    text = re.sub(r"\s+", " ", text)
    return text.strip().lower()
