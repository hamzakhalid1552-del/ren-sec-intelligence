"""Inter-agent schemas — every payload between agents is one of these models.

Three rules:
1. **No dicts between agents.** If a payload doesn't have a Pydantic model
   here, it doesn't belong on an agent boundary.
2. **`Risk.source_span` is mandatory.** Without verbatim source text the
   Auditor cannot ground a claim, and an ungrounded claim is just a
   confidently worded hallucination.
3. **`RiskCategory` is closed.** The LLM never invents categories — if it
   tries, validation rejects and the LLM gets a chance to repair.
"""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field


class RiskCategory(str, Enum):
    """The fixed taxonomy of risk types we tag.

    Chosen to cover the substantive 10-K risk universe without overlap. Every
    real Risk Factor we've inspected fits one of these. Adding a new category
    is a deliberate change, not something a model decides on the fly.
    """

    OPERATIONAL = "operational"
    FINANCIAL = "financial"
    REGULATORY = "regulatory"
    CYBERSECURITY = "cybersecurity"
    SUPPLY_CHAIN = "supply_chain"
    LEGAL = "legal"
    GEOPOLITICAL = "geopolitical"
    CLIMATE = "climate"
    TECHNOLOGY = "technology"
    MACRO = "macro"


SeverityLevel = Literal["low", "medium", "high"]


class Risk(BaseModel):
    """A single discrete risk extracted from an Item 1A section."""

    risk_id: str = Field(description="Stable id within a filing — index-based or hashed")
    category: RiskCategory
    title: str = Field(description="Short headline for this risk", min_length=3, max_length=200)
    description: str = Field(
        description="1–3 sentence summary suitable for the UI",
        min_length=10,
    )
    source_span: str = Field(
        description="Verbatim text from the filing the Auditor verifies against",
        min_length=20,
    )
    severity_signal: SeverityLevel | None = None


ChangeKind = Literal["added", "removed", "reworded", "unchanged"]


class RiskChange(BaseModel):
    """A single delta when comparing two fiscal years.

    Shape is deliberately wide: callers reading a 'reworded' change want both
    the old and new text; callers handling 'added' want only the current.
    The Analyst fills in whichever fields apply for each kind.
    """

    kind: ChangeKind
    current_risk: Risk | None = None
    prior_risk: Risk | None = None
    similarity: float | None = Field(
        default=None,
        description="Cosine similarity in [0, 1] for matched pairs; None for added/removed",
    )


class EvolutionReport(BaseModel):
    """Comparative-analyst output for one (current_year, prior_year) pair."""

    ticker: str
    current_year: int
    prior_year: int
    changes: list[RiskChange]
    narrative: str = Field(
        description="LLM-written prose summary written from the deterministic diff",
        min_length=20,
    )


class AuditVerdict(BaseModel):
    """Auditor's grounded judgement on a batch of agent claims."""

    accepted: bool
    rejected_claim_ids: list[str] = Field(
        default_factory=list,
        description="Risk.risk_id values that failed grounding",
    )
    reason: str = ""


class JobState(BaseModel):
    """Persisted state for a single ingestion+analysis job.

    Lives in Redis once the API layer exists; for now the orchestrator owns
    it directly. Agents only read; the orchestrator is the sole writer.
    """

    job_id: str
    ticker: str
    status: Literal[
        "pending",
        "fetching",
        "extracting",
        "indexing",
        "selecting",
        "structuring",
        "auditing",
        "analyzing",
        "done",
        "error",
    ] = "pending"
    current_step: str = ""
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    # Filled progressively as the FSM advances
    risks_by_year: dict[int, list[Risk]] = Field(default_factory=dict)
    audits_by_year: dict[int, AuditVerdict] = Field(default_factory=dict)
    evolution: list[EvolutionReport] = Field(default_factory=list)

    error: str | None = None
    audit_retries: int = 0

    def touch(self) -> None:
        self.updated_at = datetime.now(timezone.utc)
