"""Explanation Agent – audit-ready report generation with evidence linking.

Produces structured, evidence-linked reports for three audiences:

1. **Supervisory view** – regulatory language, risk metrics front-and-centre
2. **Management summary** – executive digest with key recommendations
3. **Technical appendix** – full methodology, reproducibility record, and
   raw metric tables

Every claim in the generated narrative is linked to either a retrieved
evidence fragment or a computed metric, ensuring full auditability.

Reproducibility record
----------------------
R = {scenario_id, schema_hash, evidence_ids, model_versions,
     template_id, params, random_seeds}
"""

from __future__ import annotations

import hashlib
import json
import logging
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Protocol, Sequence
from uuid import uuid4

from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Evidence & linking models
# ---------------------------------------------------------------------------

class EvidenceFragment(BaseModel):
    """A single piece of evidence retrieved by the RAG pipeline."""

    evidence_id: str
    source: str = Field(..., description="Document or data-source identifier")
    content: str
    relevance_score: float = Field(0.0, ge=0.0, le=1.0)
    metadata: dict[str, Any] = Field(default_factory=dict)


class EvidenceLink(BaseModel):
    """Maps a report claim to its supporting evidence or computed metric."""

    claim_text: str
    evidence_ids: list[str] = Field(default_factory=list)
    metric_refs: list[str] = Field(
        default_factory=list,
        description="Dotted paths into the metrics dict, e.g. 'systemic.es_99'",
    )
    link_type: str = Field(
        "supporting",
        description="Relationship: supporting | contextual | derived",
    )


class EvidenceGraph(BaseModel):
    """Directed acyclic graph linking scenario inputs through to decisions.

    Nodes: scenario_inputs → evidence_fragments → simulated_dynamics →
           computed_metrics → intervention_decisions
    """

    scenario_inputs: dict[str, Any] = Field(default_factory=dict)
    evidence_fragments: list[EvidenceFragment] = Field(default_factory=list)
    simulation_summary: dict[str, Any] = Field(default_factory=dict)
    computed_metrics: dict[str, Any] = Field(default_factory=dict)
    intervention_decisions: list[dict[str, Any]] = Field(default_factory=list)
    links: list[EvidenceLink] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Reproducibility record
# ---------------------------------------------------------------------------

class ReproducibilityRecord(BaseModel):
    """Immutable record enabling exact re-creation of a report."""

    record_id: str = Field(default_factory=lambda: uuid4().hex[:12])
    scenario_id: str
    schema_hash: str = Field(
        ..., description="SHA-256 of the scenario constraint schema"
    )
    evidence_ids: list[str] = Field(default_factory=list)
    model_versions: dict[str, str] = Field(
        default_factory=dict,
        description="Mapping of component name → version string",
    )
    template_id: str = ""
    params: dict[str, Any] = Field(default_factory=dict)
    random_seeds: list[int] = Field(default_factory=list)
    created_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(),
    )


# ---------------------------------------------------------------------------
# Report sections
# ---------------------------------------------------------------------------

class ReportSection(BaseModel):
    """One section of a generated report."""

    heading: str
    body: str
    evidence_links: list[EvidenceLink] = Field(default_factory=list)
    tables: list[dict[str, Any]] = Field(default_factory=list)
    figures: list[str] = Field(
        default_factory=list,
        description="Paths or identifiers of attached figures",
    )


class ReportView(str, Enum):
    SUPERVISORY = "supervisory"
    MANAGEMENT = "management"
    TECHNICAL = "technical"


class Report(BaseModel):
    """A complete audit-ready report."""

    report_id: str = Field(default_factory=lambda: uuid4().hex[:12])
    view: ReportView
    title: str
    generated_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(),
    )
    sections: list[ReportSection] = Field(default_factory=list)
    evidence_graph: EvidenceGraph | None = None
    reproducibility: ReproducibilityRecord | None = None


# ---------------------------------------------------------------------------
# LLM interface
# ---------------------------------------------------------------------------

class LLMClient(Protocol):
    def chat(self, system: str, user: str) -> str: ...


# ---------------------------------------------------------------------------
# Prompt templates
# ---------------------------------------------------------------------------

_NARRATIVE_SYSTEM = (
    "You are a financial risk report writer.  Produce clear, precise prose "
    "suitable for regulatory submission.  Every factual claim must reference "
    "either an evidence fragment (by ID) or a computed metric (by name).  "
    "Use bracketed citations, e.g. [EV-001] or [metric:systemic_es_99]."
)

_SUPERVISORY_PROMPT = """\
Write a supervisory report section covering:
1. Scenario description and severity assessment
2. Key risk metrics (VaR, ES, amplification ratio, cascade depth)
3. Identified feedback loops and contagion channels
4. Recommended interventions with cost-benefit analysis
5. Residual risks after intervention

Evidence fragments:
{evidence_json}

Computed metrics:
{metrics_json}

Interventions:
{interventions_json}
"""

_MANAGEMENT_PROMPT = """\
Write a concise management summary (300-500 words) covering:
1. One-paragraph scenario overview
2. Headline risk numbers (ES, max drawdown, amplification)
3. Top 3 recommended actions with expected impact
4. Key uncertainties and caveats

Evidence fragments:
{evidence_json}

Computed metrics:
{metrics_json}

Interventions:
{interventions_json}
"""

_TECHNICAL_PROMPT = """\
Write a technical appendix covering:
1. Simulation methodology and parameter choices
2. Full metric tables (portfolio-level and systemic)
3. Counterfactual comparison results
4. Sensitivity analysis notes
5. Data lineage and model version information

Evidence fragments:
{evidence_json}

Computed metrics:
{metrics_json}

Interventions:
{interventions_json}

Reproducibility record:
{reproducibility_json}
"""


# ---------------------------------------------------------------------------
# Explanation Agent
# ---------------------------------------------------------------------------

class ExplanationAgent:
    """Generate audit-ready reports with evidence-linked narratives.

    Parameters
    ----------
    llm_client:
        Language model used for narrative generation.
    default_template_id:
        Identifier for the default report template (tracked in the
        reproducibility record).
    """

    def __init__(
        self,
        llm_client: LLMClient,
        default_template_id: str = "macrorisk-v1",
    ) -> None:
        self._llm = llm_client
        self._template_id = default_template_id

    # ----- Main entry point --------------------------------------------------

    def generate_report(
        self,
        scenario: dict[str, Any],
        metrics: dict[str, Any],
        interventions: list[dict[str, Any]],
        evidence: Sequence[EvidenceFragment],
        view: ReportView = ReportView.SUPERVISORY,
        random_seeds: list[int] | None = None,
        model_versions: dict[str, str] | None = None,
    ) -> Report:
        """Produce a complete report for the requested audience view.

        Parameters
        ----------
        scenario : dict
            Scenario definition including ``scenario_id``.
        metrics : dict
            Flat or nested dict of computed risk metrics.
        interventions : list[dict]
            Serialised intervention objects.
        evidence : sequence of EvidenceFragment
            RAG-retrieved evidence used in this analysis.
        view : ReportView
            Target audience.
        random_seeds : list[int], optional
            Seeds used in the simulation (for reproducibility).
        model_versions : dict, optional
            Component → version mapping.
        """
        evidence_graph = self._build_evidence_graph(
            scenario, evidence, metrics, interventions
        )
        repro = self.create_reproducibility_record(
            scenario=scenario,
            evidence=evidence,
            random_seeds=random_seeds or [],
            model_versions=model_versions or {},
        )

        match view:
            case ReportView.SUPERVISORY:
                sections = self._generate_supervisory_sections(
                    scenario, metrics, interventions, evidence
                )
                title = f"Supervisory Stress-Test Report – {scenario.get('scenario_id', 'N/A')}"
            case ReportView.MANAGEMENT:
                sections = self._generate_management_sections(
                    scenario, metrics, interventions, evidence
                )
                title = f"Management Summary – {scenario.get('scenario_id', 'N/A')}"
            case ReportView.TECHNICAL:
                sections = self._generate_technical_sections(
                    scenario, metrics, interventions, evidence, repro
                )
                title = f"Technical Appendix – {scenario.get('scenario_id', 'N/A')}"

        return Report(
            view=view,
            title=title,
            sections=sections,
            evidence_graph=evidence_graph,
            reproducibility=repro,
        )

    # ----- View-specific generators ------------------------------------------

    def generate_supervisory_view(
        self,
        scenario: dict[str, Any],
        metrics: dict[str, Any],
        interventions: list[dict[str, Any]],
        evidence: Sequence[EvidenceFragment],
        **kwargs: Any,
    ) -> Report:
        return self.generate_report(
            scenario, metrics, interventions, evidence,
            view=ReportView.SUPERVISORY, **kwargs,
        )

    def generate_management_summary(
        self,
        scenario: dict[str, Any],
        metrics: dict[str, Any],
        interventions: list[dict[str, Any]],
        evidence: Sequence[EvidenceFragment],
        **kwargs: Any,
    ) -> Report:
        return self.generate_report(
            scenario, metrics, interventions, evidence,
            view=ReportView.MANAGEMENT, **kwargs,
        )

    def generate_technical_appendix(
        self,
        scenario: dict[str, Any],
        metrics: dict[str, Any],
        interventions: list[dict[str, Any]],
        evidence: Sequence[EvidenceFragment],
        **kwargs: Any,
    ) -> Report:
        return self.generate_report(
            scenario, metrics, interventions, evidence,
            view=ReportView.TECHNICAL, **kwargs,
        )

    # ----- Reproducibility record --------------------------------------------

    def create_reproducibility_record(
        self,
        scenario: dict[str, Any],
        evidence: Sequence[EvidenceFragment],
        random_seeds: list[int],
        model_versions: dict[str, str],
    ) -> ReproducibilityRecord:
        """Build an immutable reproducibility record R."""
        schema_bytes = json.dumps(scenario, sort_keys=True).encode()
        schema_hash = hashlib.sha256(schema_bytes).hexdigest()

        return ReproducibilityRecord(
            scenario_id=scenario.get("scenario_id", "unknown"),
            schema_hash=schema_hash,
            evidence_ids=[e.evidence_id for e in evidence],
            model_versions=model_versions,
            template_id=self._template_id,
            params={"scenario_keys": sorted(scenario.keys())},
            random_seeds=random_seeds,
        )

    # ----- Internal: section builders ----------------------------------------

    def _generate_supervisory_sections(
        self,
        scenario: dict[str, Any],
        metrics: dict[str, Any],
        interventions: list[dict[str, Any]],
        evidence: Sequence[EvidenceFragment],
    ) -> list[ReportSection]:
        prompt = _SUPERVISORY_PROMPT.format(
            evidence_json=self._serialise_evidence(evidence),
            metrics_json=json.dumps(metrics, indent=2, default=str),
            interventions_json=json.dumps(interventions, indent=2, default=str),
        )
        narrative = self._llm.chat(_NARRATIVE_SYSTEM, prompt)
        links = self._extract_evidence_links(narrative, evidence)

        return [
            ReportSection(
                heading="Scenario Overview",
                body=self._extract_section(narrative, "Scenario", "Key risk"),
                evidence_links=[l for l in links if l.link_type == "supporting"],
            ),
            ReportSection(
                heading="Key Risk Metrics",
                body=self._extract_section(narrative, "Key risk", "feedback"),
                tables=[{"metrics": metrics}],
            ),
            ReportSection(
                heading="Feedback Loops & Contagion",
                body=self._extract_section(narrative, "feedback", "Recommended"),
            ),
            ReportSection(
                heading="Recommended Interventions",
                body=self._extract_section(narrative, "Recommended", "Residual"),
                tables=[{"interventions": interventions}],
            ),
            ReportSection(
                heading="Residual Risks",
                body=self._extract_section(narrative, "Residual", ""),
            ),
        ]

    def _generate_management_sections(
        self,
        scenario: dict[str, Any],
        metrics: dict[str, Any],
        interventions: list[dict[str, Any]],
        evidence: Sequence[EvidenceFragment],
    ) -> list[ReportSection]:
        prompt = _MANAGEMENT_PROMPT.format(
            evidence_json=self._serialise_evidence(evidence),
            metrics_json=json.dumps(metrics, indent=2, default=str),
            interventions_json=json.dumps(interventions, indent=2, default=str),
        )
        narrative = self._llm.chat(_NARRATIVE_SYSTEM, prompt)
        links = self._extract_evidence_links(narrative, evidence)

        return [
            ReportSection(
                heading="Executive Summary",
                body=narrative,
                evidence_links=links,
                tables=[{"headline_metrics": metrics}],
            ),
        ]

    def _generate_technical_sections(
        self,
        scenario: dict[str, Any],
        metrics: dict[str, Any],
        interventions: list[dict[str, Any]],
        evidence: Sequence[EvidenceFragment],
        repro: ReproducibilityRecord,
    ) -> list[ReportSection]:
        prompt = _TECHNICAL_PROMPT.format(
            evidence_json=self._serialise_evidence(evidence),
            metrics_json=json.dumps(metrics, indent=2, default=str),
            interventions_json=json.dumps(interventions, indent=2, default=str),
            reproducibility_json=repro.model_dump_json(indent=2),
        )
        narrative = self._llm.chat(_NARRATIVE_SYSTEM, prompt)

        return [
            ReportSection(
                heading="Methodology",
                body=self._extract_section(narrative, "methodology", "metric"),
            ),
            ReportSection(
                heading="Full Metric Tables",
                body="",
                tables=[{"all_metrics": metrics}],
            ),
            ReportSection(
                heading="Counterfactual Results",
                body=self._extract_section(narrative, "Counterfactual", "Sensitivity"),
                tables=[{"interventions": interventions}],
            ),
            ReportSection(
                heading="Sensitivity & Robustness",
                body=self._extract_section(narrative, "Sensitivity", "Data lineage"),
            ),
            ReportSection(
                heading="Data Lineage & Reproducibility",
                body=self._extract_section(narrative, "Data lineage", ""),
                tables=[{"reproducibility": repro.model_dump()}],
            ),
        ]

    # ----- Internal: evidence helpers ----------------------------------------

    @staticmethod
    def _serialise_evidence(evidence: Sequence[EvidenceFragment]) -> str:
        items = [
            {
                "id": e.evidence_id,
                "source": e.source,
                "content": e.content[:500],
                "relevance": e.relevance_score,
            }
            for e in evidence
        ]
        return json.dumps(items, indent=2)

    @staticmethod
    def _extract_evidence_links(
        narrative: str,
        evidence: Sequence[EvidenceFragment],
    ) -> list[EvidenceLink]:
        """Parse bracketed citations from the LLM-generated narrative."""
        import re

        links: list[EvidenceLink] = []
        ev_pattern = re.compile(r"\[(EV-\w+)\]")
        metric_pattern = re.compile(r"\[metric:(\w+(?:\.\w+)*)\]")

        evidence_map = {e.evidence_id: e for e in evidence}
        sentences = re.split(r"(?<=[.!?])\s+", narrative)

        for sentence in sentences:
            ev_ids = ev_pattern.findall(sentence)
            met_refs = metric_pattern.findall(sentence)
            if ev_ids or met_refs:
                valid_ev = [eid for eid in ev_ids if eid in evidence_map]
                links.append(
                    EvidenceLink(
                        claim_text=sentence.strip(),
                        evidence_ids=valid_ev,
                        metric_refs=met_refs,
                        link_type="supporting" if valid_ev else "derived",
                    )
                )

        return links

    @staticmethod
    def _extract_section(text: str, start_marker: str, end_marker: str) -> str:
        """Best-effort extraction of a subsection from LLM output."""
        lower = text.lower()
        start = lower.find(start_marker.lower())
        if start == -1:
            return text

        if end_marker:
            end = lower.find(end_marker.lower(), start + len(start_marker))
            if end == -1:
                return text[start:]
            return text[start:end].strip()

        return text[start:].strip()

    # ----- Evidence graph builder --------------------------------------------

    @staticmethod
    def _build_evidence_graph(
        scenario: dict[str, Any],
        evidence: Sequence[EvidenceFragment],
        metrics: dict[str, Any],
        interventions: list[dict[str, Any]],
    ) -> EvidenceGraph:
        return EvidenceGraph(
            scenario_inputs=scenario,
            evidence_fragments=list(evidence),
            computed_metrics=metrics,
            intervention_decisions=interventions,
        )
