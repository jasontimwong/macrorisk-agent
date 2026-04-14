"""Prompt templates for the Scenario Agent (Algorithm 2).

Implements three prompt stages from the paper:
  S1 – Narrative generation (RAG-grounded stress narrative)
  S2 – Constraint schema generation (structured JSON output)
  S3 – Repair prompt (fix validation failures while preserving valid fields)
"""

from __future__ import annotations

from dataclasses import dataclass
from string import Template
from typing import Any


# ---------------------------------------------------------------------------
# S1 – Narrative Generation
# ---------------------------------------------------------------------------

NARRATIVE_SYSTEM = (
    "You are an expert financial risk analyst specialising in stress scenario "
    "design. Generate a coherent stress narrative based on the provided "
    "evidence fragments and governance constraints."
)

NARRATIVE_USER = Template(
    """\
Format requirements:
- Length: 150-300 words
- Structure: (1) macro trigger, (2) transmission mechanism, \
(3) institutional impact, (4) policy response (if applicable)
- Severity: ${severity_level}

Evidence fragments:
${formatted_evidence}

Governance constraints:
${governance_constraints}

Generate a narrative that is "severe yet plausible" and consistent with \
the evidence above."""
)


# ---------------------------------------------------------------------------
# S2 – Constraint Schema Generation
# ---------------------------------------------------------------------------

SCHEMA_SYSTEM = (
    "You are a quantitative financial engineer. Convert the following stress "
    "narrative into a structured constraint schema (JSON format)."
)

SCHEMA_USER = Template(
    """\
Schema template:
${json_schema_template}

Rules:
1. All numerical values must be bounded by historical ranges provided in \
the evidence.
2. Factor shocks must follow risk-off consistency rules: \
[C1] equity<-15% => vol>0; \
[C2] credit spread>100bps => depth_mult<0.9; \
[C3] correlation matrix must be positive definite; \
[C4] path constraints internally consistent.
3. Liquidity degradation must be directionally consistent with factor shocks.
4. If evidence is insufficient for a field, use conservative (less severe) \
estimates.

Narrative:
${narrative}

Evidence (with magnitudes):
${evidence_with_magnitudes}

Output ONLY valid JSON matching the schema template."""
)


# ---------------------------------------------------------------------------
# S3 – Repair Prompt
# ---------------------------------------------------------------------------

REPAIR_SYSTEM = (
    "You are a quantitative financial engineer. Repair the following "
    "scenario schema so that it passes validation."
)

REPAIR_USER = Template(
    """\
The following scenario schema failed validation with these errors:
${validation_errors}

Original schema:
${original_schema}

Fix ONLY the fields that caused validation failures. Return the corrected \
schema in the same JSON format. Preserve all valid fields unchanged."""
)


# ---------------------------------------------------------------------------
# Default JSON schema template for constraint schemas
# ---------------------------------------------------------------------------

DEFAULT_SCHEMA_TEMPLATE: dict[str, Any] = {
    "scenario_id": "<string>",
    "narrative_hash": "<sha256>",
    "factor_shocks": {
        "equity": {"terminal_pct": "<float>", "path_speed": "<fast|moderate|slow>"},
        "rates": {"terminal_bps": "<float>", "path_speed": "<fast|moderate|slow>"},
        "credit_spread": {"terminal_bps": "<float>", "path_speed": "<fast|moderate|slow>"},
        "fx": {"terminal_pct": "<float>", "path_speed": "<fast|moderate|slow>"},
        "commodity": {"terminal_pct": "<float>", "path_speed": "<fast|moderate|slow>"},
        "volatility": {"terminal_pct": "<float>", "path_speed": "<fast|moderate|slow>"},
    },
    "correlation_overrides": {
        "matrix": "< NxN list[list[float]] — must be positive definite >",
        "factors": ["equity", "rates", "credit_spread", "fx", "commodity", "volatility"],
    },
    "liquidity": {
        "bid_ask_multiplier": "<float >=1.0>",
        "depth_multiplier": "<float 0-1>",
        "funding_spread_bps": "<float >=0>",
    },
    "horizon_days": "<int>",
    "severity_label": "<mild|moderate|severe|extreme>",
}


# ---------------------------------------------------------------------------
# Helper: render a prompt template with keyword arguments
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class RenderedPrompt:
    """A (system, user) message pair ready for the LLM."""

    system: str
    user: str


def render_narrative_prompt(
    *,
    severity_level: str,
    formatted_evidence: str,
    governance_constraints: str,
) -> RenderedPrompt:
    """Render prompt S1 (narrative generation)."""
    return RenderedPrompt(
        system=NARRATIVE_SYSTEM,
        user=NARRATIVE_USER.safe_substitute(
            severity_level=severity_level,
            formatted_evidence=formatted_evidence,
            governance_constraints=governance_constraints,
        ),
    )


def render_schema_prompt(
    *,
    narrative: str,
    evidence_with_magnitudes: str,
    json_schema_template: str | None = None,
) -> RenderedPrompt:
    """Render prompt S2 (constraint schema generation)."""
    import json

    template_str = json_schema_template or json.dumps(
        DEFAULT_SCHEMA_TEMPLATE, indent=2
    )
    return RenderedPrompt(
        system=SCHEMA_SYSTEM,
        user=SCHEMA_USER.safe_substitute(
            json_schema_template=template_str,
            narrative=narrative,
            evidence_with_magnitudes=evidence_with_magnitudes,
        ),
    )


def render_repair_prompt(
    *,
    validation_errors: str,
    original_schema: str,
) -> RenderedPrompt:
    """Render prompt S3 (repair prompt)."""
    return RenderedPrompt(
        system=REPAIR_SYSTEM,
        user=REPAIR_USER.safe_substitute(
            validation_errors=validation_errors,
            original_schema=original_schema,
        ),
    )
