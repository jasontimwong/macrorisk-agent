"""Supervisory & Policy Agent – intervention generation and ranking.

Generates, ranks, and applies intervention bundles drawn from a
configurable action library.  An LLM call maps the dominant feedback
loops identified by the Risk Analytics module to the most effective
combination of regulatory interventions.

Action types
------------
- liquidity_buffer      – require institutions to hold additional HQLA
- hy_derisking          – force reduction of high-yield / sub-IG positions
- index_protection      – purchase tail-risk hedges on broad indices
- leverage_tightening   – lower maximum leverage ratios
- margin_addon          – impose additional initial-margin requirements
"""

from __future__ import annotations

import json
import logging
from enum import Enum
from typing import Any, Protocol, Sequence

from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Enums & data models
# ---------------------------------------------------------------------------

class InterventionType(str, Enum):
    """Canonical intervention types from the action library."""

    LIQUIDITY_BUFFER = "liquidity_buffer"
    HY_DERISKING = "hy_derisking"
    INDEX_PROTECTION = "index_protection"
    LEVERAGE_TIGHTENING = "leverage_tightening"
    MARGIN_ADDON = "margin_addon"


class Intervention(BaseModel):
    """A single supervisory intervention with cost/time metadata."""

    type: InterventionType
    magnitude: float = Field(
        ..., description="Size of the action (units depend on type)"
    )
    estimated_cost_bps: float = Field(
        0.0, description="Estimated cost in basis points of AUM"
    )
    implementation_time_days: int = Field(
        1, ge=1, description="Calendar days to implement"
    )
    rationale: str = Field(
        "", description="LLM-generated justification for this action"
    )
    target_feedback_loop: str = Field(
        "",
        description="Which amplification mechanism this intervention mitigates",
    )


class InterventionBundle(BaseModel):
    """An ordered set of interventions proposed for a scenario."""

    scenario_id: str
    interventions: list[Intervention]
    combined_cost_bps: float = 0.0
    expected_risk_reduction_pct: float = Field(
        0.0, description="Estimated % reduction in systemic ES"
    )
    governance_compliant: bool = True


class GovernanceConstraints(BaseModel):
    """Hard limits imposed by the governance layer."""

    max_cost_bps: float = 50.0
    max_implementation_days: int = 30
    allowed_types: list[InterventionType] = Field(
        default_factory=lambda: list(InterventionType),
    )
    max_interventions: int = 5


class SystemState(BaseModel):
    """Minimal system state required to apply an intervention."""

    institution_leverage: dict[str, float] = Field(default_factory=dict)
    institution_liquidity_buffers: dict[str, float] = Field(default_factory=dict)
    institution_hy_exposure: dict[str, float] = Field(default_factory=dict)
    margin_requirements: dict[str, float] = Field(default_factory=dict)
    index_hedge_notional: float = 0.0


# ---------------------------------------------------------------------------
# LLM interface protocol
# ---------------------------------------------------------------------------

class LLMClient(Protocol):
    """Minimal interface for the language model used by the supervisory agent."""

    def chat(self, system: str, user: str) -> str: ...


# ---------------------------------------------------------------------------
# Prompt templates
# ---------------------------------------------------------------------------

_INTERVENTION_SYSTEM_PROMPT = (
    "You are a macroprudential policy advisor.  Given risk analytics outputs "
    "and a stress scenario, propose a ranked list of supervisory interventions "
    "from the action library.  For each intervention specify: type, magnitude, "
    "estimated cost (bps), implementation time (days), the feedback loop it "
    "targets, and a one-sentence rationale.  Output valid JSON only."
)

_INTERVENTION_USER_TEMPLATE = """\
Action library (allowed types): {allowed_types}

Risk metrics summary:
{risk_metrics_json}

Scenario description:
{scenario_json}

Governance constraints:
- Max cost: {max_cost_bps} bps
- Max implementation time: {max_days} days
- Max interventions: {max_interventions}

Propose interventions as a JSON array of objects with keys:
  type, magnitude, estimated_cost_bps, implementation_time_days,
  target_feedback_loop, rationale
"""


# ---------------------------------------------------------------------------
# Supervisory Agent
# ---------------------------------------------------------------------------

class SupervisoryAgent:
    """Generate, rank, and apply regulatory interventions.

    Parameters
    ----------
    llm_client:
        Any object satisfying the :class:`LLMClient` protocol (e.g. a
        LangChain wrapper).  Used for the reasoning step that maps risk
        analytics to interventions.
    default_constraints:
        Fallback governance constraints when none are provided by the
        caller.
    """

    def __init__(
        self,
        llm_client: LLMClient,
        default_constraints: GovernanceConstraints | None = None,
    ) -> None:
        self._llm = llm_client
        self._constraints = default_constraints or GovernanceConstraints()

    # ----- Generation --------------------------------------------------------

    def generate_interventions(
        self,
        risk_metrics: dict[str, Any],
        scenario: dict[str, Any],
        governance_constraints: GovernanceConstraints | None = None,
    ) -> InterventionBundle:
        """Use the LLM to propose an intervention bundle.

        The LLM receives a structured prompt containing the risk-metrics
        summary, the scenario description, and the governance guardrails,
        and must return a JSON array of :class:`Intervention` objects.
        """
        gc = governance_constraints or self._constraints
        allowed = [t.value for t in gc.allowed_types]

        user_prompt = _INTERVENTION_USER_TEMPLATE.format(
            allowed_types=json.dumps(allowed),
            risk_metrics_json=json.dumps(risk_metrics, indent=2),
            scenario_json=json.dumps(scenario, indent=2),
            max_cost_bps=gc.max_cost_bps,
            max_days=gc.max_implementation_days,
            max_interventions=gc.max_interventions,
        )

        raw = self._llm.chat(_INTERVENTION_SYSTEM_PROMPT, user_prompt)

        interventions = self._parse_llm_response(raw, gc)
        combined_cost = sum(iv.estimated_cost_bps for iv in interventions)

        return InterventionBundle(
            scenario_id=scenario.get("scenario_id", "unknown"),
            interventions=interventions,
            combined_cost_bps=combined_cost,
            governance_compliant=self._check_compliance(interventions, gc),
        )

    # ----- Ranking -----------------------------------------------------------

    @staticmethod
    def rank_interventions(
        interventions: Sequence[Intervention],
    ) -> list[Intervention]:
        """Rank interventions by cost-efficiency (risk-reduction per cost).

        Heuristic: prefer lower cost and shorter implementation time.
        Ties are broken by the natural ordering of :class:`InterventionType`.
        """
        def _sort_key(iv: Intervention) -> tuple[float, int, str]:
            return (iv.estimated_cost_bps, iv.implementation_time_days, iv.type.value)

        return sorted(interventions, key=_sort_key)

    # ----- Application -------------------------------------------------------

    @staticmethod
    def apply_intervention(
        intervention: Intervention,
        system_state: SystemState,
    ) -> SystemState:
        """Return a *new* SystemState with the intervention applied.

        The mutations are deterministic and invertible so that
        counterfactual comparisons remain well-defined.
        """
        state = system_state.model_copy(deep=True)

        match intervention.type:
            case InterventionType.LIQUIDITY_BUFFER:
                for inst in state.institution_liquidity_buffers:
                    state.institution_liquidity_buffers[inst] += intervention.magnitude

            case InterventionType.HY_DERISKING:
                for inst in state.institution_hy_exposure:
                    current = state.institution_hy_exposure[inst]
                    state.institution_hy_exposure[inst] = max(
                        0.0, current * (1.0 - intervention.magnitude / 100.0)
                    )

            case InterventionType.INDEX_PROTECTION:
                state.index_hedge_notional += intervention.magnitude

            case InterventionType.LEVERAGE_TIGHTENING:
                for inst in state.institution_leverage:
                    current = state.institution_leverage[inst]
                    state.institution_leverage[inst] = min(
                        current, intervention.magnitude
                    )

            case InterventionType.MARGIN_ADDON:
                for inst in state.margin_requirements:
                    state.margin_requirements[inst] += intervention.magnitude

        return state

    # ----- Internal helpers --------------------------------------------------

    @staticmethod
    def _parse_llm_response(
        raw: str,
        gc: GovernanceConstraints,
    ) -> list[Intervention]:
        """Best-effort parsing of the LLM JSON output."""
        try:
            start = raw.index("[")
            end = raw.rindex("]") + 1
            items = json.loads(raw[start:end])
        except (ValueError, json.JSONDecodeError):
            logger.warning("LLM response is not valid JSON; returning empty bundle")
            return []

        interventions: list[Intervention] = []
        for item in items:
            try:
                iv = Intervention(**item)
                if iv.type in gc.allowed_types:
                    interventions.append(iv)
            except Exception:
                logger.warning("Skipping malformed intervention item: %s", item)
                continue

        return interventions[: gc.max_interventions]

    @staticmethod
    def _check_compliance(
        interventions: Sequence[Intervention],
        gc: GovernanceConstraints,
    ) -> bool:
        """Verify the bundle satisfies governance hard limits."""
        if len(interventions) > gc.max_interventions:
            return False
        if sum(iv.estimated_cost_bps for iv in interventions) > gc.max_cost_bps:
            return False
        if any(iv.implementation_time_days > gc.max_implementation_days for iv in interventions):
            return False
        if any(iv.type not in gc.allowed_types for iv in interventions):
            return False
        return True
