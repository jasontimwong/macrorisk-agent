"""Counterfactual re-simulation framework.

Re-runs the simulation engine under the *same* stochastic draw Ω_s but
with one or more supervisory interventions applied, then computes:

    ΔΦ = E[Φ(post-intervention)] − E[Φ(pre-intervention)]

for every tracked risk metric Φ.  The comparison report also records
side-effects (capital usage, liquidity consumption) and links each
intervention to the amplification mechanism it mitigates.
"""

from __future__ import annotations

import logging
from typing import Any, Protocol, Sequence

from pydantic import BaseModel, Field

from .intervention import Intervention, InterventionBundle, SystemState

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Protocol: simulation engine interface
# ---------------------------------------------------------------------------

class SimulationEngine(Protocol):
    """Minimal interface that the counterfactual evaluator needs from the
    simulation layer.
    """

    def run(
        self,
        scenario: dict[str, Any],
        system_state: SystemState,
        random_seed: int | None = None,
    ) -> "SimulationResult": ...


# ---------------------------------------------------------------------------
# Data models
# ---------------------------------------------------------------------------

class SimulationResult(BaseModel):
    """Subset of simulation output consumed by the counterfactual evaluator."""

    scenario_id: str
    aggregate_loss: float
    systemic_var_99: float
    systemic_es_99: float
    amplification_ratio: float
    num_defaults: int
    cascade_depth: int
    total_liquidity_shortfall: float
    total_forced_selling: float
    capital_usage_pct: float = Field(
        0.0, description="Fraction of total system capital consumed"
    )
    liquidity_consumption_pct: float = Field(
        0.0, description="Fraction of total HQLA consumed"
    )
    extra_metrics: dict[str, float] = Field(default_factory=dict)


class DeltaPhi(BaseModel):
    """Per-metric difference between pre- and post-intervention worlds."""

    metric_name: str
    pre_value: float
    post_value: float
    absolute_change: float
    relative_change_pct: float | None = Field(
        None,
        description="Percentage change; None when pre_value is zero",
    )


class SideEffects(BaseModel):
    """Costs and resource consumption induced by the intervention."""

    capital_usage_delta_pct: float = 0.0
    liquidity_consumption_delta_pct: float = 0.0
    implementation_cost_bps: float = 0.0


class CounterfactualReport(BaseModel):
    """Full comparison between the baseline and one intervention bundle."""

    scenario_id: str
    intervention_bundle: InterventionBundle | None = None
    single_intervention: Intervention | None = None
    deltas: list[DeltaPhi]
    side_effects: SideEffects
    mitigated_mechanism: str = Field(
        "",
        description="Primary feedback loop mitigated by this intervention",
    )
    is_beneficial: bool = Field(
        True,
        description="True when ES is reduced without excessive side-effects",
    )
    narrative: str = ""


# ---------------------------------------------------------------------------
# Evaluator
# ---------------------------------------------------------------------------

class CounterfactualEvaluator:
    """Evaluate supervisory interventions via counterfactual re-simulation.

    The evaluator guarantees that pre and post simulations share the same
    exogenous randomness (Ω_s) by forwarding a fixed ``random_seed`` to
    the simulation engine.

    Parameters
    ----------
    simulation_engine:
        Any object satisfying the :class:`SimulationEngine` protocol.
    random_seed:
        Base seed used for reproducibility.  Both baseline and
        post-intervention runs use the same seed.
    side_effect_threshold_pct:
        Maximum acceptable increase in capital or liquidity consumption
        (percentage points) before the intervention is flagged as
        non-beneficial.
    """

    def __init__(
        self,
        simulation_engine: SimulationEngine,
        random_seed: int = 42,
        side_effect_threshold_pct: float = 10.0,
    ) -> None:
        self._engine = simulation_engine
        self._seed = random_seed
        self._side_threshold = side_effect_threshold_pct

    # ----- Public API --------------------------------------------------------

    def evaluate(
        self,
        intervention: Intervention | InterventionBundle,
        scenario: dict[str, Any],
        baseline_state: SystemState,
    ) -> CounterfactualReport:
        """Run baseline vs. post-intervention and return a comparison report.

        Parameters
        ----------
        intervention:
            A single :class:`Intervention` or an :class:`InterventionBundle`.
        scenario:
            The scenario definition dict (forwarded to the engine).
        baseline_state:
            System state *before* any intervention is applied.
        """
        from .intervention import SupervisoryAgent

        pre = self._engine.run(scenario, baseline_state, random_seed=self._seed)

        post_state = baseline_state.model_copy(deep=True)
        if isinstance(intervention, InterventionBundle):
            for iv in intervention.interventions:
                post_state = SupervisoryAgent.apply_intervention(iv, post_state)
        else:
            post_state = SupervisoryAgent.apply_intervention(intervention, post_state)

        post = self._engine.run(scenario, post_state, random_seed=self._seed)

        deltas = self.compute_delta_phi(pre, post)
        side_effects = self._compute_side_effects(pre, post, intervention)

        es_delta = next(
            (d for d in deltas if d.metric_name == "systemic_es_99"), None
        )
        is_beneficial = (
            es_delta is not None
            and es_delta.absolute_change < 0
            and side_effects.capital_usage_delta_pct < self._side_threshold
            and side_effects.liquidity_consumption_delta_pct < self._side_threshold
        )

        mitigated = ""
        if isinstance(intervention, Intervention):
            mitigated = intervention.target_feedback_loop
        elif isinstance(intervention, InterventionBundle) and intervention.interventions:
            mitigated = intervention.interventions[0].target_feedback_loop

        return CounterfactualReport(
            scenario_id=scenario.get("scenario_id", "unknown"),
            intervention_bundle=(
                intervention if isinstance(intervention, InterventionBundle) else None
            ),
            single_intervention=(
                intervention if isinstance(intervention, Intervention) else None
            ),
            deltas=deltas,
            side_effects=side_effects,
            mitigated_mechanism=mitigated,
            is_beneficial=is_beneficial,
        )

    # ----- Delta-Φ computation -----------------------------------------------

    @staticmethod
    def compute_delta_phi(
        pre_metrics: SimulationResult,
        post_metrics: SimulationResult,
    ) -> list[DeltaPhi]:
        """Compute ΔΦ = Φ(post) − Φ(pre) for every tracked metric."""

        tracked_fields = [
            "aggregate_loss",
            "systemic_var_99",
            "systemic_es_99",
            "amplification_ratio",
            "num_defaults",
            "cascade_depth",
            "total_liquidity_shortfall",
            "total_forced_selling",
            "capital_usage_pct",
            "liquidity_consumption_pct",
        ]

        deltas: list[DeltaPhi] = []
        for field_name in tracked_fields:
            pre_val = float(getattr(pre_metrics, field_name))
            post_val = float(getattr(post_metrics, field_name))
            abs_change = post_val - pre_val

            rel_change: float | None = None
            if pre_val != 0.0:
                rel_change = (abs_change / abs(pre_val)) * 100.0

            deltas.append(
                DeltaPhi(
                    metric_name=field_name,
                    pre_value=pre_val,
                    post_value=post_val,
                    absolute_change=abs_change,
                    relative_change_pct=rel_change,
                )
            )

        all_extra_keys = set(pre_metrics.extra_metrics) | set(post_metrics.extra_metrics)
        for key in sorted(all_extra_keys):
            pre_val = pre_metrics.extra_metrics.get(key, 0.0)
            post_val = post_metrics.extra_metrics.get(key, 0.0)
            abs_change = post_val - pre_val
            rel_change = (abs_change / abs(pre_val)) * 100.0 if pre_val != 0.0 else None
            deltas.append(
                DeltaPhi(
                    metric_name=key,
                    pre_value=pre_val,
                    post_value=post_val,
                    absolute_change=abs_change,
                    relative_change_pct=rel_change,
                )
            )

        return deltas

    # ----- Report generation -------------------------------------------------

    @staticmethod
    def generate_comparison_report(
        reports: Sequence[CounterfactualReport],
    ) -> dict[str, Any]:
        """Aggregate multiple counterfactual reports into a summary table.

        Useful when comparing several candidate interventions side-by-side
        for a single scenario.
        """
        rows: list[dict[str, Any]] = []
        for r in reports:
            label = "bundle" if r.intervention_bundle else "single"
            if r.single_intervention:
                label = r.single_intervention.type.value

            es_delta = next(
                (d for d in r.deltas if d.metric_name == "systemic_es_99"), None
            )
            amp_delta = next(
                (d for d in r.deltas if d.metric_name == "amplification_ratio"), None
            )

            rows.append(
                {
                    "intervention": label,
                    "es_reduction_pct": (
                        es_delta.relative_change_pct if es_delta else None
                    ),
                    "amp_reduction_pct": (
                        amp_delta.relative_change_pct if amp_delta else None
                    ),
                    "capital_cost_pct": r.side_effects.capital_usage_delta_pct,
                    "liquidity_cost_pct": r.side_effects.liquidity_consumption_delta_pct,
                    "implementation_cost_bps": r.side_effects.implementation_cost_bps,
                    "is_beneficial": r.is_beneficial,
                    "mitigated_mechanism": r.mitigated_mechanism,
                }
            )

        return {
            "scenario_id": reports[0].scenario_id if reports else "unknown",
            "comparisons": rows,
            "recommended": next(
                (
                    r["intervention"]
                    for r in sorted(
                        rows,
                        key=lambda x: x.get("es_reduction_pct") or 0.0,
                    )
                    if r["is_beneficial"]
                ),
                None,
            ),
        }

    # ----- Internal helpers --------------------------------------------------

    @staticmethod
    def _compute_side_effects(
        pre: SimulationResult,
        post: SimulationResult,
        intervention: Intervention | InterventionBundle,
    ) -> SideEffects:
        cost_bps = 0.0
        if isinstance(intervention, Intervention):
            cost_bps = intervention.estimated_cost_bps
        elif isinstance(intervention, InterventionBundle):
            cost_bps = intervention.combined_cost_bps

        return SideEffects(
            capital_usage_delta_pct=post.capital_usage_pct - pre.capital_usage_pct,
            liquidity_consumption_delta_pct=(
                post.liquidity_consumption_pct - pre.liquidity_consumption_pct
            ),
            implementation_cost_bps=cost_bps,
        )
