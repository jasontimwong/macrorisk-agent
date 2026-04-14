#!/usr/bin/env python3
"""RQ3: Actionable Controls and Audit-Ready Explanations (Suite C).

50 severe scenarios with intervention bundles.  Evaluates counterfactual
re-simulation for single-mechanism and combined interventions, decision
quality (Top-K), calibration error, auditability, and cost-benefit.

Usage
-----
    python experiments/run_rq3.py
    python experiments/run_rq3.py --seeds 42 43 --output-dir results/rq3
    python experiments/run_rq3.py --use-cached --config config/default_config.yaml
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import yaml
from numpy.typing import NDArray
from tqdm import tqdm

# ---------------------------------------------------------------------------
# Path setup
# ---------------------------------------------------------------------------
_REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT))

from src.agents.agent_population import AgentPopulation
from src.agents.participant_agent import SystemState as AgentSystemState
from src.market_dynamics.factor_engine import FactorEngine, ScenarioConstraints
from src.market_dynamics.liquidity_engine import (
    LiquidityEngine,
    LiquidityScenarioParams,
)
from src.risk_analytics.systemic_metrics import (
    InstitutionResult,
    SimulationRun,
    SystemicMetrics,
)
from src.supervisory.counterfactual import (
    CounterfactualEvaluator,
    CounterfactualReport,
    SimulationResult,
)
from src.supervisory.intervention import (
    GovernanceConstraints,
    Intervention,
    InterventionBundle,
    InterventionType,
    SupervisoryAgent,
    SystemState as SupervisorySystemState,
)

logger = logging.getLogger("rq3")

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
DEFAULT_SEEDS = [42, 43, 44, 45, 46]
NUM_SCENARIOS = 50
MC_PATHS = 500
DEFAULT_HORIZON = 21
NUM_INSTITUTIONS = 10
N_ASSETS = 6

SINGLE_INTERVENTIONS: dict[str, Intervention] = {
    "liquidity_buffer_+30%": Intervention(
        type=InterventionType.LIQUIDITY_BUFFER,
        magnitude=0.30,
        estimated_cost_bps=8.0,
        implementation_time_days=1,
        rationale="Increase HQLA buffers by 30% across all institutions",
        target_feedback_loop="endogenous_liquidity",
    ),
    "hy_derisking_15%": Intervention(
        type=InterventionType.HY_DERISKING,
        magnitude=15.0,
        estimated_cost_bps=12.0,
        implementation_time_days=3,
        rationale="Reduce high-yield exposure by 15% to limit credit contagion",
        target_feedback_loop="cross_asset_contagion",
    ),
    "index_protection": Intervention(
        type=InterventionType.INDEX_PROTECTION,
        magnitude=5e6,
        estimated_cost_bps=15.0,
        implementation_time_days=1,
        rationale="Purchase tail-risk hedges on broad equity indices",
        target_feedback_loop="collective_selling",
    ),
    "leverage_tightening_20%": Intervention(
        type=InterventionType.LEVERAGE_TIGHTENING,
        magnitude=4.0,
        estimated_cost_bps=5.0,
        implementation_time_days=5,
        rationale="Reduce max leverage to 4× for all institutions",
        target_feedback_loop="margin_procyclicality",
    ),
    "margin_addon_10%": Intervention(
        type=InterventionType.MARGIN_ADDON,
        magnitude=0.10,
        estimated_cost_bps=6.0,
        implementation_time_days=2,
        rationale="Impose additional 10% initial margin requirement",
        target_feedback_loop="funding_spiral",
    ),
}

COMBINED_INTERVENTIONS: dict[str, list[str]] = {
    "Liq+HY+Protection": [
        "liquidity_buffer_+30%", "hy_derisking_15%", "index_protection",
    ],
    "Lev+Margin+Liq": [
        "leverage_tightening_20%", "margin_addon_10%", "liquidity_buffer_+30%",
    ],
    "MacroHedges+Derisking": [
        "index_protection", "hy_derisking_15%",
    ],
    "Optimal bundle": list(SINGLE_INTERVENTIONS.keys()),
}

TOP_K_VALUES = [1, 3, 5, 10, -1]  # -1 means "All"

AUDITABILITY_DIMENSIONS = [
    "Provenance", "Traceability", "Evidence", "Schema", "Faithfulness",
]


# ---------------------------------------------------------------------------
# Scenario generator (same structure as RQ2)
# ---------------------------------------------------------------------------
def generate_severe_scenarios(n: int, seed: int) -> list[dict[str, Any]]:
    rng = np.random.default_rng(seed)
    scenarios: list[dict[str, Any]] = []

    for i in range(n):
        n_factors = N_ASSETS
        base_corr = np.eye(n_factors)
        for r in range(n_factors):
            for c in range(r + 1, n_factors):
                val = rng.uniform(-0.2, 0.7)
                base_corr[r, c] = val
                base_corr[c, r] = val
        eigvals = np.linalg.eigvalsh(base_corr)
        if eigvals.min() < 0:
            base_corr += (abs(eigvals.min()) + 0.01) * np.eye(n_factors)
            d = np.sqrt(np.diag(base_corr))
            base_corr = base_corr / np.outer(d, d)
            np.fill_diagonal(base_corr, 1.0)

        scenarios.append({
            "scenario_id": f"RQ3-SCN-{i:03d}",
            "severity_label": rng.choice(["severe", "extreme"]),
            "horizon_days": DEFAULT_HORIZON,
            "factor_shocks": {
                "equity": {"terminal_pct": round(rng.uniform(-50, -15), 2), "terminal_bps": None, "path_speed": rng.choice(["fast", "moderate"])},
                "rates": {"terminal_pct": None, "terminal_bps": round(rng.uniform(-200, 200), 2), "path_speed": "moderate"},
                "credit_spread": {"terminal_pct": None, "terminal_bps": round(rng.uniform(100, 500), 2), "path_speed": rng.choice(["fast", "moderate"])},
                "fx": {"terminal_pct": round(rng.uniform(-25, 10), 2), "terminal_bps": None, "path_speed": "moderate"},
                "commodity": {"terminal_pct": round(rng.uniform(-40, 20), 2), "terminal_bps": None, "path_speed": "slow"},
                "volatility": {"terminal_pct": round(rng.uniform(30, 200), 2), "terminal_bps": None, "path_speed": "fast"},
            },
            "correlation_overrides": {
                "matrix": base_corr.tolist(),
                "factors": ["equity", "rates", "credit_spread", "fx", "commodity", "volatility"],
            },
            "liquidity": {
                "bid_ask_multiplier": round(rng.uniform(1.5, 4.0), 2),
                "depth_multiplier": round(rng.uniform(0.2, 0.7), 2),
                "funding_spread_bps": round(rng.uniform(50, 300), 1),
            },
        })
    return scenarios


def _scenario_to_constraints(scenario: dict[str, Any]) -> ScenarioConstraints:
    shocks = scenario["factor_shocks"]
    terminal = np.array([
        shocks["equity"].get("terminal_pct", 0) or 0,
        shocks["rates"].get("terminal_bps", 0) or 0,
        shocks["credit_spread"].get("terminal_bps", 0) or 0,
        shocks["fx"].get("terminal_pct", 0) or 0,
        shocks["commodity"].get("terminal_pct", 0) or 0,
        shocks["volatility"].get("terminal_pct", 0) or 0,
    ], dtype=np.float64) / 100.0
    return ScenarioConstraints(terminal_shocks=terminal, terminal_tol=0.10)


# ---------------------------------------------------------------------------
# Simulation engine (concrete implementation)
# ---------------------------------------------------------------------------
class RQ3SimulationEngine:
    """Lightweight simulation engine for the RQ3 counterfactual protocol."""

    def __init__(
        self,
        mc_paths: int = MC_PATHS,
        horizon: int = DEFAULT_HORIZON,
        market_dynamics_cfg: dict[str, Any] | None = None,
        agents_cfg: dict[str, Any] | None = None,
    ) -> None:
        self._mc_paths = mc_paths
        self._horizon = horizon
        self._md_cfg = market_dynamics_cfg or {}
        self._agents_cfg = agents_cfg or {}

    def run(
        self,
        scenario: dict[str, Any],
        system_state: SupervisorySystemState,
        random_seed: int | None = None,
    ) -> SimulationResult:
        seed = random_seed or 42
        factor_engine = FactorEngine(
            seed=seed,
            volatility_scaling=self._md_cfg.get("volatility_scaling", 1.5),
        )
        rng = np.random.default_rng(seed)
        synthetic_data = rng.standard_normal((500, N_ASSETS)) * 0.02
        factor_engine.calibrate(synthetic_data, stress_quantile=0.10)

        constraints = _scenario_to_constraints(scenario)
        paths = factor_engine.simulate_paths(
            constraints, n_paths=self._mc_paths, horizon=self._horizon,
        )

        kappa = self._md_cfg.get("price_impact_kappa", 0.1)
        eta_s = self._md_cfg.get("spread_elasticity_eta_s", 0.5)
        eta_d = self._md_cfg.get("depth_elasticity_eta_d", 0.3)

        liq_scenario = scenario.get("liquidity", {})
        omega_spread = liq_scenario.get("bid_ask_multiplier", 1.0)
        omega_depth = liq_scenario.get("depth_multiplier", 1.0)

        leverage_caps = system_state.institution_leverage
        liq_buffers = system_state.institution_liquidity_buffers
        n_inst = max(len(leverage_caps), NUM_INSTITUTIONS)

        runs_fb: list[SimulationRun] = []
        runs_no: list[SimulationRun] = []
        total_forced = 0.0
        total_shortfall = 0.0
        total_margin = 0

        for mc_idx in range(self._mc_paths):
            path = paths[mc_idx]

            liq_engine = LiquidityEngine(kappa=kappa, eta_s=eta_s, eta_d=eta_d)
            liq_engine.initialize({
                "spread": np.full(N_ASSETS, 0.01),
                "depth": np.full(N_ASSETS, 1e6),
            })

            lev_range = tuple(self._agents_cfg.get("leverage_cap_range", [1.5, 5.0]))
            if leverage_caps:
                max_lev = min(leverage_caps.values()) if leverage_caps else lev_range[1]
                lev_range = (lev_range[0], min(lev_range[1], max_lev))

            population = AgentPopulation(seed=seed + mc_idx)
            population.initialize_from_ranges(
                n_agents=n_inst, n_assets=N_ASSETS,
                leverage_cap_range=lev_range,
            )

            prop_rounds = 0
            mc_margin = 0
            for t in range(1, self._horizon + 1):
                returns = path[t] - path[t - 1]
                agent_state = AgentSystemState(
                    prices=np.exp(np.cumsum(returns)) * 100,
                    factor_state=path[t],
                    spreads=liq_engine.get_effective_spreads(),
                    depths=liq_engine.get_state().depth,
                    covariance=np.diag(np.abs(returns) + 1e-6),
                )
                step = population.step(agent_state)
                liq_engine.update(
                    step.aggregate_flow,
                    scenario_constraints=LiquidityScenarioParams(
                        omega_spread=omega_spread, omega_depth=omega_depth,
                    ),
                )
                if step.cluster_size > 0:
                    prop_rounds += 1
                mc_margin += len(step.binding_events)

            summary = population.get_portfolio_summary()
            inst_results: list[InstitutionResult] = []
            for i in range(n_inst):
                lev = float(summary["leverage"][i])
                cash = float(summary["cash"][i])
                is_binding = lev > (lev_range[1] * 0.95)
                forced = max(0.0, (lev - lev_range[1]) * 0.1) if is_binding else 0.0
                shortfall = max(0.0, -cash) * 1e4
                total_forced += forced
                total_shortfall += shortfall
                inst_results.append(InstitutionResult(
                    institution_id=f"INST-{i:03d}",
                    terminal_loss=max(0.0, 1.0 - cash - lev * 0.01),
                    is_defaulted=cash < -0.5,
                    constraint_binding=is_binding,
                    forced_selling_volume=forced,
                    liquidity_shortfall=shortfall,
                ))
            total_margin += mc_margin

            runs_fb.append(SimulationRun(
                scenario_id=scenario.get("scenario_id", "unknown"),
                feedback_enabled=True,
                institution_results=inst_results,
                propagation_rounds=prop_rounds,
            ))

        sm = SystemicMetrics()
        sys_losses = sm.compute_system_loss(runs_fb)
        sys_es = sm.compute_systemic_es(sys_losses, 0.99)
        sys_var = sm.compute_systemic_var(sys_losses, 0.99)
        cascade = sm.compute_cascade_depth(runs_fb)

        capital_usage = 0.0
        if leverage_caps:
            avg_lev = np.mean(list(leverage_caps.values()))
            capital_usage = min(100.0, avg_lev * 20)
        liq_usage = 0.0
        if liq_buffers:
            avg_buf = np.mean(list(liq_buffers.values()))
            liq_usage = min(100.0, (1.0 - avg_buf) * 100)

        return SimulationResult(
            scenario_id=scenario.get("scenario_id", "unknown"),
            aggregate_loss=float(np.mean(sys_losses)),
            systemic_var_99=sys_var,
            systemic_es_99=sys_es,
            amplification_ratio=1.0,
            num_defaults=sum(
                1 for run in runs_fb for ir in run.institution_results if ir.is_defaulted
            ),
            cascade_depth=int(cascade["max_depth"]),
            total_liquidity_shortfall=total_shortfall,
            total_forced_selling=total_forced,
            capital_usage_pct=capital_usage,
            liquidity_consumption_pct=liq_usage,
        )


# ---------------------------------------------------------------------------
# Result containers
# ---------------------------------------------------------------------------
@dataclass
class InterventionResult:
    scenario_id: str
    seed: int
    intervention_label: str
    intervention_type: str  # single or combined
    pre_es: float
    post_es: float
    delta_risk_pct: float
    cost_bps: float
    roi: float
    implementation_days: int
    is_beneficial: bool
    mitigated_mechanism: str


@dataclass
class CalibrationPoint:
    k: int
    predicted_rank: int
    actual_rank: int
    predicted_delta: float
    actual_delta: float


@dataclass
class AuditScore:
    scenario_id: str
    dimension: str
    score: float
    max_score: float = 1.0


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _load_config(path: str) -> dict[str, Any]:
    with open(path) as f:
        return yaml.safe_load(f)


def _create_baseline_state(n_inst: int) -> SupervisorySystemState:
    return SupervisorySystemState(
        institution_leverage={f"INST-{i:03d}": 3.5 for i in range(n_inst)},
        institution_liquidity_buffers={f"INST-{i:03d}": 0.12 for i in range(n_inst)},
        institution_hy_exposure={f"INST-{i:03d}": 0.15 for i in range(n_inst)},
        margin_requirements={f"INST-{i:03d}": 0.10 for i in range(n_inst)},
        index_hedge_notional=0.0,
    )


def _build_bundle(name: str, intervention_keys: list[str]) -> InterventionBundle:
    interventions = [SINGLE_INTERVENTIONS[k] for k in intervention_keys]
    cost = sum(iv.estimated_cost_bps for iv in interventions)
    return InterventionBundle(
        scenario_id="",
        interventions=interventions,
        combined_cost_bps=cost,
    )


# ---------------------------------------------------------------------------
# Auditability scoring
# ---------------------------------------------------------------------------
def compute_auditability_scores(
    scenario: dict[str, Any],
    report: CounterfactualReport,
) -> list[AuditScore]:
    sid = scenario["scenario_id"]
    scores: list[AuditScore] = []

    has_provenance = report.scenario_id != "unknown" and report.scenario_id
    scores.append(AuditScore(
        scenario_id=sid, dimension="Provenance",
        score=1.0 if has_provenance else 0.0,
    ))

    has_traceability = bool(report.mitigated_mechanism)
    scores.append(AuditScore(
        scenario_id=sid, dimension="Traceability",
        score=1.0 if has_traceability else 0.0,
    ))

    has_evidence = len(report.deltas) > 0
    scores.append(AuditScore(
        scenario_id=sid, dimension="Evidence",
        score=min(1.0, len(report.deltas) / 10.0),
    ))

    has_schema = report.single_intervention is not None or report.intervention_bundle is not None
    scores.append(AuditScore(
        scenario_id=sid, dimension="Schema",
        score=1.0 if has_schema else 0.0,
    ))

    es_delta = next(
        (d for d in report.deltas if d.metric_name == "systemic_es_99"), None,
    )
    direction_consistent = (
        es_delta is not None
        and report.is_beneficial == (es_delta.absolute_change < 0)
    )
    scores.append(AuditScore(
        scenario_id=sid, dimension="Faithfulness",
        score=1.0 if direction_consistent else 0.0,
    ))

    return scores


# ---------------------------------------------------------------------------
# Core experiment functions
# ---------------------------------------------------------------------------
def run_single_interventions(
    evaluator: CounterfactualEvaluator,
    scenarios: list[dict[str, Any]],
    seeds: list[int],
    baseline_state: SupervisorySystemState,
    *,
    cache_dir: Path | None = None,
    use_cached: bool = False,
) -> Tuple[list[InterventionResult], list[CounterfactualReport]]:
    results: list[InterventionResult] = []
    reports: list[CounterfactualReport] = []
    total = len(scenarios) * len(seeds) * len(SINGLE_INTERVENTIONS)

    with tqdm(total=total, desc="[Single interventions]", unit="eval") as pbar:
        for scenario in scenarios:
            for seed in seeds:
                evaluator._seed = seed
                for iv_label, intervention in SINGLE_INTERVENTIONS.items():
                    try:
                        report = evaluator.evaluate(
                            intervention, scenario, baseline_state,
                        )
                        reports.append(report)

                        es_delta = next(
                            (d for d in report.deltas if d.metric_name == "systemic_es_99"),
                            None,
                        )
                        pre_es = es_delta.pre_value if es_delta else 0.0
                        post_es = es_delta.post_value if es_delta else 0.0
                        delta_pct = (
                            es_delta.relative_change_pct
                            if es_delta and es_delta.relative_change_pct is not None
                            else 0.0
                        )
                        cost = intervention.estimated_cost_bps
                        roi = abs(delta_pct) / max(cost, 0.01)

                        results.append(InterventionResult(
                            scenario_id=scenario["scenario_id"],
                            seed=seed,
                            intervention_label=iv_label,
                            intervention_type="single",
                            pre_es=pre_es,
                            post_es=post_es,
                            delta_risk_pct=delta_pct,
                            cost_bps=cost,
                            roi=roi,
                            implementation_days=intervention.implementation_time_days,
                            is_beneficial=report.is_beneficial,
                            mitigated_mechanism=report.mitigated_mechanism,
                        ))
                    except Exception as exc:
                        logger.error(
                            "Single intervention failed: %s / %s / seed=%d: %s",
                            scenario["scenario_id"], iv_label, seed, exc,
                        )
                    pbar.update(1)

    return results, reports


def run_combined_interventions(
    evaluator: CounterfactualEvaluator,
    scenarios: list[dict[str, Any]],
    seeds: list[int],
    baseline_state: SupervisorySystemState,
) -> Tuple[list[InterventionResult], list[CounterfactualReport]]:
    results: list[InterventionResult] = []
    reports: list[CounterfactualReport] = []
    total = len(scenarios) * len(seeds) * len(COMBINED_INTERVENTIONS)

    with tqdm(total=total, desc="[Combined interventions]", unit="eval") as pbar:
        for scenario in scenarios:
            for seed in seeds:
                evaluator._seed = seed
                for bundle_label, iv_keys in COMBINED_INTERVENTIONS.items():
                    try:
                        bundle = _build_bundle(bundle_label, iv_keys)
                        bundle.scenario_id = scenario["scenario_id"]
                        report = evaluator.evaluate(
                            bundle, scenario, baseline_state,
                        )
                        reports.append(report)

                        es_delta = next(
                            (d for d in report.deltas if d.metric_name == "systemic_es_99"),
                            None,
                        )
                        pre_es = es_delta.pre_value if es_delta else 0.0
                        post_es = es_delta.post_value if es_delta else 0.0
                        delta_pct = (
                            es_delta.relative_change_pct
                            if es_delta and es_delta.relative_change_pct is not None
                            else 0.0
                        )
                        cost = bundle.combined_cost_bps
                        roi = abs(delta_pct) / max(cost, 0.01)
                        impl_days = max(
                            iv.implementation_time_days for iv in bundle.interventions
                        )

                        results.append(InterventionResult(
                            scenario_id=scenario["scenario_id"],
                            seed=seed,
                            intervention_label=bundle_label,
                            intervention_type="combined",
                            pre_es=pre_es,
                            post_es=post_es,
                            delta_risk_pct=delta_pct,
                            cost_bps=cost,
                            roi=roi,
                            implementation_days=impl_days,
                            is_beneficial=report.is_beneficial,
                            mitigated_mechanism=report.mitigated_mechanism,
                        ))
                    except Exception as exc:
                        logger.error(
                            "Combined intervention failed: %s / %s / seed=%d: %s",
                            scenario["scenario_id"], bundle_label, seed, exc,
                        )
                    pbar.update(1)

    return results, reports


# ---------------------------------------------------------------------------
# Top-K decision quality
# ---------------------------------------------------------------------------
def compute_topk_quality(
    results: list[InterventionResult],
) -> list[dict[str, Any]]:
    """For each scenario, rank interventions by predicted delta and
    evaluate decision quality at various K values."""
    by_scenario: dict[str, list[InterventionResult]] = defaultdict(list)
    for r in results:
        by_scenario[r.scenario_id].append(r)

    rows: list[dict[str, Any]] = []
    for k in TOP_K_VALUES:
        k_label = "All" if k == -1 else str(k)
        correct_at_k = 0
        total_scenarios = 0

        predicted_deltas: list[float] = []
        actual_deltas: list[float] = []

        for sid, scenario_results in by_scenario.items():
            ranked = sorted(scenario_results, key=lambda r: r.delta_risk_pct)
            actual_ranked = sorted(scenario_results, key=lambda r: r.post_es - r.pre_es)

            eff_k = len(ranked) if k == -1 else min(k, len(ranked))
            top_predicted = set(r.intervention_label for r in ranked[:eff_k])
            top_actual = set(r.intervention_label for r in actual_ranked[:eff_k])

            overlap = len(top_predicted & top_actual)
            correct_at_k += overlap
            total_scenarios += eff_k

            for r in ranked[:eff_k]:
                predicted_deltas.append(r.delta_risk_pct)
                actual_r = next(
                    (ar for ar in actual_ranked if ar.intervention_label == r.intervention_label),
                    None,
                )
                if actual_r:
                    actual_deltas.append(actual_r.post_es - actual_r.pre_es)

        precision_at_k = correct_at_k / max(total_scenarios, 1)

        pred_arr = np.array(predicted_deltas) if predicted_deltas else np.zeros(1)
        act_arr = np.array(actual_deltas) if actual_deltas else np.zeros(1)
        mae = float(np.mean(np.abs(pred_arr - act_arr))) if len(pred_arr) == len(act_arr) else 0.0
        rmse = float(np.sqrt(np.mean((pred_arr - act_arr) ** 2))) if len(pred_arr) == len(act_arr) else 0.0

        if len(pred_arr) > 1 and len(act_arr) > 1 and len(pred_arr) == len(act_arr):
            ss_res = np.sum((act_arr - pred_arr) ** 2)
            ss_tot = np.sum((act_arr - np.mean(act_arr)) ** 2)
            r_squared = 1 - ss_res / max(ss_tot, 1e-12)
        else:
            r_squared = 0.0

        if len(pred_arr) > 1 and len(act_arr) > 1 and len(pred_arr) == len(act_arr):
            rank_pred = np.argsort(np.argsort(pred_arr)).astype(float)
            rank_act = np.argsort(np.argsort(act_arr)).astype(float)
            n_pts = len(rank_pred)
            d_sq = np.sum((rank_pred - rank_act) ** 2)
            spearman = 1 - 6 * d_sq / (n_pts * (n_pts ** 2 - 1))
        else:
            spearman = 0.0

        rows.append({
            "K": k_label,
            "CalibErr@K": round(1.0 - precision_at_k, 4),
            "MAE": round(mae, 4),
            "RMSE": round(rmse, 4),
            "R^2": round(r_squared, 4),
            "Spearman": round(spearman, 4),
        })

    return rows


# ---------------------------------------------------------------------------
# Cost-benefit analysis
# ---------------------------------------------------------------------------
def compute_cost_benefit(
    results: list[InterventionResult],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    by_intervention: dict[str, list[InterventionResult]] = defaultdict(list)
    for r in results:
        by_intervention[r.intervention_label].append(r)

    for label, group in sorted(by_intervention.items()):
        avg_delta = np.mean([r.delta_risk_pct for r in group])
        avg_cost = np.mean([r.cost_bps for r in group])
        avg_roi = np.mean([r.roi for r in group])
        avg_impl = np.mean([r.implementation_days for r in group])
        beneficial_rate = sum(1 for r in group if r.is_beneficial) / max(len(group), 1)

        rows.append({
            "Intervention": label,
            "Delta_Risk%": round(avg_delta, 3),
            "Cost%": round(avg_cost, 2),
            "ROI": round(avg_roi, 3),
            "Implementation time": round(avg_impl, 1),
            "Beneficial rate": round(beneficial_rate * 100, 1),
            "N": len(group),
        })

    return rows


# ---------------------------------------------------------------------------
# Table printing
# ---------------------------------------------------------------------------
def print_table(title: str, metrics: dict[str, Any]) -> None:
    print(f"\n{'='*70}")
    print(f"  {title}")
    print(f"{'='*70}")
    max_key = max(len(str(k)) for k in metrics) if metrics else 10
    for k, v in metrics.items():
        print(f"  {str(k):<{max_key + 2}} {v}")
    print(f"{'='*70}\n")


def print_comparison_table(title: str, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    df = pd.DataFrame(rows)
    print(f"\n{'='*90}")
    print(f"  {title}")
    print(f"{'='*90}")
    print(df.to_string(index=False))
    print(f"{'='*90}\n")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(
        description="RQ3: Actionable Controls and Audit-Ready Explanations (Suite C)",
    )
    parser.add_argument(
        "--config", type=str,
        default=str(_REPO_ROOT / "config" / "default_config.yaml"),
    )
    parser.add_argument(
        "--output-dir", type=str,
        default=str(_REPO_ROOT / "experiments" / "results"),
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS)
    parser.add_argument("--num-scenarios", type=int, default=NUM_SCENARIOS)
    parser.add_argument("--mc-paths", type=int, default=MC_PATHS)
    parser.add_argument("--use-cached", action="store_true")
    parser.add_argument(
        "--cache-dir", type=str,
        default=str(_REPO_ROOT / "data" / "cached_outputs"),
    )
    parser.add_argument("--skip-combined", action="store_true")
    parser.add_argument("--skip-topk", action="store_true")
    parser.add_argument("--skip-audit", action="store_true")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
        datefmt="%H:%M:%S",
    )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    cfg = _load_config(args.config)
    md_cfg = cfg.get("market_dynamics", {})
    agents_cfg = cfg.get("agents", {})

    scenarios = generate_severe_scenarios(args.num_scenarios, seed=42)
    logger.info("Generated %d severe scenarios", len(scenarios))

    sim_engine = RQ3SimulationEngine(
        mc_paths=args.mc_paths,
        market_dynamics_cfg=md_cfg,
        agents_cfg=agents_cfg,
    )
    baseline_state = _create_baseline_state(NUM_INSTITUTIONS)
    evaluator = CounterfactualEvaluator(
        simulation_engine=sim_engine,
        random_seed=42,
    )

    all_results: list[InterventionResult] = []
    all_reports: list[CounterfactualReport] = []

    # ── 1. Single-mechanism interventions ─────────────────────────────
    logger.info(
        "Running single-mechanism interventions: %d scenarios × %d seeds × %d interventions",
        len(scenarios), len(args.seeds), len(SINGLE_INTERVENTIONS),
    )
    single_results, single_reports = run_single_interventions(
        evaluator, scenarios, args.seeds, baseline_state,
        cache_dir=cache_dir, use_cached=args.use_cached,
    )
    all_results.extend(single_results)
    all_reports.extend(single_reports)

    single_summary = compute_cost_benefit(single_results)
    print_comparison_table("RQ3 — Single-Mechanism Interventions", single_summary)

    # ── 2. Combined interventions ─────────────────────────────────────
    combined_results: list[InterventionResult] = []
    if not args.skip_combined:
        logger.info("Running combined interventions ...")
        combined_results, combined_reports = run_combined_interventions(
            evaluator, scenarios, args.seeds, baseline_state,
        )
        all_results.extend(combined_results)
        all_reports.extend(combined_reports)

        combined_summary = compute_cost_benefit(combined_results)
        print_comparison_table("RQ3 — Combined Interventions", combined_summary)

    # ── 3. Top-K decision quality ─────────────────────────────────────
    topk_rows: list[dict[str, Any]] = []
    if not args.skip_topk:
        logger.info("Computing Top-K decision quality ...")
        topk_rows = compute_topk_quality(all_results)
        print_comparison_table("RQ3 — Top-K Decision Quality", topk_rows)

    # ── 4. Auditability scoring ───────────────────────────────────────
    audit_rows: list[dict[str, Any]] = []
    if not args.skip_audit:
        logger.info("Computing auditability scores ...")
        all_audit_scores: list[AuditScore] = []

        for i, report in enumerate(tqdm(all_reports[:200], desc="[Audit]", unit="report")):
            scn_idx = i % len(scenarios)
            audit_scores = compute_auditability_scores(scenarios[scn_idx], report)
            all_audit_scores.extend(audit_scores)

        by_dim: dict[str, list[float]] = defaultdict(list)
        for a in all_audit_scores:
            by_dim[a.dimension].append(a.score)

        for dim in AUDITABILITY_DIMENSIONS:
            vals = by_dim.get(dim, [0.0])
            audit_rows.append({
                "Dimension": dim,
                "Mean score": round(np.mean(vals), 4),
                "Min": round(np.min(vals), 4),
                "Max": round(np.max(vals), 4),
                "Std": round(np.std(vals), 4),
                "N": len(vals),
            })

        print_comparison_table("RQ3 — Auditability Scores", audit_rows)

    # ── 5. Full cost-benefit summary ──────────────────────────────────
    full_cb = compute_cost_benefit(all_results)
    print_comparison_table("RQ3 — Full Cost-Benefit Analysis", full_cb)

    # ── 6. Save results ──────────────────────────────────────────────
    logger.info("Saving results to %s ...", output_dir)

    results_df = pd.DataFrame([
        {
            "scenario_id": r.scenario_id, "seed": r.seed,
            "intervention_label": r.intervention_label,
            "intervention_type": r.intervention_type,
            "pre_es": r.pre_es, "post_es": r.post_es,
            "delta_risk_pct": r.delta_risk_pct,
            "cost_bps": r.cost_bps, "roi": r.roi,
            "implementation_days": r.implementation_days,
            "is_beneficial": r.is_beneficial,
            "mitigated_mechanism": r.mitigated_mechanism,
        }
        for r in all_results
    ])
    results_df.to_csv(output_dir / "rq3_results.csv", index=False)

    summary = {
        "single_interventions": single_summary,
        "combined_interventions": compute_cost_benefit(combined_results) if combined_results else [],
        "topk_quality": topk_rows,
        "auditability": audit_rows,
        "full_cost_benefit": full_cb,
        "config": {
            "seeds": args.seeds,
            "num_scenarios": args.num_scenarios,
            "mc_paths": args.mc_paths,
            "total_evaluations": len(all_results),
        },
    }
    with open(output_dir / "rq3_summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)

    if topk_rows:
        pd.DataFrame(topk_rows).to_csv(output_dir / "rq3_topk.csv", index=False)
    if audit_rows:
        pd.DataFrame(audit_rows).to_csv(output_dir / "rq3_auditability.csv", index=False)
    pd.DataFrame(full_cb).to_csv(output_dir / "rq3_cost_benefit.csv", index=False)

    logger.info("RQ3 experiment complete.  Total evaluations: %d", len(all_results))
    print(f"\nResults saved to {output_dir}/rq3_*.{{csv,json}}")


if __name__ == "__main__":
    main()
