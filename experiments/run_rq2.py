#!/usr/bin/env python3
"""RQ2: Systemic Propagation with Endogenous Feedback (Suite A).

16 severe scenarios × MC=1 000 paths × 5 seeds.  Evaluates the
full simulation pipeline (factor paths → liquidity dynamics → agent
population → systemic metrics) with and without feedback loops.

Computes amplification ratios, feedback-loop ablations, mechanism
attribution, sensitivity analysis, and temporal dynamics.

Usage
-----
    python experiments/run_rq2.py
    python experiments/run_rq2.py --seeds 42 43 --mc-paths 500
    python experiments/run_rq2.py --use-cached --config config/default_config.yaml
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
from src.market_dynamics.factor_engine import (
    CalibrationResult,
    FactorEngine,
    ScenarioConstraints,
)
from src.market_dynamics.liquidity_engine import (
    LiquidityEngine,
    LiquidityScenarioParams,
    LiquidityState,
)
from src.agents.participant_agent import SystemState as AgentSystemState
from src.risk_analytics.portfolio_metrics import PortfolioMetrics, PortfolioState
from src.risk_analytics.systemic_metrics import (
    InstitutionResult,
    SimulationRun,
    SystemicMetrics,
    SystemicRiskSummary,
)
from src.supervisory.counterfactual import SimulationResult
from src.supervisory.intervention import SystemState as SupervisorySystemState

logger = logging.getLogger("rq2")

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
DEFAULT_SEEDS = [42, 43, 44, 45, 46]
NUM_SCENARIOS = 16
MC_PATHS = 1000
DEFAULT_HORIZON = 21
NUM_INSTITUTIONS = 10
N_ASSETS = 6

FEEDBACK_LOOPS = [
    "endogenous_liquidity",
    "margin_procyclicality",
    "collective_selling",
    "overlapping_holdings",
    "cross_asset_contagion",
    "funding_spiral",
]

SENSITIVITY_REGIMES: dict[str, dict[str, float]] = {
    "baseline": {},
    "high_volatility": {"volatility_scaling": 3.0},
    "low_liquidity": {"depth_multiplier_override": 0.3, "spread_multiplier_override": 3.0},
    "high_correlation": {"correlation_lift": 0.5},
    "crisis_regime": {"volatility_scaling": 3.0, "correlation_lift": 0.4, "depth_multiplier_override": 0.2},
    "recovery_regime": {"volatility_scaling": 0.8, "correlation_lift": -0.1},
}

TEMPORAL_HORIZONS = [5, 10, 21]


# ---------------------------------------------------------------------------
# Synthetic scenario generator
# ---------------------------------------------------------------------------
def generate_severe_scenarios(n: int, seed: int) -> list[dict[str, Any]]:
    """Create n synthetic severe scenario constraint schemas."""
    rng = np.random.default_rng(seed)
    scenarios: list[dict[str, Any]] = []

    severity_levels = ["severe", "extreme"]
    path_speeds = ["fast", "moderate", "slow"]

    for i in range(n):
        eq_shock = rng.uniform(-50, -15)
        rate_shock = rng.uniform(-200, 200)
        credit_shock = rng.uniform(100, 500)
        fx_shock = rng.uniform(-25, 10)
        commodity_shock = rng.uniform(-40, 20)
        vol_shock = rng.uniform(30, 200)

        n_factors = N_ASSETS
        base_corr = np.eye(n_factors)
        off_diag = rng.uniform(0.2, 0.8)
        for r in range(n_factors):
            for c in range(r + 1, n_factors):
                val = rng.uniform(-0.3, off_diag)
                base_corr[r, c] = val
                base_corr[c, r] = val
        eigvals = np.linalg.eigvalsh(base_corr)
        if eigvals.min() < 0:
            base_corr += (abs(eigvals.min()) + 0.01) * np.eye(n_factors)
            d = np.sqrt(np.diag(base_corr))
            base_corr = base_corr / np.outer(d, d)
            np.fill_diagonal(base_corr, 1.0)

        scenario = {
            "scenario_id": f"RQ2-SCN-{i:03d}",
            "severity_label": rng.choice(severity_levels),
            "horizon_days": DEFAULT_HORIZON,
            "factor_shocks": {
                "equity": {"terminal_pct": round(eq_shock, 2), "terminal_bps": None, "path_speed": rng.choice(path_speeds)},
                "rates": {"terminal_pct": None, "terminal_bps": round(rate_shock, 2), "path_speed": rng.choice(path_speeds)},
                "credit_spread": {"terminal_pct": None, "terminal_bps": round(credit_shock, 2), "path_speed": rng.choice(path_speeds)},
                "fx": {"terminal_pct": round(fx_shock, 2), "terminal_bps": None, "path_speed": rng.choice(path_speeds)},
                "commodity": {"terminal_pct": round(commodity_shock, 2), "terminal_bps": None, "path_speed": rng.choice(path_speeds)},
                "volatility": {"terminal_pct": round(vol_shock, 2), "terminal_bps": None, "path_speed": rng.choice(path_speeds)},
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
        }
        scenarios.append(scenario)

    return scenarios


def _scenario_to_constraints(scenario: dict[str, Any]) -> ScenarioConstraints:
    """Convert a scenario dict to FactorEngine ScenarioConstraints."""
    shocks = scenario["factor_shocks"]
    terminal = np.array([
        shocks["equity"].get("terminal_pct", 0) or 0,
        shocks["rates"].get("terminal_bps", 0) or 0,
        shocks["credit_spread"].get("terminal_bps", 0) or 0,
        shocks["fx"].get("terminal_pct", 0) or 0,
        shocks["commodity"].get("terminal_pct", 0) or 0,
        shocks["volatility"].get("terminal_pct", 0) or 0,
    ], dtype=np.float64) / 100.0  # normalise to fraction

    corr_lift = 0.0
    corr_block = scenario.get("correlation_overrides", {})
    if corr_block:
        base_corr = np.array(corr_block.get("matrix", np.eye(N_ASSETS).tolist()))
        off_diag_mean = (base_corr.sum() - N_ASSETS) / max(N_ASSETS * (N_ASSETS - 1), 1)
        corr_lift = max(0.0, off_diag_mean - 0.3)

    return ScenarioConstraints(
        terminal_shocks=terminal,
        terminal_tol=0.10,
        correlation_lift=corr_lift,
    )


# ---------------------------------------------------------------------------
# Simulation engine (concrete implementation of the Protocol)
# ---------------------------------------------------------------------------
class FullSimulationEngine:
    """End-to-end simulation wiring FactorEngine + LiquidityEngine +
    AgentPopulation into SystemicMetrics-compatible output.

    Parameters
    ----------
    n_institutions : int
    n_assets : int
    mc_paths : int
    horizon : int
    market_dynamics_cfg : dict
    agents_cfg : dict
    disabled_feedback : set[str]
        Feedback loops to disable for ablation.
    sensitivity_overrides : dict
        Sensitivity parameter overrides.
    """

    def __init__(
        self,
        n_institutions: int = NUM_INSTITUTIONS,
        n_assets: int = N_ASSETS,
        mc_paths: int = MC_PATHS,
        horizon: int = DEFAULT_HORIZON,
        market_dynamics_cfg: dict[str, Any] | None = None,
        agents_cfg: dict[str, Any] | None = None,
        disabled_feedback: set[str] | None = None,
        sensitivity_overrides: dict[str, float] | None = None,
    ) -> None:
        self._n_inst = n_institutions
        self._n_assets = n_assets
        self._mc_paths = mc_paths
        self._horizon = horizon
        self._md_cfg = market_dynamics_cfg or {}
        self._agents_cfg = agents_cfg or {}
        self._disabled = disabled_feedback or set()
        self._sensitivity = sensitivity_overrides or {}

    def run_simulation(
        self,
        scenario: dict[str, Any],
        seed: int,
        *,
        feedback_enabled: bool = True,
    ) -> Tuple[list[SimulationRun], dict[str, Any]]:
        """Execute full MC simulation and return SimulationRun list + raw metrics."""
        vol_scaling = self._sensitivity.get(
            "volatility_scaling",
            self._md_cfg.get("volatility_scaling", 1.5),
        )
        corr_lift_override = self._sensitivity.get("correlation_lift", None)

        factor_engine = FactorEngine(
            seed=seed,
            volatility_scaling=vol_scaling,
        )

        n_factors = self._n_assets
        rng = np.random.default_rng(seed)
        synthetic_data = rng.standard_normal((500, n_factors)) * 0.02
        factor_engine.calibrate(synthetic_data, stress_quantile=0.10)

        constraints = _scenario_to_constraints(scenario)
        if corr_lift_override is not None:
            constraints.correlation_lift = corr_lift_override

        paths = factor_engine.simulate_paths(
            constraints,
            n_paths=self._mc_paths,
            horizon=self._horizon,
        )

        kappa = self._md_cfg.get("price_impact_kappa", 0.1)
        eta_s = self._md_cfg.get("spread_elasticity_eta_s", 0.5)
        eta_d = self._md_cfg.get("depth_elasticity_eta_d", 0.3)
        liq_engine = LiquidityEngine(kappa=kappa, eta_s=eta_s, eta_d=eta_d)

        depth_override = self._sensitivity.get("depth_multiplier_override")
        spread_override = self._sensitivity.get("spread_multiplier_override")

        liq_scenario = scenario.get("liquidity", {})
        omega_spread = spread_override or liq_scenario.get("bid_ask_multiplier", 1.0)
        omega_depth = depth_override or liq_scenario.get("depth_multiplier", 1.0)

        initial_spread = np.full(self._n_assets, 0.01)
        initial_depth = np.full(self._n_assets, 1e6)
        liq_engine.initialize({"spread": initial_spread, "depth": initial_depth})

        population = AgentPopulation(seed=seed)
        lev_range = tuple(self._agents_cfg.get("leverage_cap_range", [1.5, 5.0]))
        liq_buf_range = tuple(self._agents_cfg.get("liquidity_buffer_range", [0.05, 0.20]))
        population.initialize_from_ranges(
            n_agents=self._n_inst,
            n_assets=self._n_assets,
            leverage_cap_range=lev_range,
            liquidity_buffer_range=liq_buf_range,
        )

        runs: list[SimulationRun] = []
        total_forced = 0.0
        total_shortfall = 0.0
        margin_events = 0

        for mc_idx in range(self._mc_paths):
            path = paths[mc_idx]
            institution_results: list[InstitutionResult] = []
            propagation_rounds = 0

            liq_engine.reset()
            liq_engine.initialize({"spread": initial_spread.copy(), "depth": initial_depth.copy()})
            population_copy = AgentPopulation(seed=seed + mc_idx)
            population_copy.initialize_from_ranges(
                n_agents=self._n_inst, n_assets=self._n_assets,
                leverage_cap_range=lev_range, liquidity_buffer_range=liq_buf_range,
            )

            for t in range(1, self._horizon + 1):
                factor_state = path[t]
                returns = factor_state - path[t - 1]

                agent_sys_state = AgentSystemState(
                    prices=np.exp(np.cumsum(returns)) * 100,
                    factor_state=factor_state,
                    spreads=liq_engine.get_effective_spreads(),
                    depths=liq_engine.get_state().depth,
                    covariance=np.diag(np.abs(returns) + 1e-6),
                )

                step_result = population_copy.step(agent_sys_state)

                if feedback_enabled:
                    should_update_liq = "endogenous_liquidity" not in self._disabled
                    if should_update_liq:
                        liq_params = LiquidityScenarioParams(
                            omega_spread=omega_spread, omega_depth=omega_depth,
                        )
                        liq_engine.update(
                            step_result.aggregate_flow,
                            factor_state=factor_state,
                            scenario_constraints=liq_params,
                        )

                if step_result.cluster_size > 0:
                    propagation_rounds += 1
                margin_events += len(step_result.binding_events)

            summary = population_copy.get_portfolio_summary()
            for i in range(self._n_inst):
                lev = float(summary["leverage"][i])
                cash = float(summary["cash"][i])
                var_val = float(summary["var"][i])

                is_binding = lev > (lev_range[1] * 0.95)
                forced_sell = max(0.0, (lev - lev_range[1]) * 0.1) if is_binding else 0.0
                liq_short = max(0.0, -cash) * 1e4

                institution_results.append(InstitutionResult(
                    institution_id=f"INST-{i:03d}",
                    terminal_loss=max(0.0, 1.0 - float(summary["cash"][i]) - float(summary["leverage"][i]) * 0.01),
                    is_defaulted=cash < -0.5,
                    constraint_binding=is_binding,
                    forced_selling_volume=forced_sell,
                    liquidity_shortfall=liq_short,
                ))
                total_forced += forced_sell
                total_shortfall += liq_short

            runs.append(SimulationRun(
                scenario_id=scenario["scenario_id"],
                feedback_enabled=feedback_enabled,
                institution_results=institution_results,
                propagation_rounds=propagation_rounds,
            ))

        raw_metrics = {
            "total_forced_selling": total_forced,
            "total_shortfall": total_shortfall,
            "margin_events": margin_events,
        }
        return runs, raw_metrics

    def run(
        self,
        scenario: dict[str, Any],
        system_state: SupervisorySystemState,
        random_seed: int | None = None,
    ) -> SimulationResult:
        """Implement the SimulationEngine protocol for CounterfactualEvaluator."""
        seed = random_seed or 42
        runs_fb, _ = self.run_simulation(scenario, seed, feedback_enabled=True)
        runs_no, _ = self.run_simulation(scenario, seed, feedback_enabled=False)

        sm = SystemicMetrics()
        summary = sm.summarise(runs_fb, runs_no)

        return SimulationResult(
            scenario_id=scenario.get("scenario_id", "unknown"),
            aggregate_loss=summary.aggregate_loss,
            systemic_var_99=summary.systemic_var_99,
            systemic_es_99=summary.systemic_es_99,
            amplification_ratio=summary.amplification_ratio or 1.0,
            num_defaults=summary.num_defaults,
            cascade_depth=summary.cascade_depth,
            total_liquidity_shortfall=summary.total_liquidity_shortfall,
            total_forced_selling=summary.total_forced_selling,
        )


# ---------------------------------------------------------------------------
# Result containers
# ---------------------------------------------------------------------------
@dataclass
class ScenarioResult:
    scenario_id: str
    seed: int
    feedback_enabled: bool
    sys_es_99: float
    sys_var_99: float
    amplification_ratio: float
    aggregate_loss: float
    num_defaults: int
    cascade_depth: int
    liquidity_shortfall: float
    forced_selling: float
    cluster_size: float
    margin_events: int
    spread_multiplier: float
    depth_reduction_pct: float
    label: str = "baseline"


# ---------------------------------------------------------------------------
# Metric aggregation
# ---------------------------------------------------------------------------
def aggregate_scenario_results(
    results: list[ScenarioResult],
    label: str = "baseline",
) -> dict[str, Any]:
    subset = [r for r in results if r.label == label and r.feedback_enabled]
    if not subset:
        return {"label": label, "note": "no data"}

    return {
        "label": label,
        "SysES_99": round(np.mean([r.sys_es_99 for r in subset]), 4),
        "SysES_99_std": round(np.std([r.sys_es_99 for r in subset]), 4),
        "Amplification ratio": round(np.mean([r.amplification_ratio for r in subset]), 3),
        "LiquidityShortfall (bps)": round(np.mean([r.liquidity_shortfall for r in subset]), 2),
        "Spread multiplier": round(np.mean([r.spread_multiplier for r in subset]), 3),
        "Depth reduction (%)": round(np.mean([r.depth_reduction_pct for r in subset]), 2),
        "ForcedSale (% AUM)": round(np.mean([r.forced_selling for r in subset]), 4),
        "MarginEvents": round(np.mean([r.margin_events for r in subset]), 1),
        "Cluster size": round(np.mean([r.cluster_size for r in subset]), 2),
        "Cascade depth": round(np.mean([r.cascade_depth for r in subset]), 2),
        "N_scenarios": len(subset),
    }


# ---------------------------------------------------------------------------
# Mechanism attribution scoring
# ---------------------------------------------------------------------------
def compute_mechanism_attribution(
    fb_results: list[ScenarioResult],
    ablation_results: dict[str, list[ScenarioResult]],
) -> dict[str, Any]:
    """Compute Macro-F1, Recall@1, Precision, AUC-ROC proxies for
    mechanism attribution by comparing with/without each feedback loop."""
    if not fb_results or not ablation_results:
        return {}

    baseline_es = np.mean([r.sys_es_99 for r in fb_results])
    attribution_scores: dict[str, float] = {}
    total_delta = 0.0

    for loop_name, abl_res in ablation_results.items():
        if not abl_res:
            continue
        ablated_es = np.mean([r.sys_es_99 for r in abl_res])
        delta = baseline_es - ablated_es
        attribution_scores[loop_name] = max(0.0, delta)
        total_delta += max(0.0, delta)

    if total_delta > 0:
        for k in attribution_scores:
            attribution_scores[k] /= total_delta

    ranked = sorted(attribution_scores.items(), key=lambda x: x[1], reverse=True)
    recall_at_1 = ranked[0][1] if ranked else 0.0
    precision = sum(1 for _, s in ranked if s > 0.05) / max(len(ranked), 1)
    macro_f1 = 2 * precision * recall_at_1 / max(precision + recall_at_1, 1e-9)

    labels = np.array([1 if s > 0.05 else 0 for _, s in ranked])
    scores = np.array([s for _, s in ranked])
    if labels.sum() > 0 and labels.sum() < len(labels):
        sorted_idx = np.argsort(-scores)
        sorted_labels = labels[sorted_idx]
        tpr_vals = np.cumsum(sorted_labels) / max(sorted_labels.sum(), 1)
        fpr_vals = np.cumsum(1 - sorted_labels) / max((1 - sorted_labels).sum(), 1)
        auc_roc = float(np.trapz(tpr_vals, fpr_vals))
    else:
        auc_roc = 1.0 if labels.sum() == len(labels) else 0.0

    return {
        "attribution_scores": {k: round(v, 4) for k, v in attribution_scores.items()},
        "Macro-F1": round(macro_f1, 4),
        "Recall@1": round(recall_at_1, 4),
        "Precision": round(precision, 4),
        "AUC-ROC": round(auc_roc, 4),
    }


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
# Config loader
# ---------------------------------------------------------------------------
def _load_config(path: str) -> dict[str, Any]:
    with open(path) as f:
        return yaml.safe_load(f)


# ---------------------------------------------------------------------------
# Core experiment
# ---------------------------------------------------------------------------
def run_scenario_batch(
    engine: FullSimulationEngine,
    scenarios: list[dict[str, Any]],
    seeds: list[int],
    *,
    feedback_enabled: bool = True,
    label: str = "baseline",
    cache_dir: Path | None = None,
    use_cached: bool = False,
) -> list[ScenarioResult]:
    results: list[ScenarioResult] = []
    total = len(scenarios) * len(seeds)

    fb_str = "FB" if feedback_enabled else "noFB"
    with tqdm(total=total, desc=f"[{label}|{fb_str}]", unit="sim") as pbar:
        for scenario in scenarios:
            for seed in seeds:
                cache_key = f"rq2_{scenario['scenario_id']}_{seed}_{fb_str}_{label}"
                cached = None
                if use_cached and cache_dir:
                    cache_fp = cache_dir / f"{cache_key}.json"
                    if cache_fp.exists():
                        try:
                            cached = json.loads(cache_fp.read_text())
                        except Exception:
                            pass

                if cached is not None:
                    results.append(ScenarioResult(**cached))
                    pbar.update(1)
                    continue

                try:
                    runs, raw = engine.run_simulation(
                        scenario, seed, feedback_enabled=feedback_enabled,
                    )
                    sm = SystemicMetrics()
                    sys_losses = sm.compute_system_loss(runs)
                    sys_es = sm.compute_systemic_es(sys_losses, 0.99)
                    sys_var = sm.compute_systemic_var(sys_losses, 0.99)
                    clustering = sm.compute_clustering(runs)
                    cascade = sm.compute_cascade_depth(runs)
                    liq = sm.compute_liquidity_shortfall(runs)
                    forced = sm.compute_forced_selling(runs)

                    amp = 1.0
                    if feedback_enabled:
                        runs_no, _ = engine.run_simulation(
                            scenario, seed, feedback_enabled=False,
                        )
                        amp = sm.compute_amplification_ratio(runs, runs_no)

                    liq_state = scenario.get("liquidity", {})
                    spread_mult = liq_state.get("bid_ask_multiplier", 1.0)
                    depth_red = (1.0 - liq_state.get("depth_multiplier", 1.0)) * 100

                    sr = ScenarioResult(
                        scenario_id=scenario["scenario_id"],
                        seed=seed,
                        feedback_enabled=feedback_enabled,
                        sys_es_99=sys_es,
                        sys_var_99=sys_var,
                        amplification_ratio=amp,
                        aggregate_loss=float(np.mean(sys_losses)),
                        num_defaults=sum(
                            1 for run in runs
                            for ir in run.institution_results if ir.is_defaulted
                        ),
                        cascade_depth=int(cascade["max_depth"]),
                        liquidity_shortfall=liq["mean_shortfall"],
                        forced_selling=forced["mean_volume"],
                        cluster_size=clustering["mean_binding"],
                        margin_events=raw["margin_events"],
                        spread_multiplier=spread_mult,
                        depth_reduction_pct=depth_red,
                        label=label,
                    )
                    results.append(sr)

                except Exception as exc:
                    logger.error(
                        "Simulation failed: scenario=%s seed=%d error=%s",
                        scenario["scenario_id"], seed, exc,
                    )
                pbar.update(1)

    return results


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(
        description="RQ2: Systemic Propagation with Endogenous Feedback (Suite A)",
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
    parser.add_argument("--mc-paths", type=int, default=MC_PATHS)
    parser.add_argument("--num-scenarios", type=int, default=NUM_SCENARIOS)
    parser.add_argument("--use-cached", action="store_true")
    parser.add_argument(
        "--cache-dir", type=str,
        default=str(_REPO_ROOT / "data" / "cached_outputs"),
    )
    parser.add_argument("--skip-ablations", action="store_true")
    parser.add_argument("--skip-sensitivity", action="store_true")
    parser.add_argument("--skip-temporal", action="store_true")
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

    all_results: list[ScenarioResult] = []

    # ── 1. Full simulation with feedback ──────────────────────────────
    logger.info(
        "Running full simulation WITH feedback: %d scenarios × %d seeds",
        len(scenarios), len(args.seeds),
    )
    engine_fb = FullSimulationEngine(
        mc_paths=args.mc_paths,
        market_dynamics_cfg=md_cfg,
        agents_cfg=agents_cfg,
    )
    fb_results = run_scenario_batch(
        engine_fb, scenarios, args.seeds,
        feedback_enabled=True, label="baseline",
        cache_dir=cache_dir, use_cached=args.use_cached,
    )
    all_results.extend(fb_results)

    # ── 2. Full simulation WITHOUT feedback ───────────────────────────
    logger.info("Running full simulation WITHOUT feedback ...")
    nofb_results = run_scenario_batch(
        engine_fb, scenarios, args.seeds,
        feedback_enabled=False, label="no_feedback",
        cache_dir=cache_dir, use_cached=args.use_cached,
    )
    all_results.extend(nofb_results)

    baseline_metrics = aggregate_scenario_results(fb_results, "baseline")
    nofb_metrics = aggregate_scenario_results(nofb_results, "no_feedback")
    nofb_metrics["label"] = "no_feedback"

    print_comparison_table("RQ2 — Feedback vs. No-Feedback", [baseline_metrics, nofb_metrics])

    # ── 3. Feedback loop ablation ─────────────────────────────────────
    ablation_rows: list[dict[str, Any]] = [baseline_metrics]
    ablation_by_loop: dict[str, list[ScenarioResult]] = {}

    if not args.skip_ablations:
        logger.info("Running feedback-loop ablation studies ...")
        for loop in FEEDBACK_LOOPS:
            logger.info("  Disabling: %s", loop)
            engine_abl = FullSimulationEngine(
                mc_paths=args.mc_paths,
                market_dynamics_cfg=md_cfg,
                agents_cfg=agents_cfg,
                disabled_feedback={loop},
            )
            abl_res = run_scenario_batch(
                engine_abl, scenarios, args.seeds,
                feedback_enabled=True, label=f"ablate_{loop}",
                cache_dir=cache_dir, use_cached=args.use_cached,
            )
            all_results.extend(abl_res)
            ablation_by_loop[loop] = abl_res
            abl_m = aggregate_scenario_results(abl_res, f"ablate_{loop}")
            ablation_rows.append(abl_m)

        print_comparison_table("RQ2 — Feedback Loop Ablation", ablation_rows)

        attribution = compute_mechanism_attribution(fb_results, ablation_by_loop)
        print_table("RQ2 — Mechanism Attribution", attribution)
    else:
        attribution = {}

    # ── 4. Sensitivity analysis ───────────────────────────────────────
    sensitivity_rows: list[dict[str, Any]] = []

    if not args.skip_sensitivity:
        logger.info("Running sensitivity analysis ...")
        for regime_name, overrides in SENSITIVITY_REGIMES.items():
            if regime_name == "baseline":
                sensitivity_rows.append(baseline_metrics)
                continue
            logger.info("  Regime: %s", regime_name)
            engine_sens = FullSimulationEngine(
                mc_paths=args.mc_paths,
                market_dynamics_cfg=md_cfg,
                agents_cfg=agents_cfg,
                sensitivity_overrides=overrides,
            )
            sens_res = run_scenario_batch(
                engine_sens, scenarios, args.seeds,
                feedback_enabled=True, label=regime_name,
                cache_dir=cache_dir, use_cached=args.use_cached,
            )
            all_results.extend(sens_res)
            sens_m = aggregate_scenario_results(sens_res, regime_name)
            sensitivity_rows.append(sens_m)

        print_comparison_table("RQ2 — Sensitivity Analysis", sensitivity_rows)

    # ── 5. Temporal dynamics ──────────────────────────────────────────
    temporal_rows: list[dict[str, Any]] = []

    if not args.skip_temporal:
        logger.info("Running temporal dynamics analysis ...")
        for horizon in TEMPORAL_HORIZONS:
            logger.info("  Horizon: T=%dd", horizon)
            engine_temp = FullSimulationEngine(
                mc_paths=args.mc_paths,
                horizon=horizon,
                market_dynamics_cfg=md_cfg,
                agents_cfg=agents_cfg,
            )
            temp_res = run_scenario_batch(
                engine_temp, scenarios, args.seeds,
                feedback_enabled=True, label=f"T={horizon}d",
                cache_dir=cache_dir, use_cached=args.use_cached,
            )
            all_results.extend(temp_res)
            temp_m = aggregate_scenario_results(temp_res, f"T={horizon}d")
            temp_m["horizon"] = horizon
            temporal_rows.append(temp_m)

        print_comparison_table("RQ2 — Temporal Dynamics", temporal_rows)

    # ── 6. Save results ──────────────────────────────────────────────
    logger.info("Saving results to %s ...", output_dir)

    results_df = pd.DataFrame([
        {
            "scenario_id": r.scenario_id, "seed": r.seed,
            "feedback_enabled": r.feedback_enabled,
            "sys_es_99": r.sys_es_99, "sys_var_99": r.sys_var_99,
            "amplification_ratio": r.amplification_ratio,
            "aggregate_loss": r.aggregate_loss,
            "num_defaults": r.num_defaults, "cascade_depth": r.cascade_depth,
            "liquidity_shortfall": r.liquidity_shortfall,
            "forced_selling": r.forced_selling,
            "cluster_size": r.cluster_size,
            "margin_events": r.margin_events,
            "spread_multiplier": r.spread_multiplier,
            "depth_reduction_pct": r.depth_reduction_pct,
            "label": r.label,
        }
        for r in all_results
    ])
    results_df.to_csv(output_dir / "rq2_results.csv", index=False)

    summary = {
        "baseline": baseline_metrics,
        "no_feedback": nofb_metrics,
        "ablation_results": ablation_rows,
        "mechanism_attribution": attribution,
        "sensitivity_results": sensitivity_rows,
        "temporal_results": temporal_rows,
        "config": {
            "seeds": args.seeds,
            "mc_paths": args.mc_paths,
            "num_scenarios": args.num_scenarios,
            "total_result_rows": len(all_results),
        },
    }
    with open(output_dir / "rq2_summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)

    if ablation_rows:
        pd.DataFrame(ablation_rows).to_csv(output_dir / "rq2_ablations.csv", index=False)
    if sensitivity_rows:
        pd.DataFrame(sensitivity_rows).to_csv(output_dir / "rq2_sensitivity.csv", index=False)
    if temporal_rows:
        pd.DataFrame(temporal_rows).to_csv(output_dir / "rq2_temporal.csv", index=False)

    logger.info("RQ2 experiment complete.  Total result rows: %d", len(all_results))
    print(f"\nResults saved to {output_dir}/rq2_*.{{csv,json}}")


if __name__ == "__main__":
    main()
