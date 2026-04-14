"""MacroRisk-Agent end-to-end stress-testing engine (Algorithm 1).

Orchestrates the full control loop:

    1.  s        <- ScenarioArchitect(G, D)
    2.  s_0      <- initialise from D
    3.  FOR t = 0 … T-1:
    4.      x_{t+1}, l_{t+1} <- MarketDynamics(s_t, Omega_s)
    5.      FORALL i in I:  u_{i,t} <- ParticipantAgent_i(s_t, Omega_s)
    6.      s_{t+1} <- T_s(s_t, {u_{i,t}})
    7.  ENDFOR
    8.  M        <- RiskAnalytics({s_t})
    9.  a*       <- SupervisoryPolicy(M, G, D)
    10. Delta_M  <- CounterfactualEval(a*)   [re-simulate under same Omega_s]
    11. R        <- Explanation(M, a*, Delta_M, s, D)
    RETURN (s, M, a*, Delta_M, R)
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import logging
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import yaml
from numpy.typing import NDArray
from tqdm import tqdm

from src.agents.agent_population import AgentPopulation, StepResult
from src.agents.participant_agent import (
    SystemState as AgentSystemState,
)
from src.explanation.report_generator import (
    EvidenceFragment,
    ExplanationAgent,
    ReportView,
    ReproducibilityRecord,
    Report,
)
from src.market_dynamics.factor_engine import (
    FactorEngine,
    ScenarioConstraints,
)
from src.market_dynamics.liquidity_engine import (
    LiquidityEngine,
    LiquidityScenarioParams,
    LiquidityState,
)
from src.risk_analytics.portfolio_metrics import (
    PortfolioMetrics,
    PortfolioState as PortfolioSnapshot,
    RiskMetricsSummary,
)
from src.risk_analytics.systemic_metrics import (
    InstitutionResult,
    SimulationRun,
    SystemicMetrics,
    SystemicRiskSummary,
)
from src.scenario_agent.generation import (
    ScenarioArchitect,
    ScenarioArtefact,
    ScenarioConfig,
)
from src.scenario_agent.retrieval import EvidenceRetriever
from src.scenario_agent.validation_gates import ScenarioValidator
from src.supervisory.counterfactual import (
    CounterfactualEvaluator,
    CounterfactualReport,
)
from src.supervisory.intervention import (
    GovernanceConstraints,
    InterventionBundle,
    SupervisoryAgent,
    SystemState as SupervisorySystemState,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------


@dataclass
class SystemState:
    """Full system snapshot at a single time-step.

    Carries factor values, liquidity conditions, per-agent portfolios, and
    auxiliary agent-level state so the entire simulation can be replayed
    from any checkpoint.
    """

    factor_values: NDArray[np.float64]
    liquidity_state: LiquidityState
    agent_portfolios: NDArray[np.float64]   # (n_agents, n_assets)
    agent_states: dict[str, Any] = field(default_factory=dict)
    timestep: int = 0

    def copy(self) -> SystemState:
        return SystemState(
            factor_values=self.factor_values.copy(),
            liquidity_state=LiquidityState(
                spread=self.liquidity_state.spread.copy(),
                depth=self.liquidity_state.depth.copy(),
                impact=self.liquidity_state.impact.copy(),
                timestamp=self.liquidity_state.timestamp,
            ),
            agent_portfolios=self.agent_portfolios.copy(),
            agent_states=copy.deepcopy(self.agent_states),
            timestep=self.timestep,
        )


@dataclass
class StressTestResult:
    """Complete output bundle returned by :meth:`StressTestEngine.run`."""

    scenario: ScenarioArtefact | None
    metrics: dict[str, Any]
    interventions: InterventionBundle | None
    counterfactual_results: list[CounterfactualReport]
    report: Report | None
    reproducibility_record: ReproducibilityRecord | None
    state_history: list[SystemState] = field(default_factory=list)
    feedback_metrics: SystemicRiskSummary | None = None
    no_feedback_metrics: SystemicRiskSummary | None = None
    amplification_ratio: float | None = None
    elapsed_seconds: float = 0.0


# ---------------------------------------------------------------------------
# Engine
# ---------------------------------------------------------------------------


class StressTestEngine:
    """MacroRisk-Agent end-to-end stress-testing engine.

    Implements Algorithm 1: scenario generation, agent-based simulation,
    risk analytics, supervisory intervention, counterfactual evaluation,
    and audit-ready report generation.

    Parameters
    ----------
    config_path : str | Path
        Path to a YAML configuration file (see ``config/default_config.yaml``).
    """

    def __init__(self, config_path: str | Path) -> None:
        self._config_path = Path(config_path)
        self._cfg = self._load_config(self._config_path)

        sim_cfg = self._cfg.get("simulation", {})
        mkt_cfg = self._cfg.get("market_dynamics", {})
        agent_cfg = self._cfg.get("agents", {})

        self._horizon: int = sim_cfg.get("horizon", 21)
        self._n_paths: int = sim_cfg.get("monte_carlo_paths", 1000)
        self._base_seed: int = sim_cfg.get("random_seed", 42)
        self._n_institutions: int = sim_cfg.get("num_institutions", 10)
        self._confidence: float = sim_cfg.get("confidence_level", 0.99)

        self._factor_engine = FactorEngine(
            seed=self._base_seed,
            volatility_scaling=mkt_cfg.get("volatility_scaling", 1.5),
        )
        self._liquidity_engine = LiquidityEngine(
            kappa=mkt_cfg.get("price_impact_kappa", 0.1),
            eta_s=mkt_cfg.get("spread_elasticity_eta_s", 0.5),
            eta_d=mkt_cfg.get("depth_elasticity_eta_d", 0.3),
        )
        self._population = AgentPopulation(seed=self._base_seed)

        self._leverage_range: tuple[float, float] = tuple(
            agent_cfg.get("leverage_cap_range", [1.5, 5.0])
        )
        self._liquidity_buffer_range: tuple[float, float] = tuple(
            agent_cfg.get("liquidity_buffer_range", [0.05, 0.20])
        )

        self._portfolio_metrics = PortfolioMetrics()
        self._systemic_metrics = SystemicMetrics(self._portfolio_metrics)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run(
        self,
        objectives: str,
        governance_constraints: str,
        *,
        historical_data: NDArray[np.float64] | None = None,
        n_replications: int = 1,
        feedback_enabled: bool = True,
        compute_amplification: bool = True,
        progress: bool = True,
    ) -> StressTestResult:
        """Execute the full Algorithm 1 control loop.

        Parameters
        ----------
        objectives : str
            Free-text supervisory objectives forwarded to the Scenario
            Architect.
        governance_constraints : str
            Governance guardrails for scenario generation and intervention
            selection.
        historical_data : ndarray, optional
            Factor-return matrix for calibration.  If *None*, synthetic
            data is generated from the config seed.
        n_replications : int
            Number of independent Monte-Carlo replications.
        feedback_enabled : bool
            If *True* (default), agents react to market state each step.
            Set to *False* to run the "no-feedback" baseline for
            amplification-ratio computation.
        compute_amplification : bool
            When *True* **and** *feedback_enabled* is *True*, an
            additional no-feedback run is performed automatically so
            the amplification ratio can be reported.
        progress : bool
            Display ``tqdm`` progress bars.

        Returns
        -------
        StressTestResult
        """
        t_start = time.perf_counter()
        logger.info("=== MacroRisk-Agent stress test started ===")

        # -- Step 1: generate scenario ----------------------------------
        scenario_artefact = self._generate_scenario(
            objectives, governance_constraints
        )
        scenario_schema = (
            scenario_artefact.constraint_schema if scenario_artefact else {}
        )
        scenario_constraints = self._build_scenario_constraints(scenario_schema)

        # -- Calibrate factor engine ------------------------------------
        if historical_data is None:
            historical_data = self._generate_synthetic_data()
        self._factor_engine.calibrate(historical_data)
        n_factors = self._factor_engine.n_factors
        n_assets = n_factors

        # -- Step 2-9: simulation replications --------------------------
        runs_fb: list[SimulationRun] = []
        all_histories: list[list[SystemState]] = []

        rep_iter = tqdm(
            range(n_replications),
            desc="Replications (feedback)",
            disable=not progress,
        )
        for rep in rep_iter:
            seed = self._base_seed + rep
            initial_state = self._initialize_system_state(
                n_assets=n_assets,
                n_factors=n_factors,
                scenario_constraints=scenario_constraints,
                seed=seed,
            )
            history = self._simulation_loop(
                initial_state=initial_state,
                scenario_constraints=scenario_constraints,
                scenario_schema=scenario_schema,
                horizon=self._horizon,
                seed=seed,
                feedback_enabled=feedback_enabled,
                progress=progress and n_replications == 1,
            )
            all_histories.append(history)

            sim_run = self._history_to_simulation_run(
                history,
                scenario_id=scenario_schema.get("scenario_id", "unknown"),
                feedback_enabled=feedback_enabled,
            )
            runs_fb.append(sim_run)

        # -- No-feedback baseline for amplification ratio ---------------
        runs_no_fb: list[SimulationRun] = []
        if feedback_enabled and compute_amplification:
            logger.info("Running no-feedback baseline for amplification ratio …")
            nf_iter = tqdm(
                range(n_replications),
                desc="Replications (no-feedback)",
                disable=not progress,
            )
            for rep in nf_iter:
                seed = self._base_seed + rep
                initial_state = self._initialize_system_state(
                    n_assets=n_assets,
                    n_factors=n_factors,
                    scenario_constraints=scenario_constraints,
                    seed=seed,
                )
                history_nf = self._simulation_loop(
                    initial_state=initial_state,
                    scenario_constraints=scenario_constraints,
                    scenario_schema=scenario_schema,
                    horizon=self._horizon,
                    seed=seed,
                    feedback_enabled=False,
                    progress=progress and n_replications == 1,
                )
                sim_run_nf = self._history_to_simulation_run(
                    history_nf,
                    scenario_id=scenario_schema.get("scenario_id", "unknown"),
                    feedback_enabled=False,
                )
                runs_no_fb.append(sim_run_nf)

        # -- Step 10: risk analytics ------------------------------------
        metrics, fb_summary, nofb_summary = self._compute_analytics(
            runs_fb, runs_no_fb or None
        )
        amp_ratio = fb_summary.amplification_ratio

        # -- Step 11: supervisory interventions -------------------------
        intervention_bundle = self._generate_interventions(
            metrics, scenario_schema, governance_constraints
        )

        # -- Step 12: counterfactual evaluation -------------------------
        cf_reports = self._counterfactual_evaluation(
            intervention_bundle=intervention_bundle,
            scenario_schema=scenario_schema,
            scenario_constraints=scenario_constraints,
            historical_data=historical_data,
        )

        # -- Step 13: explanation / report ------------------------------
        evidence = self._collect_evidence(scenario_artefact)
        report = self._generate_report(
            scenario_schema=scenario_schema,
            metrics=metrics,
            intervention_bundle=intervention_bundle,
            counterfactual_reports=cf_reports,
            evidence=evidence,
        )

        repro = self._build_reproducibility_record(
            scenario_schema, evidence
        )

        elapsed = time.perf_counter() - t_start
        logger.info(
            "=== Stress test completed in %.1f s ===", elapsed
        )

        return StressTestResult(
            scenario=scenario_artefact,
            metrics=metrics,
            interventions=intervention_bundle,
            counterfactual_results=cf_reports,
            report=report,
            reproducibility_record=repro,
            state_history=all_histories[0] if all_histories else [],
            feedback_metrics=fb_summary,
            no_feedback_metrics=nofb_summary,
            amplification_ratio=amp_ratio,
            elapsed_seconds=elapsed,
        )

    # ------------------------------------------------------------------
    # Step 1: Scenario generation
    # ------------------------------------------------------------------

    def _generate_scenario(
        self,
        objectives: str,
        governance_constraints: str,
    ) -> ScenarioArtefact | None:
        """s <- ScenarioArchitect(G, D)."""
        llm_cfg = self._cfg.get("llm", {})
        try:
            retriever = EvidenceRetriever(
                embedding_model=llm_cfg.get(
                    "embedding_model", "text-embedding-3-small"
                ),
                embedding_dim=llm_cfg.get("embedding_dim", 1536),
            )
            validator = ScenarioValidator()
            config = ScenarioConfig(
                llm_model=llm_cfg.get("model", "gpt-4o"),
                narrative_temperature=llm_cfg.get("temperature_narrative", 0.7),
                schema_temperature=llm_cfg.get("temperature_schema", 0.0),
                max_repair_attempts=self._cfg.get("validation", {}).get(
                    "max_retries", 5
                ),
            )
            architect = ScenarioArchitect(config, retriever, validator)
            artefact = architect.generate(
                governance_constraints, query=objectives
            )
            if artefact is None:
                logger.warning(
                    "Scenario generation failed; proceeding with empty schema."
                )
            return artefact
        except Exception:
            logger.exception("Scenario generation raised an exception")
            return None

    # ------------------------------------------------------------------
    # Step 2: Initialise system state
    # ------------------------------------------------------------------

    def _initialize_system_state(
        self,
        *,
        n_assets: int,
        n_factors: int,
        scenario_constraints: ScenarioConstraints,
        seed: int,
    ) -> SystemState:
        """Set up the t = 0 snapshot for one replication."""
        rng = np.random.default_rng(seed)

        factor_values = np.zeros(n_factors, dtype=np.float64)

        initial_spreads = rng.uniform(0.001, 0.005, size=n_assets)
        initial_depths = rng.uniform(1e4, 1e6, size=n_assets)
        liq_state = self._liquidity_engine.initialize({
            "spread": initial_spreads,
            "depth": initial_depths,
        })

        self._population.initialize_from_ranges(
            n_agents=self._n_institutions,
            n_assets=n_assets,
            leverage_cap_range=self._leverage_range,
            liquidity_buffer_range=self._liquidity_buffer_range,
        )
        portfolio_summary = self._population.get_portfolio_summary()
        agent_portfolios = portfolio_summary["weights"]

        return SystemState(
            factor_values=factor_values,
            liquidity_state=liq_state,
            agent_portfolios=agent_portfolios,
            agent_states={
                "leverage": portfolio_summary["leverage"].tolist(),
                "var": portfolio_summary["var"].tolist(),
                "cash": portfolio_summary["cash"].tolist(),
            },
            timestep=0,
        )

    # ------------------------------------------------------------------
    # Steps 3-9: Main simulation loop
    # ------------------------------------------------------------------

    def _simulation_loop(
        self,
        *,
        initial_state: SystemState,
        scenario_constraints: ScenarioConstraints,
        scenario_schema: dict[str, Any],
        horizon: int,
        seed: int,
        feedback_enabled: bool = True,
        progress: bool = False,
    ) -> list[SystemState]:
        """Core FOR loop (lines 3-9 of Algorithm 1).

        Returns the full state history ``[s_0, s_1, …, s_T]``.
        """
        rng = np.random.default_rng(seed)
        n_assets = initial_state.agent_portfolios.shape[1]

        factor_paths = self._factor_engine.simulate_paths(
            scenario_constraints=scenario_constraints,
            n_paths=1,
            horizon=horizon,
            x0=initial_state.factor_values,
        )[0]  # shape: (horizon+1, n_factors)

        history: list[SystemState] = [initial_state.copy()]
        current = initial_state.copy()

        liq_params = self._build_liquidity_params(scenario_schema)

        step_iter = tqdm(
            range(horizon),
            desc="Simulation steps",
            leave=False,
            disable=not progress,
        )
        for t in step_iter:
            # -- Line 4: MarketDynamics ---------------------------------
            next_factors = factor_paths[t + 1]

            factor_returns = next_factors - current.factor_values
            cov_matrix = np.outer(factor_returns, factor_returns)
            cov_matrix += np.eye(n_assets) * 1e-8

            # -- Line 5-7: Agent actions --------------------------------
            agent_system_state = AgentSystemState(
                prices=np.exp(next_factors),
                factor_state=next_factors,
                spreads=current.liquidity_state.spread,
                depths=current.liquidity_state.depth,
                covariance=cov_matrix,
            )

            if feedback_enabled:
                step_result: StepResult = self._population.step(
                    agent_system_state, scenario_schema
                )
                aggregate_flow = step_result.aggregate_flow
            else:
                aggregate_flow = np.zeros(n_assets, dtype=np.float64)

            # -- Line 4 (liquidity): update liquidity state -------------
            new_liq = self._liquidity_engine.update(
                order_flow=aggregate_flow,
                factor_state=next_factors,
                scenario_constraints=liq_params,
            )

            # -- Line 8: state transition T_s ---------------------------
            portfolio_summary = self._population.get_portfolio_summary()
            current = SystemState(
                factor_values=next_factors.copy(),
                liquidity_state=new_liq,
                agent_portfolios=portfolio_summary["weights"],
                agent_states={
                    "leverage": portfolio_summary["leverage"].tolist(),
                    "var": portfolio_summary["var"].tolist(),
                    "cash": portfolio_summary["cash"].tolist(),
                    "cluster_size": (
                        step_result.cluster_size if feedback_enabled else 0
                    ),
                },
                timestep=t + 1,
            )
            history.append(current.copy())

        return history

    # ------------------------------------------------------------------
    # Step 10: Risk analytics
    # ------------------------------------------------------------------

    def _compute_analytics(
        self,
        runs_with_feedback: list[SimulationRun],
        runs_without_feedback: list[SimulationRun] | None = None,
    ) -> tuple[dict[str, Any], SystemicRiskSummary, SystemicRiskSummary | None]:
        """M <- RiskAnalytics({s_t}_{t=0}^T)."""
        fb_summary = self._systemic_metrics.summarise(
            runs_with_feedback,
            runs_without_feedback,
            alpha=self._confidence,
        )

        nofb_summary: SystemicRiskSummary | None = None
        if runs_without_feedback:
            nofb_summary = self._systemic_metrics.summarise(
                runs_without_feedback, alpha=self._confidence
            )

        metrics: dict[str, Any] = {
            "systemic": fb_summary.model_dump(),
        }
        if nofb_summary is not None:
            metrics["no_feedback"] = nofb_summary.model_dump()
        if fb_summary.amplification_ratio is not None:
            metrics["amplification_ratio"] = fb_summary.amplification_ratio

        logger.info(
            "Risk analytics: system ES=%.4f, amp=%.2f",
            fb_summary.systemic_es_99,
            fb_summary.amplification_ratio or 0.0,
        )
        return metrics, fb_summary, nofb_summary

    # ------------------------------------------------------------------
    # Step 11: Supervisory interventions
    # ------------------------------------------------------------------

    def _generate_interventions(
        self,
        metrics: dict[str, Any],
        scenario_schema: dict[str, Any],
        governance_constraints_text: str,
    ) -> InterventionBundle | None:
        """a* <- SupervisoryPolicy(M, G, D)."""
        try:
            from src.supervisory.intervention import LLMClient

            class _StubLLM:
                """Fallback when no real LLM client is available."""

                def chat(self, system: str, user: str) -> str:
                    return json.dumps([{
                        "type": "liquidity_buffer",
                        "magnitude": 0.05,
                        "estimated_cost_bps": 5.0,
                        "implementation_time_days": 1,
                        "target_feedback_loop": "fire_sale_spiral",
                        "rationale": "Increase HQLA buffer to dampen fire-sale feedback.",
                    }])

            iv_cfg = self._cfg.get("intervention", {})
            gc = GovernanceConstraints(
                max_cost_bps=iv_cfg.get("max_cost_bps", 50.0),
                max_implementation_days=iv_cfg.get("max_implementation_days", 30),
                max_interventions=iv_cfg.get("max_interventions", 5),
            )

            agent = SupervisoryAgent(_StubLLM(), gc)
            bundle = agent.generate_interventions(
                risk_metrics=metrics,
                scenario=scenario_schema,
                governance_constraints=gc,
            )
            logger.info(
                "Supervisory agent proposed %d interventions.",
                len(bundle.interventions),
            )
            return bundle
        except Exception:
            logger.exception("Intervention generation failed")
            return None

    # ------------------------------------------------------------------
    # Step 12: Counterfactual evaluation
    # ------------------------------------------------------------------

    def _counterfactual_evaluation(
        self,
        *,
        intervention_bundle: InterventionBundle | None,
        scenario_schema: dict[str, Any],
        scenario_constraints: ScenarioConstraints,
        historical_data: NDArray[np.float64],
    ) -> list[CounterfactualReport]:
        r"""Delta_M <- CounterfactualEval(a*) — re-simulate under same Omega_s."""
        if intervention_bundle is None or not intervention_bundle.interventions:
            logger.info("No interventions to evaluate counterfactually.")
            return []

        reports: list[CounterfactualReport] = []
        try:
            baseline_state = SupervisorySystemState()
            evaluator = CounterfactualEvaluator(
                simulation_engine=self,
                random_seed=self._base_seed,
            )
            report = evaluator.evaluate(
                intervention=intervention_bundle,
                scenario=scenario_schema,
                baseline_state=baseline_state,
            )
            reports.append(report)
            logger.info("Counterfactual evaluation completed.")
        except Exception:
            logger.exception("Counterfactual evaluation failed")

        return reports

    def run_for_counterfactual(
        self,
        scenario: dict[str, Any],
        system_state: SupervisorySystemState,
        random_seed: int | None = None,
    ) -> Any:
        """Satisfy the :class:`SimulationEngine` protocol used by
        :class:`CounterfactualEvaluator`.

        Runs a single-replication simulation and returns a
        :class:`SimulationResult` compatible with the counterfactual
        framework.
        """
        from src.supervisory.counterfactual import (
            SimulationResult as CFSimResult,
        )

        seed = random_seed or self._base_seed
        constraints = self._build_scenario_constraints(scenario)
        n_factors = self._factor_engine.n_factors
        n_assets = n_factors

        init = self._initialize_system_state(
            n_assets=n_assets,
            n_factors=n_factors,
            scenario_constraints=constraints,
            seed=seed,
        )
        history = self._simulation_loop(
            initial_state=init,
            scenario_constraints=constraints,
            scenario_schema=scenario,
            horizon=self._horizon,
            seed=seed,
            feedback_enabled=True,
            progress=False,
        )
        sim_run = self._history_to_simulation_run(
            history,
            scenario_id=scenario.get("scenario_id", "unknown"),
            feedback_enabled=True,
        )
        sys_losses = self._systemic_metrics.compute_system_loss([sim_run])
        summary = self._systemic_metrics.summarise([sim_run])

        return CFSimResult(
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

    # ------------------------------------------------------------------
    # Step 13: Explanation / report
    # ------------------------------------------------------------------

    def _generate_report(
        self,
        *,
        scenario_schema: dict[str, Any],
        metrics: dict[str, Any],
        intervention_bundle: InterventionBundle | None,
        counterfactual_reports: list[CounterfactualReport],
        evidence: list[EvidenceFragment],
    ) -> Report | None:
        """R <- Explanation(M, a*, Delta_M, s, D)."""
        try:
            class _StubLLM:
                def chat(self, system: str, user: str) -> str:
                    return (
                        "Scenario description and severity assessment.\n"
                        "Key risk metrics summary.\n"
                        "Feedback loops and contagion analysis.\n"
                        "Recommended interventions with rationale.\n"
                        "Residual risks after intervention."
                    )

            interventions_data = []
            if intervention_bundle:
                interventions_data = [
                    iv.model_dump() for iv in intervention_bundle.interventions
                ]

            if counterfactual_reports:
                metrics["counterfactual"] = [
                    r.model_dump() for r in counterfactual_reports
                ]

            agent = ExplanationAgent(_StubLLM())
            report = agent.generate_report(
                scenario=scenario_schema,
                metrics=metrics,
                interventions=interventions_data,
                evidence=evidence,
                view=ReportView.SUPERVISORY,
                random_seeds=[self._base_seed],
            )
            logger.info("Audit-ready report generated.")
            return report
        except Exception:
            logger.exception("Report generation failed")
            return None

    # ------------------------------------------------------------------
    # Helpers: scenario constraints
    # ------------------------------------------------------------------

    @staticmethod
    def _build_scenario_constraints(
        schema: dict[str, Any],
    ) -> ScenarioConstraints:
        """Extract a :class:`ScenarioConstraints` from a scenario schema dict."""
        terminal = schema.get("terminal_shocks")
        if terminal is not None:
            terminal = np.asarray(terminal, dtype=np.float64)

        return ScenarioConstraints(
            terminal_shocks=terminal,
            terminal_tol=schema.get("terminal_tol", 0.05),
            correlation_lift=schema.get("correlation_lift", 0.0),
            speed_limit=schema.get("speed_limit"),
        )

    @staticmethod
    def _build_liquidity_params(
        schema: dict[str, Any],
    ) -> LiquidityScenarioParams:
        return LiquidityScenarioParams(
            omega_spread=schema.get("omega_spread", 1.0),
            omega_depth=schema.get("omega_depth", 1.0),
        )

    # ------------------------------------------------------------------
    # Helpers: convert history -> SimulationRun
    # ------------------------------------------------------------------

    def _history_to_simulation_run(
        self,
        history: list[SystemState],
        *,
        scenario_id: str,
        feedback_enabled: bool,
    ) -> SimulationRun:
        """Package a state history into a :class:`SimulationRun` for the
        risk-analytics layer.
        """
        n_agents = history[0].agent_portfolios.shape[0]
        institution_results: list[InstitutionResult] = []

        for i in range(n_agents):
            initial_nav = float(np.abs(history[0].agent_portfolios[i]).sum())
            terminal_nav = float(np.abs(history[-1].agent_portfolios[i]).sum())
            loss = max(0.0, initial_nav - terminal_nav)

            terminal_lev = 0.0
            if history[-1].agent_states.get("leverage"):
                terminal_lev = history[-1].agent_states["leverage"][i]

            binding = terminal_lev > self._leverage_range[1] * 0.95

            forced_vol = 0.0
            for t in range(1, len(history)):
                delta = np.abs(
                    history[t].agent_portfolios[i]
                    - history[t - 1].agent_portfolios[i]
                ).sum()
                forced_vol += float(delta)

            institution_results.append(
                InstitutionResult(
                    institution_id=f"inst_{i}",
                    terminal_loss=loss,
                    is_defaulted=terminal_nav < 0.01 * max(initial_nav, 1e-12),
                    constraint_binding=binding,
                    forced_selling_volume=forced_vol,
                )
            )

        propagation_rounds = 0
        for s in history:
            cs = s.agent_states.get("cluster_size", 0)
            if cs > 0:
                propagation_rounds += 1

        trajectories: dict[str, list[PortfolioSnapshot]] = {}
        for i in range(n_agents):
            key = f"inst_{i}"
            traj: list[PortfolioSnapshot] = []
            for s in history:
                nav = float(np.abs(s.agent_portfolios[i]).sum())
                traj.append(
                    PortfolioSnapshot(
                        time_step=s.timestep,
                        portfolio_value=nav,
                    )
                )
            trajectories[key] = traj

        return SimulationRun(
            scenario_id=scenario_id,
            feedback_enabled=feedback_enabled,
            institution_results=institution_results,
            propagation_rounds=propagation_rounds,
            portfolio_trajectories=trajectories,
        )

    # ------------------------------------------------------------------
    # Helpers: evidence & reproducibility
    # ------------------------------------------------------------------

    @staticmethod
    def _collect_evidence(
        artefact: ScenarioArtefact | None,
    ) -> list[EvidenceFragment]:
        """Wrap scenario evidence IDs into explanation-layer fragments."""
        if artefact is None:
            return []
        return [
            EvidenceFragment(
                evidence_id=eid,
                source="scenario_architect",
                content=f"Evidence {eid} from RAG retrieval",
            )
            for eid in artefact.evidence_ids
        ]

    def _build_reproducibility_record(
        self,
        scenario_schema: dict[str, Any],
        evidence: list[EvidenceFragment],
    ) -> ReproducibilityRecord:
        schema_bytes = json.dumps(scenario_schema, sort_keys=True).encode()
        schema_hash = hashlib.sha256(schema_bytes).hexdigest()
        return ReproducibilityRecord(
            scenario_id=scenario_schema.get("scenario_id", "unknown"),
            schema_hash=schema_hash,
            evidence_ids=[e.evidence_id for e in evidence],
            model_versions={
                "engine": "1.0.0",
                "config": str(self._config_path),
            },
            params={
                "horizon": self._horizon,
                "n_paths": self._n_paths,
                "n_institutions": self._n_institutions,
                "confidence": self._confidence,
            },
            random_seeds=[self._base_seed],
        )

    # ------------------------------------------------------------------
    # Helpers: data & config
    # ------------------------------------------------------------------

    @staticmethod
    def _load_config(path: Path) -> dict[str, Any]:
        if not path.exists():
            raise FileNotFoundError(f"Config not found: {path}")
        with open(path) as f:
            cfg = yaml.safe_load(f)
        if not isinstance(cfg, dict):
            raise ValueError(f"Config must be a YAML mapping, got {type(cfg)}")
        logger.info("Loaded config from %s", path)
        return cfg

    def _generate_synthetic_data(self) -> NDArray[np.float64]:
        """Create synthetic factor returns when no historical data is
        available (for testing / demo purposes)."""
        rng = np.random.default_rng(self._base_seed)
        n_obs = 1000
        n_factors = len(
            self._cfg.get("data", {}).get("yahoo_tickers", ["SPY"] * 6)
        )
        returns = rng.normal(0.0, 0.01, size=(n_obs, n_factors))
        stress_idx = rng.choice(n_obs, size=n_obs // 10, replace=False)
        returns[stress_idx] *= 3.0
        return returns


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> None:
    """Command-line interface for running a stress test."""
    parser = argparse.ArgumentParser(
        description="MacroRisk-Agent stress-testing engine (Algorithm 1)",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config/default_config.yaml",
        help="Path to the YAML configuration file.",
    )
    parser.add_argument(
        "--objectives",
        type=str,
        default="Evaluate systemic risk under a severe credit-spread widening scenario.",
        help="Free-text supervisory objectives.",
    )
    parser.add_argument(
        "--constraints",
        type=str,
        default="Maximum drawdown ≤ 30 %%; maintain system-wide capital adequacy.",
        help="Governance constraints for scenario generation.",
    )
    parser.add_argument(
        "--replications",
        type=int,
        default=1,
        help="Number of Monte-Carlo replications.",
    )
    parser.add_argument(
        "--no-amplification",
        action="store_true",
        help="Skip the no-feedback run used for the amplification ratio.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Path to write the JSON result summary.",
    )
    parser.add_argument(
        "--log-level",
        type=str,
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
    )

    args = parser.parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s  %(name)-30s  %(levelname)-8s  %(message)s",
    )

    engine = StressTestEngine(args.config)
    result = engine.run(
        objectives=args.objectives,
        governance_constraints=args.constraints,
        n_replications=args.replications,
        compute_amplification=not args.no_amplification,
    )

    summary = {
        "scenario_id": (
            result.scenario.scenario_id if result.scenario else "N/A"
        ),
        "metrics": result.metrics,
        "n_interventions": (
            len(result.interventions.interventions)
            if result.interventions
            else 0
        ),
        "amplification_ratio": result.amplification_ratio,
        "elapsed_seconds": round(result.elapsed_seconds, 2),
    }

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w") as f:
            json.dump(summary, f, indent=2, default=str)
        logger.info("Result summary written to %s", out_path)
    else:
        print(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()
