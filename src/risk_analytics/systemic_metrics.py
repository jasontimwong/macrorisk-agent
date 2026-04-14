"""System-level risk metrics for cross-portfolio contagion analysis.

Computes aggregate system loss, systemic VaR/ES, amplification ratios,
default clustering, cascade-depth statistics, liquidity shortfalls, and
forced-selling volumes.  These metrics characterise the feedback-loop
dynamics that distinguish MacroRisk-Agent from single-portfolio stress
tests.

Key definitions
---------------
- System loss:           L_sys_T = Σ_i L_{i,T}
- Amplification ratio:   Amp(s) = E[L_sys | feedback] / E[L_sys | no feedback]
- Cascade depth:         Number of propagation rounds until convergence
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, Field

from .portfolio_metrics import PortfolioMetrics, PortfolioState


# ---------------------------------------------------------------------------
# Data models
# ---------------------------------------------------------------------------

class InstitutionResult(BaseModel):
    """Per-institution outcome at the end of a simulation run."""

    institution_id: str
    terminal_loss: float
    is_defaulted: bool = False
    constraint_binding: bool = Field(
        False,
        description="True if any regulatory constraint was binding at horizon",
    )
    binding_constraints: list[str] = Field(default_factory=list)
    forced_selling_volume: float = 0.0
    liquidity_shortfall: float = 0.0


class SimulationRun(BaseModel):
    """Aggregated output of one Monte-Carlo path or scenario simulation."""

    scenario_id: str
    feedback_enabled: bool = True
    institution_results: list[InstitutionResult]
    propagation_rounds: int = Field(
        0,
        description="Number of feedback rounds until convergence",
    )
    portfolio_trajectories: dict[str, list[PortfolioState]] = Field(
        default_factory=dict,
    )


class SystemicRiskSummary(BaseModel):
    """Complete systemic-risk snapshot for a scenario."""

    aggregate_loss: float
    systemic_var_99: float
    systemic_es_99: float
    amplification_ratio: float | None = None
    num_defaults: int
    num_constraint_binding: int
    max_simultaneous_binding: int
    cascade_depth: int
    total_liquidity_shortfall: float
    total_forced_selling: float


# ---------------------------------------------------------------------------
# Core computation class
# ---------------------------------------------------------------------------

class SystemicMetrics:
    """Compute system-wide risk analytics across all institutions.

    Parameters
    ----------
    portfolio_metrics:
        Reusable helper for individual-portfolio calculations.  A new
        instance is created automatically if none is supplied.
    """

    def __init__(self, portfolio_metrics: PortfolioMetrics | None = None) -> None:
        self._pm = portfolio_metrics or PortfolioMetrics()

    # ----- Aggregate system loss ---------------------------------------------

    def compute_system_loss(
        self,
        runs: Sequence[SimulationRun],
    ) -> NDArray[np.float64]:
        r"""L_sys_T = Σ_i L_{i,T}  for each simulation run.

        Returns an array of shape (n_runs,) so that distributional risk
        measures (VaR, ES) can be computed over scenario samples.
        """
        system_losses = np.array(
            [
                sum(ir.terminal_loss for ir in run.institution_results)
                for run in runs
            ],
            dtype=np.float64,
        )
        return system_losses

    # ----- Systemic VaR / ES ------------------------------------------------

    def compute_systemic_var(
        self,
        system_losses: NDArray[np.float64],
        alpha: float = 0.99,
    ) -> float:
        """Systemic VaR at confidence level *alpha*."""
        return self._pm.compute_var(system_losses, alpha)

    def compute_systemic_es(
        self,
        system_losses: NDArray[np.float64],
        alpha: float = 0.99,
    ) -> float:
        """Systemic ES at confidence level *alpha*."""
        return self._pm.compute_es(system_losses, alpha)

    # ----- Amplification ratio -----------------------------------------------

    @staticmethod
    def compute_amplification_ratio(
        runs_with_feedback: Sequence[SimulationRun],
        runs_without_feedback: Sequence[SimulationRun],
    ) -> float:
        """Amp(s) = E[L_sys | feedback] / E[L_sys | no feedback].

        A ratio > 1 quantifies the additional loss attributable to
        fire-sale spirals, margin cascades, and other feedback loops.
        """
        loss_fb = np.array(
            [
                sum(ir.terminal_loss for ir in r.institution_results)
                for r in runs_with_feedback
            ],
            dtype=np.float64,
        )
        loss_no_fb = np.array(
            [
                sum(ir.terminal_loss for ir in r.institution_results)
                for r in runs_without_feedback
            ],
            dtype=np.float64,
        )
        mean_no_fb = float(np.mean(loss_no_fb))
        if mean_no_fb == 0.0:
            return float("inf") if float(np.mean(loss_fb)) > 0 else 1.0
        return float(np.mean(loss_fb)) / mean_no_fb

    # ----- Clustering / simultaneous constraint-binding ----------------------

    @staticmethod
    def compute_clustering(
        runs: Sequence[SimulationRun],
    ) -> dict[str, float]:
        """Statistics on simultaneous constraint-binding across institutions.

        Returns
        -------
        dict with keys:
            mean_binding   – average number of institutions binding
            max_binding    – worst-case simultaneous binding
            binding_rate   – fraction of institutions binding on average
        """
        binding_counts = np.array(
            [
                sum(1 for ir in run.institution_results if ir.constraint_binding)
                for run in runs
            ],
            dtype=np.float64,
        )
        n_institutions = np.array(
            [len(run.institution_results) for run in runs], dtype=np.float64
        )
        with np.errstate(divide="ignore", invalid="ignore"):
            rates = np.where(n_institutions > 0, binding_counts / n_institutions, 0.0)

        return {
            "mean_binding": float(np.mean(binding_counts)),
            "max_binding": int(np.max(binding_counts)) if binding_counts.size else 0,
            "binding_rate": float(np.mean(rates)),
        }

    # ----- Cascade depth -----------------------------------------------------

    @staticmethod
    def compute_cascade_depth(
        runs: Sequence[SimulationRun],
    ) -> dict[str, float]:
        """Number of feedback propagation rounds until convergence.

        Returns mean, max, and median cascade depths across runs.
        """
        depths = np.array(
            [run.propagation_rounds for run in runs], dtype=np.float64
        )
        return {
            "mean_depth": float(np.mean(depths)) if depths.size else 0.0,
            "max_depth": int(np.max(depths)) if depths.size else 0,
            "median_depth": float(np.median(depths)) if depths.size else 0.0,
        }

    # ----- Liquidity shortfall -----------------------------------------------

    @staticmethod
    def compute_liquidity_shortfall(
        runs: Sequence[SimulationRun],
    ) -> dict[str, float]:
        """Aggregate liquidity shortfall across all institutions and runs."""
        shortfalls = np.array(
            [
                sum(ir.liquidity_shortfall for ir in run.institution_results)
                for run in runs
            ],
            dtype=np.float64,
        )
        return {
            "mean_shortfall": float(np.mean(shortfalls)) if shortfalls.size else 0.0,
            "max_shortfall": float(np.max(shortfalls)) if shortfalls.size else 0.0,
            "total_shortfall": float(np.sum(shortfalls)),
        }

    # ----- Forced selling volume ---------------------------------------------

    @staticmethod
    def compute_forced_selling(
        runs: Sequence[SimulationRun],
    ) -> dict[str, float]:
        """Aggregate forced-selling volume driven by margin calls and
        constraint-binding deleveraging.
        """
        volumes = np.array(
            [
                sum(ir.forced_selling_volume for ir in run.institution_results)
                for run in runs
            ],
            dtype=np.float64,
        )
        return {
            "mean_volume": float(np.mean(volumes)) if volumes.size else 0.0,
            "max_volume": float(np.max(volumes)) if volumes.size else 0.0,
            "total_volume": float(np.sum(volumes)),
        }

    # ----- Full summary ------------------------------------------------------

    def summarise(
        self,
        runs_with_feedback: Sequence[SimulationRun],
        runs_without_feedback: Sequence[SimulationRun] | None = None,
        alpha: float = 0.99,
    ) -> SystemicRiskSummary:
        """One-call summary combining all system-level metrics."""
        sys_losses = self.compute_system_loss(runs_with_feedback)
        clustering = self.compute_clustering(runs_with_feedback)
        cascade = self.compute_cascade_depth(runs_with_feedback)
        liq = self.compute_liquidity_shortfall(runs_with_feedback)
        forced = self.compute_forced_selling(runs_with_feedback)

        amp_ratio: float | None = None
        if runs_without_feedback:
            amp_ratio = self.compute_amplification_ratio(
                runs_with_feedback, runs_without_feedback
            )

        all_results = [
            ir
            for run in runs_with_feedback
            for ir in run.institution_results
        ]

        return SystemicRiskSummary(
            aggregate_loss=float(np.mean(sys_losses)) if sys_losses.size else 0.0,
            systemic_var_99=self.compute_systemic_var(sys_losses, alpha),
            systemic_es_99=self.compute_systemic_es(sys_losses, alpha),
            amplification_ratio=amp_ratio,
            num_defaults=sum(1 for ir in all_results if ir.is_defaulted),
            num_constraint_binding=sum(
                1 for ir in all_results if ir.constraint_binding
            ),
            max_simultaneous_binding=int(clustering["max_binding"]),
            cascade_depth=int(cascade["max_depth"]),
            total_liquidity_shortfall=liq["total_shortfall"],
            total_forced_selling=forced["total_volume"],
        )
