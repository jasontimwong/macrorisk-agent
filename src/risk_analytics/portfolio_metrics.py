"""Portfolio-level risk metrics (Algorithm outputs).

Implements terminal-loss computation, Value-at-Risk, Expected Shortfall,
maximum drawdown, and factor/asset attribution of losses for individual
portfolios within the MacroRisk-Agent simulation framework.

Mathematical definitions
------------------------
- Terminal loss:          L_{i,T} = V_{i,0} - V_{i,T}
- VaR_α(L_{i,T}):        inf{ l : P(L_{i,T} ≤ l) ≥ α }
- ES_α(L_{i,T}):         E[ L_{i,T} | L_{i,T} ≥ VaR_α ]
- Maximum drawdown:       max_{0≤s≤t≤T} (V_s - V_t) / V_s
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Data models
# ---------------------------------------------------------------------------

class PortfolioState(BaseModel):
    """Snapshot of a portfolio at a single time step."""

    time_step: int
    portfolio_value: float
    asset_values: dict[str, float] = Field(default_factory=dict)
    factor_exposures: dict[str, float] = Field(default_factory=dict)


class AttributionResult(BaseModel):
    """Breakdown of losses by contributing factor or asset."""

    factor_contributions: dict[str, float] = Field(
        default_factory=dict,
        description="Signed P&L contribution per risk factor",
    )
    asset_contributions: dict[str, float] = Field(
        default_factory=dict,
        description="Signed P&L contribution per asset",
    )
    residual: float = Field(
        0.0,
        description="Unexplained portion (interaction / higher-order terms)",
    )


class RiskMetricsSummary(BaseModel):
    """Aggregated risk numbers for a single portfolio."""

    terminal_loss: float
    var_99: float
    es_99: float
    max_drawdown: float
    pnl_trajectory: list[float]
    attribution: AttributionResult | None = None


# ---------------------------------------------------------------------------
# Core computation class
# ---------------------------------------------------------------------------

class PortfolioMetrics:
    """Compute portfolio-level risk analytics.

    All array-returning helpers operate on plain NumPy arrays so they can
    be called independently of the Pydantic models when used inside the
    simulation hot-loop.
    """

    # ----- P&L / loss helpers ------------------------------------------------

    @staticmethod
    def compute_loss_trajectory(
        portfolio_states: Sequence[PortfolioState],
    ) -> NDArray[np.float64]:
        """Return the cumulative-loss trajectory L_{i,t} = V_{i,0} − V_{i,t}.

        Parameters
        ----------
        portfolio_states:
            Chronologically ordered snapshots.  The first entry is treated
            as time-0 (the reference value).

        Returns
        -------
        losses : ndarray of shape (T+1,)
            Non-negative values indicate losses relative to the initial
            portfolio value.
        """
        if len(portfolio_states) < 2:
            raise ValueError("Need at least two states (t=0, t=1) to compute losses")

        values = np.array(
            [s.portfolio_value for s in portfolio_states], dtype=np.float64
        )
        v0 = values[0]
        return v0 - values

    # ----- Value-at-Risk -----------------------------------------------------

    @staticmethod
    def compute_var(
        losses: NDArray[np.float64],
        alpha: float = 0.99,
    ) -> float:
        r"""Empirical VaR_α  =  inf{ l : P(L ≤ l) ≥ α }.

        For a finite sample this is the α-quantile of the loss distribution.
        """
        if not 0.0 < alpha < 1.0:
            raise ValueError(f"alpha must be in (0, 1), got {alpha}")
        return float(np.quantile(losses, alpha))

    # ----- Expected Shortfall ------------------------------------------------

    @staticmethod
    def compute_es(
        losses: NDArray[np.float64],
        alpha: float = 0.99,
    ) -> float:
        r"""Empirical ES_α  =  E[ L | L ≥ VaR_α ].

        Tail conditional expectation above the VaR threshold.
        """
        if not 0.0 < alpha < 1.0:
            raise ValueError(f"alpha must be in (0, 1), got {alpha}")
        var = float(np.quantile(losses, alpha))
        tail = losses[losses >= var]
        if tail.size == 0:
            return var
        return float(np.mean(tail))

    # ----- Maximum Drawdown --------------------------------------------------

    @staticmethod
    def compute_drawdown(values: NDArray[np.float64]) -> float:
        """Peak-to-trough maximum drawdown expressed as a fraction in [0, 1].

        Parameters
        ----------
        values:
            Time series of portfolio values (not losses).
        """
        if values.size < 2:
            return 0.0
        running_max = np.maximum.accumulate(values)
        with np.errstate(divide="ignore", invalid="ignore"):
            drawdowns = np.where(
                running_max > 0,
                (running_max - values) / running_max,
                0.0,
            )
        return float(np.max(drawdowns))

    # ----- Factor / asset attribution ----------------------------------------

    @staticmethod
    def compute_attribution(
        losses: NDArray[np.float64],
        factor_changes: dict[str, NDArray[np.float64]],
    ) -> AttributionResult:
        """Linear (Euler) decomposition of losses onto factor changes.

        Uses ordinary least-squares to attribute each period's P&L to the
        contemporaneous change in each risk factor.  The residual captures
        interaction effects and non-linearities.

        Parameters
        ----------
        losses:
            Per-period incremental losses of shape (T,).
        factor_changes:
            Mapping from factor name to an array of shape (T,) with the
            per-period factor movements.
        """
        if not factor_changes:
            return AttributionResult(residual=float(np.sum(losses)))

        factor_names = list(factor_changes.keys())
        X = np.column_stack([factor_changes[f] for f in factor_names])

        coeffs, residuals, _, _ = np.linalg.lstsq(X, losses, rcond=None)

        contributions: dict[str, float] = {}
        for name, coeff in zip(factor_names, coeffs):
            contributions[name] = float(coeff * np.sum(factor_changes[name]))

        total_attributed = sum(contributions.values())
        residual = float(np.sum(losses)) - total_attributed

        return AttributionResult(
            factor_contributions=contributions,
            residual=residual,
        )

    # ----- Convenience: full summary -----------------------------------------

    def summarise(
        self,
        portfolio_states: Sequence[PortfolioState],
        factor_changes: dict[str, NDArray[np.float64]] | None = None,
        alpha: float = 0.99,
    ) -> RiskMetricsSummary:
        """One-call summary combining all portfolio-level metrics."""
        loss_traj = self.compute_loss_trajectory(portfolio_states)
        values = np.array(
            [s.portfolio_value for s in portfolio_states], dtype=np.float64
        )
        incremental_losses = np.diff(loss_traj)

        attribution = None
        if factor_changes is not None and incremental_losses.size > 0:
            attribution = self.compute_attribution(incremental_losses, factor_changes)

        return RiskMetricsSummary(
            terminal_loss=float(loss_traj[-1]),
            var_99=self.compute_var(loss_traj[1:], alpha),
            es_99=self.compute_es(loss_traj[1:], alpha),
            max_drawdown=self.compute_drawdown(values),
            pnl_trajectory=(-loss_traj).tolist(),
            attribution=attribution,
        )
