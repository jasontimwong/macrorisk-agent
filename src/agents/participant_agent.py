"""Participant Agent implementation (Algorithm 3).

Each agent holds a portfolio across N assets and reacts to system state via
a priority-ordered trigger cascade:

    T1 (Leverage) > T2 (Margin) > T3 (Risk / VaR) > T4 (Liquidity)

When a trigger fires, the agent executes the corresponding subroutine
(Deleverage, MeetMargin, ReduceRisk, RaiseLiquidity) and stops—lower-
priority triggers are only evaluated if higher ones do not bind.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from numpy.typing import NDArray


class TriggerType(Enum):
    """Priority-ordered constraint triggers."""

    LEVERAGE = auto()    # T1: highest priority
    MARGIN = auto()      # T2
    RISK_VAR = auto()    # T3
    LIQUIDITY = auto()   # T4: lowest priority


@dataclass
class AgentParams:
    """Static configuration for a single participant agent."""

    agent_id: int
    n_assets: int
    leverage_cap: float = 3.0
    risk_limit: float = 0.10          # maximum portfolio VaR (as fraction of NAV)
    margin_capacity: float = 0.12     # capital-ratio threshold for margin
    liquidity_buffer: float = 0.10    # minimum cash / liquid-asset ratio
    deleverage_urgency: float = 0.5   # fraction of excess to cut per step
    margin_urgency: float = 1.0       # fraction of margin gap to fill per step


@dataclass
class PortfolioState:
    """Mutable portfolio snapshot for a single agent."""

    weights: NDArray[np.float64]       # (n_assets,) portfolio weight per asset
    cash: float = 0.0                  # cash or liquid reserve
    nav: float = 1.0                   # net asset value (normalised)
    leverage: float = 1.0              # gross leverage = sum(|w|)
    margin_used: float = 0.0          # current margin usage
    var: float = 0.0                   # current portfolio VaR


@dataclass
class SystemState:
    """Market / simulation state visible to the agent at time *t*."""

    prices: NDArray[np.float64]                  # (n_assets,)
    factor_state: NDArray[np.float64]            # (n_factors,)
    spreads: NDArray[np.float64]                 # (n_assets,) bid-ask
    depths: NDArray[np.float64]                  # (n_assets,) market depth
    covariance: NDArray[np.float64]              # (n_assets, n_assets)
    margin_rates: Optional[NDArray[np.float64]] = None  # (n_assets,)
    risk_free_rate: float = 0.0


@dataclass
class BindingEvent:
    """Record of a constraint that bound and the action taken."""

    agent_id: int
    trigger: TriggerType
    timestamp: int
    excess: float         # how far above / below the threshold
    trade: NDArray[np.float64]  # signed trade vector (negative = sell)


class ParticipantAgent:
    """Single heterogeneous participant in the agent-based simulation.

    Parameters
    ----------
    params : AgentParams
        Static agent configuration.
    seed : int
        Per-agent RNG seed (used only if stochastic tie-breaking is needed).
    """

    def __init__(self, params: AgentParams, seed: int = 42) -> None:
        self.params = params
        self._rng = np.random.default_rng(seed)
        self._n = params.n_assets

        self.portfolio = PortfolioState(
            weights=np.zeros(self._n, dtype=np.float64),
        )
        self._binding_history: list[BindingEvent] = []
        self._timestamp: int = 0

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def set_portfolio(
        self,
        weights: NDArray[np.float64],
        cash: float = 0.0,
        nav: float = 1.0,
    ) -> None:
        """Initialise or reset the agent's portfolio."""
        w = np.asarray(weights, dtype=np.float64)
        if w.shape[0] != self._n:
            raise ValueError(f"Expected {self._n} weights, got {w.shape[0]}")
        self.portfolio.weights = w.copy()
        self.portfolio.cash = cash
        self.portfolio.nav = nav
        self._update_leverage()

    def compute_action(
        self,
        system_state: SystemState,
        scenario: Optional[Dict[str, Any]] = None,
    ) -> NDArray[np.float64]:
        """Evaluate triggers and return a signed trade vector.

        Parameters
        ----------
        system_state : SystemState
        scenario : dict, optional
            Extra scenario metadata (unused in base implementation).

        Returns
        -------
        trade : ndarray, shape (n_assets,)
            Signed trade in weight-space (negative = sell).
        """
        self._update_risk_metrics(system_state)
        triggers = self.check_triggers()

        trade = np.zeros(self._n, dtype=np.float64)

        for trigger in triggers:
            if trigger == TriggerType.LEVERAGE:
                trade = self.deleverage(system_state)
            elif trigger == TriggerType.MARGIN:
                trade = self.meet_margin(system_state)
            elif trigger == TriggerType.RISK_VAR:
                trade = self.reduce_risk(system_state)
            elif trigger == TriggerType.LIQUIDITY:
                trade = self.raise_liquidity(system_state)

            if np.any(trade != 0):
                self._binding_history.append(BindingEvent(
                    agent_id=self.params.agent_id,
                    trigger=trigger,
                    timestamp=self._timestamp,
                    excess=self._trigger_excess(trigger),
                    trade=trade.copy(),
                ))
                break  # highest-priority binding trigger wins

        self._apply_trade(trade, system_state)
        self._timestamp += 1
        return trade

    def check_triggers(self) -> List[TriggerType]:
        """Return list of currently binding triggers, in priority order."""
        binding: list[TriggerType] = []
        p = self.params
        pf = self.portfolio

        if pf.leverage > p.leverage_cap:
            binding.append(TriggerType.LEVERAGE)
        if pf.margin_used > p.margin_capacity * pf.nav:
            binding.append(TriggerType.MARGIN)
        if pf.var > p.risk_limit * pf.nav:
            binding.append(TriggerType.RISK_VAR)

        liquid_ratio = pf.cash / max(pf.nav, 1e-12)
        if liquid_ratio < p.liquidity_buffer:
            binding.append(TriggerType.LIQUIDITY)

        return binding

    # ------------------------------------------------------------------
    # Subroutines
    # ------------------------------------------------------------------

    def deleverage(self, ss: SystemState) -> NDArray[np.float64]:
        """T1 subroutine: sell proportional to w[a] * l_t[a]^{-1},
        prioritising assets with the highest VaR contribution."""
        excess_lev = self.portfolio.leverage - self.params.leverage_cap
        if excess_lev <= 0:
            return np.zeros(self._n, dtype=np.float64)

        w = self.portfolio.weights
        abs_w = np.abs(w)
        safe_depth = np.maximum(ss.depths, 1e-12)

        # Marginal VaR contribution as priority signal
        marginal_var = self._marginal_var(w, ss.covariance)
        priority = marginal_var / safe_depth  # illiquid + high-VaR first? No—sell liquid first
        # Paper: sell proportional to w[a] * l_t[a]^{-1} with high VaR first
        liquidity_score = 1.0 / np.maximum(ss.spreads, 1e-12)
        sell_score = abs_w * marginal_var

        sell_score_safe = sell_score / max(sell_score.sum(), 1e-12)

        target_reduction = self.params.deleverage_urgency * excess_lev
        trade = -np.sign(w) * sell_score_safe * target_reduction

        return trade

    def meet_margin(self, ss: SystemState) -> NDArray[np.float64]:
        """T2 subroutine: liquidate minimal-cost portfolio slice to
        cover the margin gap."""
        margin_gap = self.portfolio.margin_used - self.params.margin_capacity * self.portfolio.nav
        if margin_gap <= 0:
            return np.zeros(self._n, dtype=np.float64)

        w = self.portfolio.weights
        abs_w = np.abs(w)

        # Cost = spread + impact proxy; sell cheapest-to-liquidate first
        cost_per_unit = ss.spreads + self._kappa_proxy(ss)
        cost_per_unit = np.maximum(cost_per_unit, 1e-12)

        # Sort assets by cost ascending—sell cheapest first
        order = np.argsort(cost_per_unit)
        trade = np.zeros(self._n, dtype=np.float64)
        remaining = margin_gap * self.params.margin_urgency

        for a in order:
            if remaining <= 0:
                break
            sell_amount = min(abs_w[a], remaining / max(cost_per_unit[a], 1e-12))
            trade[a] = -np.sign(w[a]) * sell_amount
            remaining -= sell_amount * cost_per_unit[a]

        return trade

    def reduce_risk(self, ss: SystemState) -> NDArray[np.float64]:
        """T3 subroutine: reduce exposure to factors with highest
        marginal VaR contribution."""
        var_excess = self.portfolio.var - self.params.risk_limit * self.portfolio.nav
        if var_excess <= 0:
            return np.zeros(self._n, dtype=np.float64)

        w = self.portfolio.weights
        marginal_var = self._marginal_var(w, ss.covariance)

        # Reduce positions proportional to marginal VaR
        total_mv = marginal_var.sum()
        if total_mv < 1e-15:
            return np.zeros(self._n, dtype=np.float64)

        reduction_frac = min(var_excess / max(self.portfolio.var, 1e-12), 1.0)
        proportions = marginal_var / total_mv
        trade = -np.sign(w) * np.abs(w) * proportions * reduction_frac

        return trade

    def raise_liquidity(self, ss: SystemState) -> NDArray[np.float64]:
        """T4 subroutine: sell liquid assets first (smallest bid-ask
        spreads) to rebuild the cash buffer."""
        liquid_ratio = self.portfolio.cash / max(self.portfolio.nav, 1e-12)
        shortfall = self.params.liquidity_buffer - liquid_ratio
        if shortfall <= 0:
            return np.zeros(self._n, dtype=np.float64)

        cash_needed = shortfall * self.portfolio.nav
        w = self.portfolio.weights
        abs_w = np.abs(w)

        # Sell most-liquid assets first (smallest spread)
        order = np.argsort(ss.spreads)
        trade = np.zeros(self._n, dtype=np.float64)
        remaining = cash_needed

        for a in order:
            if remaining <= 0:
                break
            sellable = abs_w[a] * self.portfolio.nav
            sell_value = min(sellable, remaining)
            if self.portfolio.nav > 1e-12:
                trade[a] = -np.sign(w[a]) * sell_value / self.portfolio.nav
            remaining -= sell_value

        return trade

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _update_risk_metrics(self, ss: SystemState) -> None:
        """Recompute leverage, margin, and VaR from current portfolio and
        market state."""
        w = self.portfolio.weights
        self._update_leverage()

        # Margin usage: sum of margin_rate * |w| * nav
        if ss.margin_rates is not None:
            self.portfolio.margin_used = float(
                (ss.margin_rates * np.abs(w)).sum() * self.portfolio.nav
            )
        else:
            self.portfolio.margin_used = float(
                np.abs(w).sum() * self.portfolio.nav * 0.1
            )

        # Parametric VaR at 99 % (1-day, normal approx)
        port_var = float(w @ ss.covariance @ w)
        if port_var > 0:
            self.portfolio.var = 2.326 * np.sqrt(port_var) * self.portfolio.nav
        else:
            self.portfolio.var = 0.0

    def _update_leverage(self) -> None:
        self.portfolio.leverage = float(np.abs(self.portfolio.weights).sum())

    def _apply_trade(self, trade: NDArray[np.float64], ss: SystemState) -> None:
        """Update portfolio weights and cash after a trade."""
        cost = float((np.abs(trade) * ss.spreads * 0.5).sum() * self.portfolio.nav)
        self.portfolio.weights += trade
        self.portfolio.cash += float(-trade.sum()) * self.portfolio.nav - cost
        self._update_leverage()

    def _trigger_excess(self, trigger: TriggerType) -> float:
        """How far the trigger is above its threshold."""
        p = self.params
        pf = self.portfolio
        if trigger == TriggerType.LEVERAGE:
            return pf.leverage - p.leverage_cap
        if trigger == TriggerType.MARGIN:
            return pf.margin_used - p.margin_capacity * pf.nav
        if trigger == TriggerType.RISK_VAR:
            return pf.var - p.risk_limit * pf.nav
        if trigger == TriggerType.LIQUIDITY:
            return p.liquidity_buffer - pf.cash / max(pf.nav, 1e-12)
        return 0.0

    @staticmethod
    def _marginal_var(
        w: NDArray[np.float64],
        cov: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        """Marginal VaR contribution per asset: (Cov @ w) / sqrt(w'Cov w)."""
        cov_w = cov @ w
        port_var = float(w @ cov_w)
        if port_var <= 0:
            return np.abs(w)
        return np.abs(cov_w) / np.sqrt(port_var)

    @staticmethod
    def _kappa_proxy(ss: SystemState) -> NDArray[np.float64]:
        """Simple price-impact cost proxy: 1 / depth."""
        return 1.0 / np.maximum(ss.depths, 1e-12)

    @property
    def binding_history(self) -> list[BindingEvent]:
        return list(self._binding_history)
