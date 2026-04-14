"""Liquidity state engine implementing Equations 6-8 of the paper.

Tracks per-asset price impact, bid-ask spread, and market depth as they
co-evolve with aggregate order flow and scenario-driven multipliers.

    impact_t(a) = kappa * |q_t(a)| / depth_t(a)                          (Eq 6)
    spread_{t+1}(a) = spread_t(a) * exp(eta_s * |q_t(a)| / depth_t(a))
                       * omega_s_spread                                   (Eq 7)
    depth_{t+1}(a) = depth_t(a) * exp(-eta_d * |q_t(a)| / V_t_mkt)
                       * omega_s_depth                                    (Eq 8)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional

import numpy as np
from numpy.typing import NDArray


@dataclass
class LiquidityState:
    """Snapshot of per-asset liquidity variables at a single time step."""

    spread: NDArray[np.float64]        # (n_assets,) bid-ask spread
    depth: NDArray[np.float64]         # (n_assets,) available depth (shares/$ volume)
    impact: NDArray[np.float64]        # (n_assets,) most recent price impact
    timestamp: int = 0


@dataclass
class LiquidityScenarioParams:
    """Scenario-driven multipliers applied each step.

    ``omega_spread`` and ``omega_depth`` can be scalars (applied uniformly)
    or arrays of shape (n_assets,).
    """

    omega_spread: float | NDArray[np.float64] = 1.0
    omega_depth: float | NDArray[np.float64] = 1.0


class LiquidityEngine:
    """Per-asset liquidity dynamics engine.

    Parameters
    ----------
    kappa : float
        Price-impact coefficient (Eq 6).
    eta_s : float
        Spread elasticity to order-flow imbalance (Eq 7).
    eta_d : float
        Depth elasticity to order-flow imbalance (Eq 8).
    min_depth : float
        Floor on depth to prevent division by zero / numerical blow-up.
    min_spread : float
        Floor on spread (e.g. one tick).
    max_spread : float
        Ceiling on spread to cap extreme blow-out.
    """

    def __init__(
        self,
        kappa: float = 0.1,
        eta_s: float = 0.5,
        eta_d: float = 0.3,
        min_depth: float = 1e-6,
        min_spread: float = 1e-6,
        max_spread: float = 1.0,
    ) -> None:
        self._kappa = kappa
        self._eta_s = eta_s
        self._eta_d = eta_d
        self._min_depth = min_depth
        self._min_spread = min_spread
        self._max_spread = max_spread

        self._state: Optional[LiquidityState] = None
        self._n_assets: int = 0
        self._history: list[LiquidityState] = []

    @property
    def n_assets(self) -> int:
        return self._n_assets

    # ------------------------------------------------------------------
    # Initialization
    # ------------------------------------------------------------------

    def initialize(self, initial_state: Dict[str, Any]) -> LiquidityState:
        """Set the starting liquidity state.

        Parameters
        ----------
        initial_state : dict
            Must contain keys ``spread`` and ``depth``, each array-like of
            shape (n_assets,).  Optionally ``market_volume`` for the
            reference market volume V_mkt used in Eq 8.

        Returns
        -------
        LiquidityState
        """
        spread = np.asarray(initial_state["spread"], dtype=np.float64)
        depth = np.asarray(initial_state["depth"], dtype=np.float64)

        if spread.shape != depth.shape:
            raise ValueError(
                f"spread shape {spread.shape} != depth shape {depth.shape}"
            )

        self._n_assets = spread.shape[0]
        self._market_volume = float(
            initial_state.get("market_volume", depth.sum())
        )

        self._state = LiquidityState(
            spread=spread.copy(),
            depth=np.maximum(depth.copy(), self._min_depth),
            impact=np.zeros(self._n_assets, dtype=np.float64),
            timestamp=0,
        )
        self._history = [self._state]
        return self._state

    # ------------------------------------------------------------------
    # Step update
    # ------------------------------------------------------------------

    def update(
        self,
        order_flow: NDArray[np.float64],
        factor_state: Optional[NDArray[np.float64]] = None,
        scenario_constraints: Optional[LiquidityScenarioParams] = None,
    ) -> LiquidityState:
        """Advance liquidity state by one time step.

        Parameters
        ----------
        order_flow : ndarray, shape (n_assets,)
            Aggregate signed order flow q_t(a).  Positive = buy pressure.
        factor_state : ndarray, optional
            Current factor-level state (unused in base equations; available
            for extensions that couple factor moves to depth/spread).
        scenario_constraints : LiquidityScenarioParams, optional
            Scenario multipliers omega_s_spread and omega_s_depth.

        Returns
        -------
        LiquidityState
            Updated liquidity snapshot at t+1.
        """
        if self._state is None:
            raise RuntimeError("Engine not initialized.  Call initialize() first.")

        q = np.asarray(order_flow, dtype=np.float64)
        if q.shape[0] != self._n_assets:
            raise ValueError(
                f"order_flow length {q.shape[0]} != n_assets {self._n_assets}"
            )

        sc = scenario_constraints or LiquidityScenarioParams()
        omega_spread = np.asarray(sc.omega_spread, dtype=np.float64)
        omega_depth = np.asarray(sc.omega_depth, dtype=np.float64)

        abs_q = np.abs(q)
        safe_depth = np.maximum(self._state.depth, self._min_depth)
        safe_v_mkt = max(self._market_volume, self._min_depth)

        # Eq 6: price impact
        impact = self._kappa * abs_q / safe_depth

        # Eq 7: spread evolution
        spread_new = (
            self._state.spread
            * np.exp(self._eta_s * abs_q / safe_depth)
            * omega_spread
        )
        spread_new = np.clip(spread_new, self._min_spread, self._max_spread)

        # Eq 8: depth evolution
        depth_new = (
            self._state.depth
            * np.exp(-self._eta_d * abs_q / safe_v_mkt)
            * omega_depth
        )
        depth_new = np.maximum(depth_new, self._min_depth)

        self._market_volume = float(depth_new.sum())

        self._state = LiquidityState(
            spread=spread_new,
            depth=depth_new,
            impact=impact,
            timestamp=self._state.timestamp + 1,
        )
        self._history.append(self._state)
        return self._state

    # ------------------------------------------------------------------
    # Accessors
    # ------------------------------------------------------------------

    def get_state(self) -> LiquidityState:
        """Return the current liquidity snapshot."""
        if self._state is None:
            raise RuntimeError("Engine not initialized.  Call initialize() first.")
        return self._state

    def get_history(self) -> list[LiquidityState]:
        """Return full history of liquidity states (including t=0)."""
        return list(self._history)

    def get_total_impact(self) -> float:
        """Sum of current per-asset price impacts."""
        if self._state is None:
            return 0.0
        return float(self._state.impact.sum())

    def get_effective_spreads(self) -> NDArray[np.float64]:
        """Current bid-ask spreads (convenience alias)."""
        return self.get_state().spread.copy()

    def reset(self) -> None:
        """Clear internal state so the engine can be re-initialized."""
        self._state = None
        self._n_assets = 0
        self._history = []
