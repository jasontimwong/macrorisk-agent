"""Agent population manager.

Creates and manages N heterogeneous ParticipantAgents, aggregates their
order flow, and tracks systemic constraint-binding events for cluster-size
analysis and contagion monitoring.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from numpy.typing import NDArray

from src.agents.participant_agent import (
    AgentParams,
    BindingEvent,
    ParticipantAgent,
    SystemState,
    TriggerType,
)


@dataclass
class PopulationConfig:
    """Configuration for heterogeneous agent initialisation.

    Each list entry describes one agent.  All arrays must have the same
    outer length (``n_agents``).
    """

    n_agents: int
    n_assets: int
    leverage_caps: NDArray[np.float64]       # (n_agents,)
    risk_limits: NDArray[np.float64]         # (n_agents,)
    margin_capacities: NDArray[np.float64]   # (n_agents,)
    liquidity_buffers: NDArray[np.float64]   # (n_agents,)
    initial_weights: NDArray[np.float64]     # (n_agents, n_assets)
    initial_cash: NDArray[np.float64]        # (n_agents,)
    initial_nav: NDArray[np.float64]         # (n_agents,)


@dataclass
class StepResult:
    """Aggregated output of a single population step."""

    aggregate_flow: NDArray[np.float64]   # (n_assets,) signed
    trades: NDArray[np.float64]           # (n_agents, n_assets) per-agent trades
    binding_events: list[BindingEvent]
    cluster_size: int                     # agents with >= 1 binding trigger


class AgentPopulation:
    """Manages a heterogeneous population of ``ParticipantAgent`` instances.

    Parameters
    ----------
    seed : int
        Base random seed.  Agent *i* receives seed = ``seed + i``.
    """

    def __init__(self, seed: int = 42) -> None:
        self._seed = seed
        self._agents: list[ParticipantAgent] = []
        self._n_assets: int = 0
        self._step_count: int = 0

        self._last_aggregate_flow: NDArray[np.float64] = np.empty(0)
        self._last_binding_events: list[BindingEvent] = []
        self._last_cluster_size: int = 0
        self._all_binding_events: list[BindingEvent] = []

    @property
    def n_agents(self) -> int:
        return len(self._agents)

    @property
    def n_assets(self) -> int:
        return self._n_assets

    # ------------------------------------------------------------------
    # Initialisation
    # ------------------------------------------------------------------

    def initialize_from_config(self, portfolios_config: PopulationConfig) -> None:
        """Create agents from a ``PopulationConfig``.

        Parameters
        ----------
        portfolios_config : PopulationConfig
            Must contain matching-length arrays for all per-agent parameters.
        """
        cfg = portfolios_config
        self._n_assets = cfg.n_assets
        self._agents = []

        for i in range(cfg.n_agents):
            params = AgentParams(
                agent_id=i,
                n_assets=cfg.n_assets,
                leverage_cap=float(cfg.leverage_caps[i]),
                risk_limit=float(cfg.risk_limits[i]),
                margin_capacity=float(cfg.margin_capacities[i]),
                liquidity_buffer=float(cfg.liquidity_buffers[i]),
            )
            agent = ParticipantAgent(params, seed=self._seed + i)
            agent.set_portfolio(
                weights=cfg.initial_weights[i],
                cash=float(cfg.initial_cash[i]),
                nav=float(cfg.initial_nav[i]),
            )
            self._agents.append(agent)

        self._last_aggregate_flow = np.zeros(cfg.n_assets, dtype=np.float64)
        self._step_count = 0

    def initialize_from_ranges(
        self,
        n_agents: int,
        n_assets: int,
        leverage_cap_range: Tuple[float, float] = (1.5, 5.0),
        risk_limit_range: Tuple[float, float] = (0.05, 0.15),
        margin_capacity_range: Tuple[float, float] = (0.08, 0.15),
        liquidity_buffer_range: Tuple[float, float] = (0.05, 0.20),
    ) -> None:
        """Create agents with parameters sampled uniformly from ranges.

        Portfolio weights are initialised to equal-weight long-only
        positions scaled so that initial leverage is just below each
        agent's cap.
        """
        rng = np.random.default_rng(self._seed)

        lev_caps = rng.uniform(*leverage_cap_range, size=n_agents)
        risk_lims = rng.uniform(*risk_limit_range, size=n_agents)
        margin_caps = rng.uniform(*margin_capacity_range, size=n_agents)
        liq_bufs = rng.uniform(*liquidity_buffer_range, size=n_agents)

        weights = np.empty((n_agents, n_assets), dtype=np.float64)
        for i in range(n_agents):
            w = rng.dirichlet(np.ones(n_assets))
            w *= lev_caps[i] * 0.8  # start at 80 % of leverage cap
            weights[i] = w

        cfg = PopulationConfig(
            n_agents=n_agents,
            n_assets=n_assets,
            leverage_caps=lev_caps,
            risk_limits=risk_lims,
            margin_capacities=margin_caps,
            liquidity_buffers=liq_bufs,
            initial_weights=weights,
            initial_cash=rng.uniform(0.05, 0.20, size=n_agents),
            initial_nav=np.ones(n_agents),
        )
        self.initialize_from_config(cfg)

    # ------------------------------------------------------------------
    # Simulation step
    # ------------------------------------------------------------------

    def step(
        self,
        system_state: SystemState,
        scenario: Optional[Dict[str, Any]] = None,
    ) -> StepResult:
        """Advance all agents by one time step.

        Each agent evaluates its trigger cascade and produces a trade
        vector.  Results are aggregated into a population-level order
        flow.

        Parameters
        ----------
        system_state : SystemState
        scenario : dict, optional
            Extra scenario metadata forwarded to each agent.

        Returns
        -------
        StepResult
        """
        n = self._n_assets
        trades = np.zeros((self.n_agents, n), dtype=np.float64)
        binding_events: list[BindingEvent] = []
        binding_agents = 0

        for i, agent in enumerate(self._agents):
            trade = agent.compute_action(system_state, scenario)
            trades[i] = trade

            step_events = [
                e for e in agent.binding_history
                if e.timestamp == self._step_count
            ]
            binding_events.extend(step_events)
            if step_events:
                binding_agents += 1

        aggregate_flow = trades.sum(axis=0)

        self._last_aggregate_flow = aggregate_flow
        self._last_binding_events = binding_events
        self._last_cluster_size = binding_agents
        self._all_binding_events.extend(binding_events)
        self._step_count += 1

        return StepResult(
            aggregate_flow=aggregate_flow,
            trades=trades,
            binding_events=binding_events,
            cluster_size=binding_agents,
        )

    # ------------------------------------------------------------------
    # Accessors
    # ------------------------------------------------------------------

    def get_aggregate_flow(self) -> NDArray[np.float64]:
        """Return the most recent aggregate order flow q_t = sum_i u_{i,t}."""
        return self._last_aggregate_flow.copy()

    def get_binding_events(
        self,
        trigger_type: Optional[TriggerType] = None,
    ) -> list[BindingEvent]:
        """Return binding events, optionally filtered by trigger type.

        Parameters
        ----------
        trigger_type : TriggerType, optional
            If provided, only events of this type are returned.
        """
        events = self._all_binding_events
        if trigger_type is not None:
            events = [e for e in events if e.trigger == trigger_type]
        return events

    def get_cluster_size(self) -> int:
        """Number of agents with at least one binding constraint in the
        most recent step (simultaneous constraint-binding count)."""
        return self._last_cluster_size

    def get_cluster_size_history(self) -> list[int]:
        """Compute per-step cluster sizes from the full binding event log.

        Returns
        -------
        sizes : list[int]
            ``sizes[t]`` = number of distinct agents that had a binding
            event at step *t*.
        """
        if not self._all_binding_events:
            return []
        max_t = max(e.timestamp for e in self._all_binding_events) + 1
        sizes = [0] * max_t
        for t in range(max_t):
            agents_at_t = {
                e.agent_id for e in self._all_binding_events if e.timestamp == t
            }
            sizes[t] = len(agents_at_t)
        return sizes

    def get_agent(self, agent_id: int) -> ParticipantAgent:
        """Access an individual agent by ID."""
        if agent_id < 0 or agent_id >= self.n_agents:
            raise IndexError(
                f"agent_id {agent_id} out of range [0, {self.n_agents})"
            )
        return self._agents[agent_id]

    def get_portfolio_summary(self) -> Dict[str, NDArray[np.float64]]:
        """Return a summary of all agent portfolios.

        Returns
        -------
        dict with keys ``weights``, ``leverage``, ``var``, ``cash``,
        each of shape (n_agents,) or (n_agents, n_assets).
        """
        n = self.n_agents
        m = self._n_assets
        weights = np.empty((n, m), dtype=np.float64)
        leverage = np.empty(n, dtype=np.float64)
        var = np.empty(n, dtype=np.float64)
        cash = np.empty(n, dtype=np.float64)

        for i, agent in enumerate(self._agents):
            pf = agent.portfolio
            weights[i] = pf.weights
            leverage[i] = pf.leverage
            var[i] = pf.var
            cash[i] = pf.cash

        return {
            "weights": weights,
            "leverage": leverage,
            "var": var,
            "cash": cash,
        }

    def reset(self) -> None:
        """Clear all agents and internal state."""
        self._agents = []
        self._n_assets = 0
        self._step_count = 0
        self._last_aggregate_flow = np.empty(0)
        self._last_binding_events = []
        self._last_cluster_size = 0
        self._all_binding_events = []
