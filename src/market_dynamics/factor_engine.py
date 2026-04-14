"""Scenario-conditioned factor path simulation engine.

Implements the two-regime (normal + stress) factor evolution model:

    x_{t+1} = mu_s(t, x_t) + Sigma_s(t, x_t) * epsilon_{t+1}

with accept/reject conditional simulation and constraint repair to
enforce scenario constraints from Omega_s (terminal shocks, path bounds,
speed limits, dependence adjustments).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from numpy.typing import NDArray


@dataclass
class RegimeParams:
    """Calibrated parameters for a single regime (normal or stress)."""

    mu: NDArray[np.float64]          # (n_factors,) long-run drift
    phi: NDArray[np.float64]         # (n_factors, n_factors) mean-reversion / AR(1) matrix
    sigma: NDArray[np.float64]       # (n_factors,) conditional vol vector
    corr: NDArray[np.float64]        # (n_factors, n_factors) correlation matrix
    correlation_lift: float = 0.0    # additive lift applied during stress


@dataclass
class ScenarioConstraints:
    """Constraint set Omega_s extracted from a validated scenario."""

    terminal_shocks: Optional[NDArray[np.float64]] = None   # (n_factors,)
    terminal_tol: float = 0.05
    path_lower: Optional[NDArray[np.float64]] = None        # (horizon, n_factors)
    path_upper: Optional[NDArray[np.float64]] = None        # (horizon, n_factors)
    speed_limit: Optional[float] = None                     # max abs step per factor per day
    correlation_lift: float = 0.0                            # dependence adjustment under stress


@dataclass
class CalibrationResult:
    """Container for calibration outputs."""

    normal: RegimeParams
    stress: RegimeParams
    regime_probs: NDArray[np.float64]  # (T,) smoothed regime probabilities
    n_factors: int = 0


class FactorEngine:
    """Two-regime factor path simulator with scenario constraint enforcement.

    Parameters
    ----------
    seed : int
        Random seed for reproducibility.
    max_accept_reject_iter : int
        Maximum iterations in the accept/reject loop before falling back
        to deterministic repair.
    volatility_scaling : float
        Multiplicative scaling applied to stress-regime volatility.
    """

    def __init__(
        self,
        seed: int = 42,
        max_accept_reject_iter: int = 2_000,
        volatility_scaling: float = 1.5,
    ) -> None:
        self._seed = seed
        self._rng = np.random.default_rng(seed)
        self._max_ar_iter = max_accept_reject_iter
        self._vol_scaling = volatility_scaling

        self._calibration: Optional[CalibrationResult] = None

    @property
    def n_factors(self) -> int:
        if self._calibration is None:
            raise RuntimeError("Engine not calibrated. Call calibrate() first.")
        return self._calibration.n_factors

    # ------------------------------------------------------------------
    # Calibration
    # ------------------------------------------------------------------

    def calibrate(
        self,
        historical_data: NDArray[np.float64],
        stress_quantile: float = 0.10,
    ) -> CalibrationResult:
        """Calibrate normal and stress regimes from historical factor returns.

        Uses a simple quantile-based regime split: observations where the
        cross-sectional average return falls below the ``stress_quantile``
        percentile are labelled *stress*; the rest are *normal*.  For each
        regime we estimate an AR(1) model with full correlation structure.

        Parameters
        ----------
        historical_data : ndarray, shape (T, n_factors)
            Historical factor return matrix.
        stress_quantile : float
            Percentile threshold (0-1) for classifying a day as *stress*.

        Returns
        -------
        CalibrationResult
        """
        data = np.asarray(historical_data, dtype=np.float64)
        if data.ndim == 1:
            data = data.reshape(-1, 1)
        T, n_factors = data.shape

        avg_return = data.mean(axis=1)
        threshold = np.quantile(avg_return, stress_quantile)
        stress_mask = avg_return <= threshold

        regime_probs = stress_mask.astype(np.float64)

        normal_params = self._fit_regime(data, ~stress_mask)
        stress_params = self._fit_regime(data, stress_mask)
        stress_params.sigma *= self._vol_scaling

        self._calibration = CalibrationResult(
            normal=normal_params,
            stress=stress_params,
            regime_probs=regime_probs,
            n_factors=n_factors,
        )
        return self._calibration

    def _fit_regime(
        self,
        data: NDArray[np.float64],
        mask: NDArray[np.bool_],
    ) -> RegimeParams:
        """Fit AR(1) + correlation model to a regime subset."""
        subset = data[mask]
        if len(subset) < 2:
            n = data.shape[1]
            return RegimeParams(
                mu=np.zeros(n),
                phi=np.eye(n) * 0.95,
                sigma=np.ones(n) * 0.01,
                corr=np.eye(n),
            )

        mu = subset.mean(axis=0)
        sigma = subset.std(axis=0, ddof=1)
        sigma = np.where(sigma < 1e-12, 1e-12, sigma)

        # AR(1) coefficient via OLS on lagged returns
        n = data.shape[1]
        phi = np.zeros((n, n))
        y = subset[1:]
        x = subset[:-1]
        if len(y) > n:
            # OLS: phi = (X'X)^{-1} X'Y  — diagonal only for stability
            for j in range(n):
                denom = (x[:, j] ** 2).sum()
                if denom > 1e-15:
                    phi[j, j] = (x[:, j] * y[:, j]).sum() / denom
                else:
                    phi[j, j] = 0.95
        else:
            np.fill_diagonal(phi, 0.95)

        corr = np.corrcoef(subset, rowvar=False)
        corr = np.nan_to_num(corr, nan=0.0)
        np.fill_diagonal(corr, 1.0)

        return RegimeParams(mu=mu, phi=phi, sigma=sigma, corr=corr)

    # ------------------------------------------------------------------
    # Simulation
    # ------------------------------------------------------------------

    def simulate_paths(
        self,
        scenario_constraints: ScenarioConstraints,
        n_paths: int = 1_000,
        horizon: int = 21,
        x0: Optional[NDArray[np.float64]] = None,
    ) -> NDArray[np.float64]:
        """Simulate scenario-conditioned factor paths.

        Parameters
        ----------
        scenario_constraints : ScenarioConstraints
            Constraint set Omega_s for the target scenario.
        n_paths : int
            Number of Monte-Carlo paths.
        horizon : int
            Simulation horizon (trading days).
        x0 : ndarray, shape (n_factors,), optional
            Initial factor state.  Defaults to zero.

        Returns
        -------
        paths : ndarray, shape (n_paths, horizon + 1, n_factors)
            Simulated factor paths including t=0.
        """
        if self._calibration is None:
            raise RuntimeError("Engine not calibrated. Call calibrate() first.")

        cal = self._calibration
        n = cal.n_factors
        if x0 is None:
            x0 = np.zeros(n)

        stress_corr = self._lift_correlation(
            cal.stress.corr,
            scenario_constraints.correlation_lift,
        )
        chol_normal = self._safe_cholesky(cal.normal.corr)
        chol_stress = self._safe_cholesky(stress_corr)

        paths = np.empty((n_paths, horizon + 1, n), dtype=np.float64)
        paths[:, 0, :] = x0

        accepted = 0
        total_attempts = 0

        while accepted < n_paths and total_attempts < n_paths * self._max_ar_iter:
            batch = min(n_paths - accepted, max(256, n_paths))
            candidate = self._generate_raw_paths(
                x0, batch, horizon, cal, chol_normal, chol_stress,
            )
            total_attempts += batch

            valid_mask = self._check_constraints(candidate, scenario_constraints)
            n_valid = int(valid_mask.sum())

            if n_valid > 0:
                take = min(n_valid, n_paths - accepted)
                paths[accepted : accepted + take] = candidate[valid_mask][:take]
                accepted += take

        if accepted < n_paths:
            shortfall = n_paths - accepted
            raw = self._generate_raw_paths(
                x0, shortfall, horizon, cal, chol_normal, chol_stress,
            )
            repaired = self.enforce_constraints(raw, scenario_constraints)
            paths[accepted:] = repaired

        return paths

    def _generate_raw_paths(
        self,
        x0: NDArray[np.float64],
        n_paths: int,
        horizon: int,
        cal: CalibrationResult,
        chol_normal: NDArray[np.float64],
        chol_stress: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        """Generate unconstrained paths using the two-regime model."""
        n = cal.n_factors
        paths = np.empty((n_paths, horizon + 1, n), dtype=np.float64)
        paths[:, 0, :] = x0

        stress_frac = cal.regime_probs.mean()

        for t in range(horizon):
            eps = self._rng.standard_normal((n_paths, n))

            regime_draw = self._rng.random(n_paths)
            is_stress = regime_draw < stress_frac

            # Normal regime step
            mu_n = cal.normal.mu + (cal.normal.phi @ paths[:, t, :].T).T
            innov_n = (chol_normal @ eps.T).T * cal.normal.sigma

            # Stress regime step
            mu_s = cal.stress.mu + (cal.stress.phi @ paths[:, t, :].T).T
            innov_s = (chol_stress @ eps.T).T * cal.stress.sigma

            stress_3d = is_stress[:, np.newaxis]
            mu = np.where(stress_3d, mu_s, mu_n)
            innov = np.where(stress_3d, innov_s, innov_n)

            paths[:, t + 1, :] = mu + innov

        return paths

    # ------------------------------------------------------------------
    # Constraint enforcement
    # ------------------------------------------------------------------

    def enforce_constraints(
        self,
        paths: NDArray[np.float64],
        constraints: ScenarioConstraints,
    ) -> NDArray[np.float64]:
        """Deterministic repair of paths that violate scenario constraints.

        Applies (in order): speed-limit clipping, path-bound clamping,
        and terminal-shock nudging via Brownian bridge adjustment.

        Parameters
        ----------
        paths : ndarray, shape (n_paths, horizon+1, n_factors)
        constraints : ScenarioConstraints

        Returns
        -------
        repaired : ndarray, same shape as *paths*
        """
        repaired = paths.copy()
        n_paths, steps, n = repaired.shape
        horizon = steps - 1

        # 1. Speed-limit clipping
        if constraints.speed_limit is not None:
            for t in range(1, steps):
                delta = repaired[:, t, :] - repaired[:, t - 1, :]
                clipped = np.clip(delta, -constraints.speed_limit, constraints.speed_limit)
                repaired[:, t, :] = repaired[:, t - 1, :] + clipped

        # 2. Path-bound clamping
        if constraints.path_lower is not None:
            for t in range(1, steps):
                idx = min(t - 1, len(constraints.path_lower) - 1)
                repaired[:, t, :] = np.maximum(repaired[:, t, :], constraints.path_lower[idx])
        if constraints.path_upper is not None:
            for t in range(1, steps):
                idx = min(t - 1, len(constraints.path_upper) - 1)
                repaired[:, t, :] = np.minimum(repaired[:, t, :], constraints.path_upper[idx])

        # 3. Terminal-shock nudge via Brownian-bridge shift
        if constraints.terminal_shocks is not None:
            target = constraints.terminal_shocks
            actual_terminal = repaired[:, -1, :]
            gap = target[np.newaxis, :] - actual_terminal  # (n_paths, n)
            for t in range(1, steps):
                frac = t / horizon
                repaired[:, t, :] += frac * gap

        return repaired

    def _check_constraints(
        self,
        paths: NDArray[np.float64],
        constraints: ScenarioConstraints,
    ) -> NDArray[np.bool_]:
        """Return boolean mask of paths satisfying all constraints."""
        n_paths = paths.shape[0]
        valid = np.ones(n_paths, dtype=bool)

        if constraints.terminal_shocks is not None:
            terminal = paths[:, -1, :]
            target = constraints.terminal_shocks[np.newaxis, :]
            within_tol = np.all(
                np.abs(terminal - target) <= constraints.terminal_tol, axis=1,
            )
            valid &= within_tol

        if constraints.path_lower is not None:
            steps = min(paths.shape[1] - 1, len(constraints.path_lower))
            for t in range(steps):
                valid &= np.all(paths[:, t + 1, :] >= constraints.path_lower[t], axis=1)

        if constraints.path_upper is not None:
            steps = min(paths.shape[1] - 1, len(constraints.path_upper))
            for t in range(steps):
                valid &= np.all(paths[:, t + 1, :] <= constraints.path_upper[t], axis=1)

        if constraints.speed_limit is not None:
            diffs = np.abs(np.diff(paths, axis=1))
            max_step = diffs.max(axis=(1, 2))
            valid &= max_step <= constraints.speed_limit

        return valid

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _lift_correlation(
        corr: NDArray[np.float64],
        lift: float,
    ) -> NDArray[np.float64]:
        """Increase off-diagonal correlations by *lift*, clamping to [-1, 1]."""
        if lift == 0.0:
            return corr.copy()
        lifted = corr + lift * (1.0 - np.eye(corr.shape[0]))
        lifted = np.clip(lifted, -1.0, 1.0)
        np.fill_diagonal(lifted, 1.0)
        return lifted

    @staticmethod
    def _safe_cholesky(corr: NDArray[np.float64]) -> NDArray[np.float64]:
        """Cholesky decomposition with nearest-PD fallback."""
        try:
            return np.linalg.cholesky(corr)
        except np.linalg.LinAlgError:
            eigvals, eigvecs = np.linalg.eigh(corr)
            eigvals = np.maximum(eigvals, 1e-8)
            fixed = eigvecs @ np.diag(eigvals) @ eigvecs.T
            d_inv = np.diag(1.0 / np.sqrt(np.diag(fixed)))
            fixed = d_inv @ fixed @ d_inv
            np.fill_diagonal(fixed, 1.0)
            return np.linalg.cholesky(fixed)
