"""Validation gates for the Scenario Agent (Definitions 1-4).

Three deterministic validation gates and a hallucination detector:

  Gate 1 – **Schema completeness** (Definition 1):
      All required fields present, correct types, non-empty ranges.

  Gate 2 – **Plausibility** (Definition 2):
      Terminal shocks within the 99th-percentile of historical data.

  Gate 3 – **Consistency** (Definition 3):
      Risk-off coherence rules C1-C4.

  Hallucination detection (Definition 4):
      Flags claims not grounded in the retrieved evidence set.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Gate result container
# ---------------------------------------------------------------------------


@dataclass
class GateResult:
    """Outcome of a single validation gate."""

    passed: bool
    errors: list[str] = field(default_factory=list)

    def __bool__(self) -> bool:
        return self.passed

    def __repr__(self) -> str:
        status = "PASS" if self.passed else "FAIL"
        return f"GateResult({status}, errors={self.errors})"


# ---------------------------------------------------------------------------
# Required schema structure and types
# ---------------------------------------------------------------------------

REQUIRED_FACTOR_SHOCKS = {
    "equity", "rates", "credit_spread", "fx", "commodity", "volatility"
}

REQUIRED_SHOCK_FIELDS = {"terminal_pct", "terminal_bps", "path_speed"}
VALID_PATH_SPEEDS = {"fast", "moderate", "slow"}
VALID_SEVERITY_LABELS = {"mild", "moderate", "severe", "extreme"}

_PCT_FACTORS = {"equity", "fx", "commodity", "volatility"}
_BPS_FACTORS = {"rates", "credit_spread"}


# ---------------------------------------------------------------------------
# Gate 1: Schema completeness (Definition 1)
# ---------------------------------------------------------------------------


class GateSchema:
    """Check that the constraint schema contains all required fields with
    correct types and non-degenerate ranges."""

    def validate(self, schema: dict[str, Any]) -> GateResult:
        errors: list[str] = []

        if "factor_shocks" not in schema:
            errors.append("Missing top-level key: factor_shocks")
        else:
            self._check_factor_shocks(schema["factor_shocks"], errors)

        if "correlation_overrides" not in schema:
            errors.append("Missing top-level key: correlation_overrides")
        else:
            self._check_correlation_block(schema["correlation_overrides"], errors)

        if "liquidity" not in schema:
            errors.append("Missing top-level key: liquidity")
        else:
            self._check_liquidity(schema["liquidity"], errors)

        if "horizon_days" not in schema:
            errors.append("Missing top-level key: horizon_days")
        elif not isinstance(schema["horizon_days"], int) or schema["horizon_days"] <= 0:
            errors.append("horizon_days must be a positive integer")

        if "severity_label" in schema:
            if schema["severity_label"] not in VALID_SEVERITY_LABELS:
                errors.append(
                    f"severity_label must be one of {VALID_SEVERITY_LABELS}, "
                    f"got '{schema['severity_label']}'"
                )

        return GateResult(passed=len(errors) == 0, errors=errors)

    # ---- internal checks ------------------------------------------------

    @staticmethod
    def _check_factor_shocks(
        shocks: dict[str, Any], errors: list[str]
    ) -> None:
        for factor in REQUIRED_FACTOR_SHOCKS:
            if factor not in shocks:
                errors.append(f"Missing factor shock: {factor}")
                continue

            entry = shocks[factor]
            if not isinstance(entry, dict):
                errors.append(f"factor_shocks.{factor} must be a dict")
                continue

            if factor in _PCT_FACTORS:
                val = entry.get("terminal_pct")
                if val is None:
                    errors.append(f"factor_shocks.{factor} missing terminal_pct")
                elif not isinstance(val, (int, float)):
                    errors.append(f"factor_shocks.{factor}.terminal_pct must be numeric")
            elif factor in _BPS_FACTORS:
                val = entry.get("terminal_bps")
                if val is None:
                    errors.append(f"factor_shocks.{factor} missing terminal_bps")
                elif not isinstance(val, (int, float)):
                    errors.append(f"factor_shocks.{factor}.terminal_bps must be numeric")

            speed = entry.get("path_speed")
            if speed is None:
                errors.append(f"factor_shocks.{factor} missing path_speed")
            elif speed not in VALID_PATH_SPEEDS:
                errors.append(
                    f"factor_shocks.{factor}.path_speed must be one of "
                    f"{VALID_PATH_SPEEDS}, got '{speed}'"
                )

    @staticmethod
    def _check_correlation_block(
        block: dict[str, Any], errors: list[str]
    ) -> None:
        matrix = block.get("matrix")
        if matrix is None:
            errors.append("correlation_overrides missing 'matrix'")
        elif not isinstance(matrix, list):
            errors.append("correlation_overrides.matrix must be a list of lists")

        factors = block.get("factors")
        if factors is None:
            errors.append("correlation_overrides missing 'factors'")
        elif not isinstance(factors, list) or not all(
            isinstance(f, str) for f in factors
        ):
            errors.append("correlation_overrides.factors must be a list of strings")

    @staticmethod
    def _check_liquidity(liq: dict[str, Any], errors: list[str]) -> None:
        for key in ("bid_ask_multiplier", "depth_multiplier", "funding_spread_bps"):
            val = liq.get(key)
            if val is None:
                errors.append(f"liquidity missing '{key}'")
            elif not isinstance(val, (int, float)):
                errors.append(f"liquidity.{key} must be numeric")

        bam = liq.get("bid_ask_multiplier")
        if isinstance(bam, (int, float)) and bam < 1.0:
            errors.append("liquidity.bid_ask_multiplier must be >= 1.0")

        dm = liq.get("depth_multiplier")
        if isinstance(dm, (int, float)) and not (0.0 <= dm <= 1.0):
            errors.append("liquidity.depth_multiplier must be in [0, 1]")

        fsb = liq.get("funding_spread_bps")
        if isinstance(fsb, (int, float)) and fsb < 0:
            errors.append("liquidity.funding_spread_bps must be >= 0")


# ---------------------------------------------------------------------------
# Gate 2: Plausibility (Definition 2)
# ---------------------------------------------------------------------------

# Default 99th-percentile historical bounds (absolute values).
# These can be overridden via constructor.
_DEFAULT_HISTORICAL_99P: dict[str, dict[str, float]] = {
    "equity": {"terminal_pct": 60.0},
    "rates": {"terminal_bps": 500.0},
    "credit_spread": {"terminal_bps": 800.0},
    "fx": {"terminal_pct": 40.0},
    "commodity": {"terminal_pct": 70.0},
    "volatility": {"terminal_pct": 300.0},
}


class GatePlausibility:
    """Check that terminal shocks are within the 99th percentile of
    historical observations (Definition 2).

    Parameters
    ----------
    historical_bounds:
        Mapping ``factor -> {field: max_abs_value}``.  Falls back to
        built-in defaults if not supplied.
    """

    def __init__(
        self,
        historical_bounds: dict[str, dict[str, float]] | None = None,
    ) -> None:
        self._bounds = historical_bounds or _DEFAULT_HISTORICAL_99P

    def validate(self, schema: dict[str, Any]) -> GateResult:
        errors: list[str] = []
        shocks = schema.get("factor_shocks", {})

        for factor, limits in self._bounds.items():
            entry = shocks.get(factor)
            if entry is None:
                continue

            for fld, max_abs in limits.items():
                val = entry.get(fld)
                if val is None:
                    continue
                if abs(val) > max_abs:
                    errors.append(
                        f"factor_shocks.{factor}.{fld} = {val} exceeds "
                        f"99th-percentile bound (±{max_abs})"
                    )

        return GateResult(passed=len(errors) == 0, errors=errors)


# ---------------------------------------------------------------------------
# Gate 3: Consistency — risk-off coherence rules C1-C4 (Definition 3)
# ---------------------------------------------------------------------------


class GateConsistency:
    """Enforce risk-off coherence rules C1-C4.

    C1: equity shock < -15 % ⇒ volatility shock > 0
    C2: credit spread shock > 100 bps ⇒ depth_multiplier < 0.9
    C3: correlation matrix is positive semi-definite
    C4: path speed constraints internally consistent with terminal shocks
    """

    def validate(self, schema: dict[str, Any]) -> GateResult:
        errors: list[str] = []

        shocks = schema.get("factor_shocks", {})
        liquidity = schema.get("liquidity", {})
        corr_block = schema.get("correlation_overrides", {})

        self._check_c1(shocks, errors)
        self._check_c2(shocks, liquidity, errors)
        self._check_c3(corr_block, errors)
        self._check_c4(shocks, errors)

        return GateResult(passed=len(errors) == 0, errors=errors)

    # ---- C1 ------------------------------------------------------------

    @staticmethod
    def _check_c1(shocks: dict[str, Any], errors: list[str]) -> None:
        equity = shocks.get("equity", {})
        vol = shocks.get("volatility", {})

        eq_val = equity.get("terminal_pct")
        vol_val = vol.get("terminal_pct")

        if eq_val is not None and vol_val is not None:
            if eq_val < -15.0 and vol_val <= 0.0:
                errors.append(
                    f"[C1] equity shock ({eq_val}%) < -15% but volatility "
                    f"shock ({vol_val}%) is not positive"
                )

    # ---- C2 ------------------------------------------------------------

    @staticmethod
    def _check_c2(
        shocks: dict[str, Any],
        liquidity: dict[str, Any],
        errors: list[str],
    ) -> None:
        cs = shocks.get("credit_spread", {})
        cs_val = cs.get("terminal_bps")
        depth = liquidity.get("depth_multiplier")

        if cs_val is not None and depth is not None:
            if cs_val > 100.0 and depth >= 0.9:
                errors.append(
                    f"[C2] credit spread ({cs_val} bps) > 100 bps but "
                    f"depth_multiplier ({depth}) is not < 0.9"
                )

    # ---- C3 ------------------------------------------------------------

    @staticmethod
    def _check_c3(corr_block: dict[str, Any], errors: list[str]) -> None:
        matrix = corr_block.get("matrix")
        if matrix is None:
            return

        try:
            arr = np.array(matrix, dtype=float)
        except (ValueError, TypeError):
            errors.append("[C3] correlation matrix contains non-numeric values")
            return

        if arr.ndim != 2 or arr.shape[0] != arr.shape[1]:
            errors.append("[C3] correlation matrix is not square")
            return

        if not np.allclose(arr, arr.T, atol=1e-8):
            errors.append("[C3] correlation matrix is not symmetric")
            return

        eigenvalues = np.linalg.eigvalsh(arr)
        if np.any(eigenvalues < -1e-8):
            errors.append(
                f"[C3] correlation matrix is not positive definite "
                f"(min eigenvalue = {eigenvalues.min():.6f})"
            )

    # ---- C4 ------------------------------------------------------------

    @staticmethod
    def _check_c4(shocks: dict[str, Any], errors: list[str]) -> None:
        """Path speed should be directionally consistent with shock magnitude.

        Large shocks (|terminal| in top quartile of the absolute range) paired
        with a ``slow`` path speed is flagged as inconsistent, and vice-versa
        small shocks with ``fast`` path speed.
        """
        magnitude_thresholds = {
            "equity": ("terminal_pct", 30.0),
            "rates": ("terminal_bps", 200.0),
            "credit_spread": ("terminal_bps", 400.0),
            "fx": ("terminal_pct", 20.0),
            "commodity": ("terminal_pct", 35.0),
            "volatility": ("terminal_pct", 100.0),
        }

        for factor, (fld, large_threshold) in magnitude_thresholds.items():
            entry = shocks.get(factor)
            if entry is None:
                continue
            val = entry.get(fld)
            speed = entry.get("path_speed")
            if val is None or speed is None:
                continue

            is_large = abs(val) >= large_threshold
            is_small = abs(val) < large_threshold * 0.25

            if is_large and speed == "slow":
                errors.append(
                    f"[C4] factor_shocks.{factor}: large shock ({val}) "
                    f"inconsistent with slow path speed"
                )
            if is_small and speed == "fast":
                errors.append(
                    f"[C4] factor_shocks.{factor}: small shock ({val}) "
                    f"inconsistent with fast path speed"
                )


# ---------------------------------------------------------------------------
# Hallucination detection (Definition 4)
# ---------------------------------------------------------------------------


class HallucinationDetector:
    """Flag numerical claims in the generated schema that are not grounded
    in any retrieved evidence fragment (Definition 4).

    Strategy: for every terminal shock value in the schema, check whether
    at least one evidence fragment mentions a value within a tolerance band.
    """

    def __init__(self, tolerance_pct: float = 50.0) -> None:
        """
        Parameters
        ----------
        tolerance_pct:
            Percentage tolerance for matching.  A schema value *v* is
            considered grounded if any evidence fragment contains a number
            *e* such that ``|v - e| / max(|e|, 1) <= tolerance_pct / 100``.
        """
        self._tolerance = tolerance_pct / 100.0

    def detect(
        self,
        schema: dict[str, Any],
        evidence_texts: Sequence[str],
    ) -> GateResult:
        """Return a ``GateResult`` listing ungrounded claims."""
        errors: list[str] = []
        evidence_numbers = self._extract_numbers_from_texts(evidence_texts)

        shocks = schema.get("factor_shocks", {})
        for factor, entry in shocks.items():
            if not isinstance(entry, dict):
                continue
            for fld in ("terminal_pct", "terminal_bps"):
                val = entry.get(fld)
                if val is None or not isinstance(val, (int, float)):
                    continue
                if not self._is_grounded(val, evidence_numbers):
                    errors.append(
                        f"Possible hallucination: factor_shocks.{factor}.{fld}"
                        f" = {val} has no close match in evidence"
                    )

        return GateResult(passed=len(errors) == 0, errors=errors)

    def _is_grounded(self, value: float, evidence_numbers: set[float]) -> bool:
        for ev in evidence_numbers:
            denom = max(abs(ev), 1.0)
            if abs(value - ev) / denom <= self._tolerance:
                return True
        return False

    @staticmethod
    def _extract_numbers_from_texts(texts: Sequence[str]) -> set[float]:
        """Extract all numeric tokens from a collection of text strings."""
        import re

        numbers: set[float] = set()
        pattern = re.compile(r"-?\d+(?:\.\d+)?")
        for text in texts:
            for match in pattern.finditer(text):
                try:
                    numbers.add(float(match.group()))
                except ValueError:
                    continue
        return numbers


# ---------------------------------------------------------------------------
# Composite validator (runs all gates in sequence)
# ---------------------------------------------------------------------------


class ScenarioValidator:
    """Run all three validation gates and (optionally) hallucination
    detection in sequence, collecting all errors.

    Parameters
    ----------
    historical_bounds:
        Forwarded to :class:`GatePlausibility`.
    enable_hallucination_check:
        If ``True`` the hallucination detector is also run.
    """

    def __init__(
        self,
        historical_bounds: dict[str, dict[str, float]] | None = None,
        enable_hallucination_check: bool = True,
    ) -> None:
        self.gate_schema = GateSchema()
        self.gate_plausibility = GatePlausibility(historical_bounds)
        self.gate_consistency = GateConsistency()
        self.hallucination_detector = HallucinationDetector()
        self._check_hallucinations = enable_hallucination_check

    def validate(
        self,
        schema: dict[str, Any],
        evidence_texts: Sequence[str] | None = None,
    ) -> GateResult:
        """Run gates 1-3 (and optionally Definition 4) on *schema*.

        Returns a single aggregated :class:`GateResult`.
        """
        all_errors: list[str] = []

        for gate_name, gate in [
            ("GateSchema", self.gate_schema),
            ("GatePlausibility", self.gate_plausibility),
            ("GateConsistency", self.gate_consistency),
        ]:
            result = gate.validate(schema)
            if not result.passed:
                logger.debug("%s FAILED: %s", gate_name, result.errors)
                all_errors.extend(result.errors)

        if self._check_hallucinations and evidence_texts:
            h_result = self.hallucination_detector.detect(schema, evidence_texts)
            if not h_result.passed:
                logger.debug("HallucinationDetector: %s", h_result.errors)
                all_errors.extend(h_result.errors)

        return GateResult(passed=len(all_errors) == 0, errors=all_errors)
