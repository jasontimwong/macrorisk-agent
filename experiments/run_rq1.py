#!/usr/bin/env python3
"""RQ1: Scenario Generation Quality and Coverage (Suite B).

500 generation attempts across 5 random seeds.  Evaluates the
ScenarioArchitect pipeline on pass-rate, plausibility, coherence,
evidence traceability, schema compliance, and generation speed.

Includes ablation studies (No-RAG, No-Gates, No-Schema, No-Refinement,
No-Evidence-Linking) and robustness tests under distribution shift.

Usage
-----
    python experiments/run_rq1.py
    python experiments/run_rq1.py --seeds 42 43 --output-dir results/rq1
    python experiments/run_rq1.py --use-cached --config config/default_config.yaml
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import sys
import time
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import yaml
from tqdm import tqdm

# ---------------------------------------------------------------------------
# Path setup — allow running from repo root without pip install
# ---------------------------------------------------------------------------
_REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT))

from src.scenario_agent.generation import ScenarioArchitect, ScenarioArtefact, ScenarioConfig
from src.scenario_agent.retrieval import EvidenceRetriever
from src.scenario_agent.validation_gates import (
    GateConsistency,
    GatePlausibility,
    GateSchema,
    HallucinationDetector,
    ScenarioValidator,
)

logger = logging.getLogger("rq1")

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
DEFAULT_SEEDS = [42, 43, 44, 45, 46]
ATTEMPTS_PER_SEED = 100
GOVERNANCE_CONSTRAINTS = (
    "Generate a severe macro-financial stress scenario suitable for "
    "a diversified multi-asset portfolio with equity, credit, rates, "
    "FX, and commodity exposures.  The scenario must be plausible under "
    "historical 99th-percentile bounds and internally coherent."
)
ROBUSTNESS_QUERIES: dict[str, str] = {
    "novel_assets": (
        "Stress scenario involving novel digital assets and tokenised "
        "real-world assets that do not appear in historical crisis data."
    ),
    "emerging_market": (
        "Severe emerging-market contagion originating from a sovereign "
        "default in a frontier economy, propagating through carry-trade "
        "unwinds and commodity-linked FX channels."
    ),
    "crypto": (
        "Crypto winter scenario with stablecoin de-peg, DeFi protocol "
        "cascading liquidations, and contagion to traditional finance "
        "via leveraged crypto-linked ETFs."
    ),
    "climate": (
        "Abrupt climate-transition scenario with sudden carbon tax, "
        "stranded asset write-downs in the energy sector, and repricing "
        "of physical climate risk in real-estate and insurance portfolios."
    ),
    "geopolitical": (
        "Geopolitical shock: large-scale trade embargo between major "
        "economic blocs leading to supply-chain disruption, rare-earth "
        "scarcity, and simultaneous currency interventions."
    ),
}
ABLATION_CONFIGS: dict[str, dict[str, Any]] = {
    "full_pipeline": {},
    "no_rag": {"disable_rag": True},
    "no_gates": {"disable_gates": True},
    "no_schema": {"disable_schema_template": True},
    "no_refinement": {"max_repair_attempts": 0},
    "no_evidence_linking": {"disable_hallucination_check": True},
}

MECHANISM_TAGS = [
    "endogenous_liquidity", "margin_procyclicality", "collective_selling",
    "overlapping_holdings", "cross_asset_contagion", "funding_spiral",
]


# ---------------------------------------------------------------------------
# Result containers
# ---------------------------------------------------------------------------
@dataclass
class GenerationAttempt:
    seed: int
    attempt_idx: int
    passed_gate: bool
    passed_schema: bool
    passed_plausibility: bool
    passed_consistency: bool
    passed_hallucination: bool
    evidence_traced: bool
    schema_compliant: bool
    generation_time_s: float
    repair_count: int
    scenario_id: str | None = None
    error: str | None = None
    ablation: str = "full_pipeline"
    query_label: str = "default"
    severity_label: str | None = None
    factor_shocks: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _load_config(config_path: Path) -> dict[str, Any]:
    with open(config_path) as f:
        return yaml.safe_load(f)


def _build_retriever(cfg: dict[str, Any], crisis_dir: Path) -> EvidenceRetriever:
    rcfg = cfg.get("retrieval", {})
    retriever = EvidenceRetriever(
        embedding_model=cfg.get("llm", {}).get("embedding_model", "text-embedding-3-small"),
        top_k=rcfg.get("top_k", 20),
        lambda_mmr=rcfg.get("mmr_lambda", 0.7),
        top_n_rerank=rcfg.get("rerank_top_n", 5),
    )
    retriever.build_index(document_dir=crisis_dir)
    return retriever


def _build_validator(
    cfg: dict[str, Any],
    *,
    disable_gates: bool = False,
    disable_hallucination_check: bool = False,
) -> ScenarioValidator:
    if disable_gates:
        return _NoOpValidator()
    return ScenarioValidator(
        enable_hallucination_check=not disable_hallucination_check,
    )


class _NoOpValidator(ScenarioValidator):
    """Validator that always passes — used for the no-gates ablation."""

    def __init__(self) -> None:
        super().__init__(enable_hallucination_check=False)

    def validate(self, schema, evidence_texts=None):  # type: ignore[override]
        from src.scenario_agent.validation_gates import GateResult
        return GateResult(passed=True)


class _NoOpRetriever:
    """Fake retriever returning empty evidence — for the no-RAG ablation."""

    def retrieve(self, query: str):  # type: ignore[override]
        return []

    @staticmethod
    def format_evidence(fragments, *, include_scores: bool = True) -> str:  # type: ignore[override]
        return ""


def _try_load_cached(cache_dir: Path, key: str) -> ScenarioArtefact | None:
    fp = cache_dir / f"{key}.json"
    if not fp.exists():
        return None
    try:
        data = json.loads(fp.read_text())
        from src.scenario_agent.validation_gates import GateResult
        return ScenarioArtefact(
            scenario_id=data["scenario_id"],
            narrative=data.get("narrative", ""),
            constraint_schema=data.get("constraint_schema", {}),
            narrative_hash=data.get("narrative_hash", ""),
            schema_hash=data.get("schema_hash", ""),
            evidence_ids=data.get("evidence_ids", []),
            repair_count=data.get("repair_count", 0),
            validation_result=GateResult(
                passed=data.get("validation_passed", True),
                errors=data.get("validation_errors", []),
            ),
            created_at=data.get("created_at", 0.0),
        )
    except Exception as exc:
        logger.debug("Cache miss for %s: %s", key, exc)
        return None


def _cache_key(seed: int, idx: int, ablation: str, query_label: str) -> str:
    raw = f"{seed}:{idx}:{ablation}:{query_label}"
    return hashlib.md5(raw.encode()).hexdigest()[:16]


def _validate_individually(
    schema: dict[str, Any],
    evidence_texts: Sequence[str] | None,
) -> dict[str, bool]:
    gs = GateSchema()
    gp = GatePlausibility()
    gc = GateConsistency()
    hd = HallucinationDetector()
    return {
        "schema": gs.validate(schema).passed,
        "plausibility": gp.validate(schema).passed,
        "consistency": gc.validate(schema).passed,
        "hallucination": (
            hd.detect(schema, evidence_texts).passed
            if evidence_texts else True
        ),
    }


# ---------------------------------------------------------------------------
# Core experiment runner
# ---------------------------------------------------------------------------
def run_generation_experiment(
    architect: ScenarioArchitect,
    seeds: list[int],
    attempts_per_seed: int,
    *,
    cache_dir: Path | None = None,
    use_cached: bool = False,
    ablation: str = "full_pipeline",
    query_label: str = "default",
    query: str | None = None,
) -> list[GenerationAttempt]:
    results: list[GenerationAttempt] = []
    governance = query or GOVERNANCE_CONSTRAINTS
    total = len(seeds) * attempts_per_seed

    with tqdm(total=total, desc=f"[{ablation}|{query_label}]", unit="gen") as pbar:
        for seed in seeds:
            np.random.seed(seed)
            for idx in range(attempts_per_seed):
                cache_k = _cache_key(seed, idx, ablation, query_label)
                artefact: ScenarioArtefact | None = None
                gen_time = 0.0

                if use_cached and cache_dir:
                    artefact = _try_load_cached(cache_dir, cache_k)

                if artefact is None:
                    t0 = time.perf_counter()
                    try:
                        artefact = architect.generate(
                            governance, query=query
                        )
                        gen_time = time.perf_counter() - t0
                    except Exception as exc:
                        gen_time = time.perf_counter() - t0
                        results.append(GenerationAttempt(
                            seed=seed, attempt_idx=idx,
                            passed_gate=False, passed_schema=False,
                            passed_plausibility=False, passed_consistency=False,
                            passed_hallucination=False, evidence_traced=False,
                            schema_compliant=False, generation_time_s=gen_time,
                            repair_count=0, error=str(exc),
                            ablation=ablation, query_label=query_label,
                        ))
                        pbar.update(1)
                        continue

                if artefact is None:
                    results.append(GenerationAttempt(
                        seed=seed, attempt_idx=idx,
                        passed_gate=False, passed_schema=False,
                        passed_plausibility=False, passed_consistency=False,
                        passed_hallucination=False, evidence_traced=False,
                        schema_compliant=False, generation_time_s=gen_time,
                        repair_count=0, error="generation_returned_none",
                        ablation=ablation, query_label=query_label,
                    ))
                    pbar.update(1)
                    continue

                gate_detail = _validate_individually(
                    artefact.constraint_schema,
                    None,
                )
                evidence_traced = len(artefact.evidence_ids) > 0
                schema = artefact.constraint_schema
                severity = schema.get("severity_label")
                shocks = schema.get("factor_shocks", {})

                results.append(GenerationAttempt(
                    seed=seed, attempt_idx=idx,
                    passed_gate=artefact.validation_result.passed,
                    passed_schema=gate_detail["schema"],
                    passed_plausibility=gate_detail["plausibility"],
                    passed_consistency=gate_detail["consistency"],
                    passed_hallucination=gate_detail["hallucination"],
                    evidence_traced=evidence_traced,
                    schema_compliant=gate_detail["schema"],
                    generation_time_s=gen_time,
                    repair_count=artefact.repair_count,
                    scenario_id=artefact.scenario_id,
                    ablation=ablation, query_label=query_label,
                    severity_label=severity,
                    factor_shocks=shocks,
                ))
                pbar.update(1)

    return results


# ---------------------------------------------------------------------------
# Metric computation
# ---------------------------------------------------------------------------
def compute_rq1_metrics(attempts: list[GenerationAttempt]) -> dict[str, float]:
    n = len(attempts)
    if n == 0:
        return {}
    valid = [a for a in attempts if a.error is None]
    n_valid = len(valid)

    pass_gate = sum(1 for a in attempts if a.passed_gate) / n * 100
    plausible_strict = sum(
        1 for a in valid
        if a.passed_plausibility and a.passed_consistency
    ) / max(n_valid, 1) * 100
    coherence = sum(1 for a in valid if a.passed_consistency) / max(n_valid, 1) * 100
    evidence_trace = sum(1 for a in valid if a.evidence_traced) / max(n_valid, 1) * 100
    schema_comply = sum(1 for a in valid if a.schema_compliant) / max(n_valid, 1) * 100
    traceability = sum(
        1 for a in valid
        if a.evidence_traced and a.passed_hallucination
    ) / max(n_valid, 1) * 100
    avg_time = np.mean([a.generation_time_s for a in valid]) if valid else 0.0
    invalid_rate = sum(1 for a in attempts if a.error is not None) / n * 100

    return {
        "Pass@Gate (%)": round(pass_gate, 2),
        "Plausible@Strict (%)": round(plausible_strict, 2),
        "Coherence (%)": round(coherence, 2),
        "Evidence traceability (%)": round(evidence_trace, 2),
        "Schema compliance (%)": round(schema_comply, 2),
        "Traceability (%)": round(traceability, 2),
        "Generation time (s)": round(float(avg_time), 3),
        "Invalid rate (%)": round(invalid_rate, 2),
        "N": n,
    }


# ---------------------------------------------------------------------------
# Coverage analysis
# ---------------------------------------------------------------------------
def compute_coverage_analysis(attempts: list[GenerationAttempt]) -> dict[str, Any]:
    valid = [a for a in attempts if a.passed_gate and a.factor_shocks]
    if not valid:
        return {"note": "no valid scenarios for coverage analysis"}

    equity_shocks = [
        a.factor_shocks.get("equity", {}).get("terminal_pct", 0.0)
        for a in valid
    ]
    credit_shocks = [
        a.factor_shocks.get("credit_spread", {}).get("terminal_bps", 0.0)
        for a in valid
    ]

    eq_arr = np.array(equity_shocks)
    cr_arr = np.array(credit_shocks)

    bins_eq = np.histogram(eq_arr, bins=10)[0]
    bins_cr = np.histogram(cr_arr, bins=10)[0]

    non_empty_eq = int(np.sum(bins_eq > 0))
    non_empty_cr = int(np.sum(bins_cr > 0))

    tail_5 = float(np.percentile(eq_arr, 5)) if eq_arr.size else 0.0
    tail_95 = float(np.percentile(eq_arr, 95)) if eq_arr.size else 0.0
    tail_coverage = abs(tail_95 - tail_5)

    unique_ids = set(a.scenario_id for a in valid if a.scenario_id)
    severity_counts: dict[str, int] = defaultdict(int)
    for a in valid:
        sev = a.severity_label or "unknown"
        severity_counts[sev] += 1

    speed_set: set[str] = set()
    for a in valid:
        for factor_data in a.factor_shocks.values():
            if isinstance(factor_data, dict):
                spd = factor_data.get("path_speed")
                if spd:
                    speed_set.add(spd)

    mechanism_coverage: dict[str, int] = defaultdict(int)
    for a in valid:
        schema = a.factor_shocks
        for tag in MECHANISM_TAGS:
            if any(tag.lower() in str(v).lower() for v in schema.values()):
                mechanism_coverage[tag] += 1

    return {
        "total_valid": len(valid),
        "unique_scenarios": len(unique_ids),
        "equity_bins_covered": f"{non_empty_eq}/10",
        "credit_bins_covered": f"{non_empty_cr}/10",
        "equity_tail_5pct": round(tail_5, 2),
        "equity_tail_95pct": round(tail_95, 2),
        "tail_coverage_range": round(tail_coverage, 2),
        "severity_distribution": dict(severity_counts),
        "path_speed_diversity": sorted(speed_set),
        "mechanism_coverage": dict(mechanism_coverage),
    }


# ---------------------------------------------------------------------------
# Table printing
# ---------------------------------------------------------------------------
def print_table(title: str, metrics: dict[str, Any]) -> None:
    print(f"\n{'='*60}")
    print(f"  {title}")
    print(f"{'='*60}")
    max_key = max(len(str(k)) for k in metrics) if metrics else 10
    for k, v in metrics.items():
        print(f"  {str(k):<{max_key + 2}} {v}")
    print(f"{'='*60}\n")


def print_comparison_table(title: str, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    df = pd.DataFrame(rows)
    print(f"\n{'='*80}")
    print(f"  {title}")
    print(f"{'='*80}")
    print(df.to_string(index=False))
    print(f"{'='*80}\n")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(
        description="RQ1: Scenario Generation Quality and Coverage (Suite B)",
    )
    parser.add_argument(
        "--config", type=str,
        default=str(_REPO_ROOT / "config" / "default_config.yaml"),
        help="Path to YAML configuration file",
    )
    parser.add_argument(
        "--output-dir", type=str,
        default=str(_REPO_ROOT / "experiments" / "results"),
        help="Directory for output CSV/JSON files",
    )
    parser.add_argument(
        "--seeds", type=int, nargs="+", default=DEFAULT_SEEDS,
        help="Random seeds (default: 42 43 44 45 46)",
    )
    parser.add_argument(
        "--attempts-per-seed", type=int, default=ATTEMPTS_PER_SEED,
        help="Generation attempts per seed (default: 100)",
    )
    parser.add_argument(
        "--use-cached", action="store_true",
        help="Use cached LLM outputs from data/cached_outputs/ when available",
    )
    parser.add_argument(
        "--cache-dir", type=str,
        default=str(_REPO_ROOT / "data" / "cached_outputs"),
        help="Directory for cached LLM outputs",
    )
    parser.add_argument(
        "--skip-ablations", action="store_true",
        help="Skip ablation studies (faster run)",
    )
    parser.add_argument(
        "--skip-robustness", action="store_true",
        help="Skip robustness tests (faster run)",
    )
    parser.add_argument(
        "-v", "--verbose", action="store_true",
        help="Enable debug logging",
    )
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

    cfg = _load_config(Path(args.config))
    crisis_dir = _REPO_ROOT / "data" / "crisis_library"

    logger.info("Building evidence retriever index ...")
    retriever = _build_retriever(cfg, crisis_dir)

    # ── 1. Main generation experiment ─────────────────────────────────
    logger.info(
        "Starting main generation experiment: %d seeds × %d attempts = %d total",
        len(args.seeds), args.attempts_per_seed,
        len(args.seeds) * args.attempts_per_seed,
    )

    llm_cfg = cfg.get("llm", {})
    scenario_config = ScenarioConfig(
        llm_model=llm_cfg.get("model", "gpt-4o"),
        narrative_temperature=llm_cfg.get("temperature_narrative", 0.7),
        schema_temperature=llm_cfg.get("temperature_schema", 0.0),
        max_repair_attempts=cfg.get("validation", {}).get("max_retries", 5),
        severity_level="severe",
    )
    validator = _build_validator(cfg)
    architect = ScenarioArchitect(
        config=scenario_config, retriever=retriever, validator=validator,
    )

    all_attempts: list[GenerationAttempt] = []
    main_attempts = run_generation_experiment(
        architect, args.seeds, args.attempts_per_seed,
        cache_dir=cache_dir, use_cached=args.use_cached,
        ablation="full_pipeline", query_label="default",
    )
    all_attempts.extend(main_attempts)

    main_metrics = compute_rq1_metrics(main_attempts)
    print_table("RQ1 — Main Generation Metrics", main_metrics)

    # ── 2. Ablation studies ───────────────────────────────────────────
    ablation_rows: list[dict[str, Any]] = [{"Ablation": "full_pipeline", **main_metrics}]

    if not args.skip_ablations:
        logger.info("Running ablation studies ...")
        for abl_name, abl_cfg in ABLATION_CONFIGS.items():
            if abl_name == "full_pipeline":
                continue

            logger.info("  Ablation: %s", abl_name)
            abl_scenario_config = ScenarioConfig(
                llm_model=llm_cfg.get("model", "gpt-4o"),
                narrative_temperature=llm_cfg.get("temperature_narrative", 0.7),
                schema_temperature=llm_cfg.get("temperature_schema", 0.0),
                max_repair_attempts=abl_cfg.get(
                    "max_repair_attempts",
                    cfg.get("validation", {}).get("max_retries", 5),
                ),
                severity_level="severe",
                json_schema_template=(
                    None if abl_cfg.get("disable_schema_template") else
                    scenario_config.json_schema_template
                ),
            )

            abl_retriever: Any = retriever
            if abl_cfg.get("disable_rag"):
                abl_retriever = _NoOpRetriever()

            abl_validator = _build_validator(
                cfg,
                disable_gates=abl_cfg.get("disable_gates", False),
                disable_hallucination_check=abl_cfg.get(
                    "disable_hallucination_check", False
                ),
            )

            abl_architect = ScenarioArchitect(
                config=abl_scenario_config,
                retriever=abl_retriever,
                validator=abl_validator,
            )
            abl_attempts = run_generation_experiment(
                abl_architect, args.seeds, args.attempts_per_seed,
                cache_dir=cache_dir, use_cached=args.use_cached,
                ablation=abl_name, query_label="default",
            )
            all_attempts.extend(abl_attempts)
            abl_metrics = compute_rq1_metrics(abl_attempts)
            ablation_rows.append({"Ablation": abl_name, **abl_metrics})

        print_comparison_table("RQ1 — Ablation Study Results", ablation_rows)

    # ── 3. Robustness under distribution shift ────────────────────────
    robustness_rows: list[dict[str, Any]] = []

    if not args.skip_robustness:
        logger.info("Running robustness tests under distribution shift ...")
        for shift_name, shift_query in ROBUSTNESS_QUERIES.items():
            logger.info("  Shift: %s", shift_name)
            rob_attempts = run_generation_experiment(
                architect, args.seeds,
                max(args.attempts_per_seed // 5, 10),
                cache_dir=cache_dir, use_cached=args.use_cached,
                ablation="full_pipeline", query_label=shift_name,
                query=shift_query,
            )
            all_attempts.extend(rob_attempts)
            rob_metrics = compute_rq1_metrics(rob_attempts)
            robustness_rows.append({"Shift": shift_name, **rob_metrics})

        print_comparison_table("RQ1 — Robustness Under Distribution Shift", robustness_rows)

    # ── 4. Coverage analysis ──────────────────────────────────────────
    coverage = compute_coverage_analysis(main_attempts)
    print_table("RQ1 — Coverage Analysis", coverage)

    # ── 5. Save results ──────────────────────────────────────────────
    logger.info("Saving results to %s ...", output_dir)

    attempts_df = pd.DataFrame([
        {
            "seed": a.seed, "attempt_idx": a.attempt_idx,
            "passed_gate": a.passed_gate, "passed_schema": a.passed_schema,
            "passed_plausibility": a.passed_plausibility,
            "passed_consistency": a.passed_consistency,
            "passed_hallucination": a.passed_hallucination,
            "evidence_traced": a.evidence_traced,
            "schema_compliant": a.schema_compliant,
            "generation_time_s": a.generation_time_s,
            "repair_count": a.repair_count,
            "scenario_id": a.scenario_id,
            "error": a.error,
            "ablation": a.ablation,
            "query_label": a.query_label,
            "severity_label": a.severity_label,
        }
        for a in all_attempts
    ])
    attempts_df.to_csv(output_dir / "rq1_attempts.csv", index=False)

    summary = {
        "main_metrics": main_metrics,
        "ablation_results": ablation_rows,
        "robustness_results": robustness_rows,
        "coverage": coverage,
        "config": {
            "seeds": args.seeds,
            "attempts_per_seed": args.attempts_per_seed,
            "total_attempts": len(all_attempts),
        },
    }
    with open(output_dir / "rq1_summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)

    if ablation_rows:
        pd.DataFrame(ablation_rows).to_csv(
            output_dir / "rq1_ablations.csv", index=False,
        )
    if robustness_rows:
        pd.DataFrame(robustness_rows).to_csv(
            output_dir / "rq1_robustness.csv", index=False,
        )

    logger.info("RQ1 experiment complete.  Total attempts: %d", len(all_attempts))
    print(f"\nResults saved to {output_dir}/rq1_*.{{csv,json}}")


if __name__ == "__main__":
    main()
