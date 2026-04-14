"""Scenario Agent — RAG-grounded constrained generation with validation gates.

Public API
----------
- :class:`ScenarioArchitect` — main generation loop (Algorithm 2)
- :class:`ScenarioConfig` — tunable generation parameters
- :class:`ScenarioArtefact` — immutable output with provenance
- :class:`EvidenceRetriever` — FAISS + MMR + cross-encoder retrieval
- :class:`ScenarioValidator` — composite of Gates 1-3 + hallucination detector
- Gate classes: :class:`GateSchema`, :class:`GatePlausibility`,
  :class:`GateConsistency`, :class:`HallucinationDetector`
"""

from .generation import ScenarioArchitect, ScenarioArtefact, ScenarioConfig
from .retrieval import EvidenceFragment, EvidenceRetriever
from .validation_gates import (
    GateConsistency,
    GatePlausibility,
    GateResult,
    GateSchema,
    HallucinationDetector,
    ScenarioValidator,
)

__all__ = [
    "ScenarioArchitect",
    "ScenarioArtefact",
    "ScenarioConfig",
    "EvidenceFragment",
    "EvidenceRetriever",
    "GateConsistency",
    "GatePlausibility",
    "GateResult",
    "GateSchema",
    "HallucinationDetector",
    "ScenarioValidator",
]
