"""Scenario Architect — main generation loop (Algorithm 2).

Implements **RAG-Grounded Constrained Generation with Validation Gates**:

  1. Retrieve evidence from the crisis-event library (RAG).
  2. Generate a stress narrative via Prompt S1.
  3. Convert the narrative to a structured constraint schema via Prompt S2.
  4. Validate through three deterministic gates; repair up to *K* times via
     Prompt S3 if validation fails.
  5. Hash the final artefact, attach provenance, and store.
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
from dataclasses import dataclass, field
from typing import Any

from openai import OpenAI

from .prompts import (
    render_narrative_prompt,
    render_repair_prompt,
    render_schema_prompt,
)
from .retrieval import EvidenceRetriever
from .validation_gates import GateResult, ScenarioValidator

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass
class ScenarioConfig:
    """Tunable parameters for the generation loop."""

    llm_model: str = "gpt-4o"
    narrative_temperature: float = 0.7
    schema_temperature: float = 0.0
    max_repair_attempts: int = 3
    severity_level: str = "severe"
    json_schema_template: str | None = None
    openai_api_key: str | None = None


# ---------------------------------------------------------------------------
# Provenance record
# ---------------------------------------------------------------------------


@dataclass
class ScenarioArtefact:
    """Immutable output artefact with provenance metadata."""

    scenario_id: str
    narrative: str
    constraint_schema: dict[str, Any]
    narrative_hash: str
    schema_hash: str
    evidence_ids: list[str]
    repair_count: int
    validation_result: GateResult
    created_at: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        return {
            "scenario_id": self.scenario_id,
            "narrative": self.narrative,
            "constraint_schema": self.constraint_schema,
            "narrative_hash": self.narrative_hash,
            "schema_hash": self.schema_hash,
            "evidence_ids": self.evidence_ids,
            "repair_count": self.repair_count,
            "validation_passed": self.validation_result.passed,
            "validation_errors": self.validation_result.errors,
            "created_at": self.created_at,
        }


# ---------------------------------------------------------------------------
# ScenarioArchitect (Algorithm 2)
# ---------------------------------------------------------------------------


class ScenarioArchitect:
    """Orchestrate RAG-grounded constrained scenario generation.

    Parameters
    ----------
    config:
        Generation parameters (model, temperatures, retry budget, etc.).
    retriever:
        An initialised :class:`EvidenceRetriever` with a loaded index.
    validator:
        A :class:`ScenarioValidator` (composite of Gates 1-3 + hallucination
        detector).
    """

    def __init__(
        self,
        config: ScenarioConfig,
        retriever: EvidenceRetriever,
        validator: ScenarioValidator,
    ) -> None:
        self._config = config
        self._retriever = retriever
        self._validator = validator
        self._client = OpenAI(api_key=config.openai_api_key)
        self._artefact_store: dict[str, ScenarioArtefact] = {}

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def generate(
        self,
        governance_constraints: str,
        *,
        query: str | None = None,
    ) -> ScenarioArtefact | None:
        """Execute Algorithm 2 end-to-end.

        Parameters
        ----------
        governance_constraints:
            Free-text governance constraints (e.g. from the supervisory
            module).
        query:
            Optional explicit query for the RAG retrieval step.  Defaults
            to the governance constraints themselves.

        Returns
        -------
        ScenarioArtefact | None
            The validated artefact, or ``None`` if all repair attempts are
            exhausted without passing validation.
        """
        retrieval_query = query or governance_constraints

        # Step 1: Retrieve evidence ----------------------------------------
        logger.info("Step 1 — Retrieving evidence …")
        fragments = self._retriever.retrieve(retrieval_query)
        if not fragments:
            logger.warning("No evidence fragments retrieved; aborting.")
            return None

        formatted_evidence = self._retriever.format_evidence(fragments)
        evidence_texts = [f.text for f in fragments]
        evidence_ids = [f.doc_id for f in fragments]

        # Step 2: Generate narrative (Prompt S1) ---------------------------
        logger.info("Step 2 — Generating narrative (S1) …")
        narrative = self._generate_narrative(
            formatted_evidence=formatted_evidence,
            governance_constraints=governance_constraints,
        )
        narrative_hash = self._sha256(narrative)
        logger.info("Narrative generated (%d chars).", len(narrative))

        # Step 3: Generate constraint schema (Prompt S2) -------------------
        logger.info("Step 3 — Generating constraint schema (S2) …")
        schema = self._generate_schema(
            narrative=narrative,
            evidence_with_magnitudes=formatted_evidence,
        )
        if schema is None:
            logger.error("Failed to produce a valid JSON schema from S2.")
            return None

        schema["narrative_hash"] = narrative_hash

        # Step 4: Validate + repair loop -----------------------------------
        repair_count = 0
        validation = self._validator.validate(schema, evidence_texts)

        while not validation.passed and repair_count < self._config.max_repair_attempts:
            repair_count += 1
            logger.info(
                "Validation failed (%d errors) — repair attempt %d/%d",
                len(validation.errors),
                repair_count,
                self._config.max_repair_attempts,
            )
            schema = self._repair_schema(schema, validation)
            if schema is None:
                logger.error("Repair attempt %d returned invalid JSON.", repair_count)
                return None
            schema["narrative_hash"] = narrative_hash
            validation = self._validator.validate(schema, evidence_texts)

        if not validation.passed:
            logger.error(
                "Schema failed validation after %d repair attempts. Errors: %s",
                repair_count,
                validation.errors,
            )
            return None

        # Step 5: Finalise artefact ----------------------------------------
        schema_hash = self._sha256(json.dumps(schema, sort_keys=True))
        scenario_id = f"SCN-{schema_hash[:12].upper()}"
        schema["scenario_id"] = scenario_id

        artefact = ScenarioArtefact(
            scenario_id=scenario_id,
            narrative=narrative,
            constraint_schema=schema,
            narrative_hash=narrative_hash,
            schema_hash=schema_hash,
            evidence_ids=evidence_ids,
            repair_count=repair_count,
            validation_result=validation,
        )
        self._artefact_store[scenario_id] = artefact
        logger.info(
            "Scenario %s stored (repairs=%d).", scenario_id, repair_count
        )
        return artefact

    def get_artefact(self, scenario_id: str) -> ScenarioArtefact | None:
        """Look up a previously generated artefact by ID."""
        return self._artefact_store.get(scenario_id)

    # ------------------------------------------------------------------
    # LLM helpers
    # ------------------------------------------------------------------

    def _generate_narrative(
        self,
        *,
        formatted_evidence: str,
        governance_constraints: str,
    ) -> str:
        prompt = render_narrative_prompt(
            severity_level=self._config.severity_level,
            formatted_evidence=formatted_evidence,
            governance_constraints=governance_constraints,
        )
        return self._call_llm(
            system=prompt.system,
            user=prompt.user,
            temperature=self._config.narrative_temperature,
        )

    def _generate_schema(
        self,
        *,
        narrative: str,
        evidence_with_magnitudes: str,
    ) -> dict[str, Any] | None:
        prompt = render_schema_prompt(
            narrative=narrative,
            evidence_with_magnitudes=evidence_with_magnitudes,
            json_schema_template=self._config.json_schema_template,
        )
        raw = self._call_llm(
            system=prompt.system,
            user=prompt.user,
            temperature=self._config.schema_temperature,
            json_mode=True,
        )
        return self._safe_parse_json(raw)

    def _repair_schema(
        self,
        schema: dict[str, Any],
        validation: GateResult,
    ) -> dict[str, Any] | None:
        prompt = render_repair_prompt(
            validation_errors="\n".join(validation.errors),
            original_schema=json.dumps(schema, indent=2),
        )
        raw = self._call_llm(
            system=prompt.system,
            user=prompt.user,
            temperature=self._config.schema_temperature,
            json_mode=True,
        )
        return self._safe_parse_json(raw)

    def _call_llm(
        self,
        *,
        system: str,
        user: str,
        temperature: float,
        json_mode: bool = False,
    ) -> str:
        """Issue a chat-completion request to the OpenAI API."""
        kwargs: dict[str, Any] = {
            "model": self._config.llm_model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": temperature,
        }
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}

        try:
            response = self._client.chat.completions.create(**kwargs)
            content = response.choices[0].message.content
            if content is None:
                raise ValueError("LLM returned empty content.")
            return content
        except Exception:
            logger.exception("OpenAI API call failed")
            raise

    # ------------------------------------------------------------------
    # Utilities
    # ------------------------------------------------------------------

    @staticmethod
    def _safe_parse_json(text: str) -> dict[str, Any] | None:
        """Attempt to parse *text* as JSON, tolerating markdown fences."""
        cleaned = text.strip()
        if cleaned.startswith("```"):
            lines = cleaned.splitlines()
            lines = lines[1:]  # drop opening fence
            if lines and lines[-1].strip() == "```":
                lines = lines[:-1]
            cleaned = "\n".join(lines)

        try:
            obj = json.loads(cleaned)
            if not isinstance(obj, dict):
                logger.error("Parsed JSON is not a dict.")
                return None
            return obj
        except json.JSONDecodeError as exc:
            logger.error("JSON parse error: %s", exc)
            return None

    @staticmethod
    def _sha256(text: str) -> str:
        return hashlib.sha256(text.encode("utf-8")).hexdigest()
