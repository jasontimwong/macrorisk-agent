"""RAG retrieval pipeline for the Scenario Agent.

Implements evidence retrieval over a crisis-event library using
LangChain + FAISS with:
  - OpenAI ``text-embedding-3-small`` embeddings (1 536 dims)
  - Top-k = 20 retrieval with MMR re-ranking (λ_mmr = 0.7)
  - Cross-encoder re-ranking to select top-5 final evidence fragments
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from sklearn.metrics.pairwise import cosine_similarity

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Data containers
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EvidenceFragment:
    """A single retrieved evidence fragment with provenance metadata."""

    doc_id: str
    text: str
    relevance_score: float
    metadata: dict[str, Any] = field(default_factory=dict)

    def __str__(self) -> str:
        return (
            f"[{self.doc_id}] (score={self.relevance_score:.3f})\n"
            f"{self.text}"
        )


# ---------------------------------------------------------------------------
# Cross-encoder re-ranker (lightweight scikit-learn fallback)
# ---------------------------------------------------------------------------


class _CrossEncoderReranker:
    """Re-rank candidate documents against a query.

    When the ``sentence-transformers`` cross-encoder is unavailable we fall
    back to a cosine-similarity heuristic over the same embedding space.
    """

    def __init__(self, embeddings: OpenAIEmbeddings) -> None:
        self._embeddings = embeddings
        self._cross_encoder: Any | None = None
        try:
            from sentence_transformers import CrossEncoder  # type: ignore[import-untyped]

            self._cross_encoder = CrossEncoder(
                "cross-encoder/ms-marco-MiniLM-L-6-v2"
            )
        except ImportError:
            logger.info(
                "sentence-transformers not installed — "
                "falling back to cosine-similarity re-ranking"
            )

    def rerank(
        self,
        query: str,
        documents: Sequence[Document],
        top_n: int = 5,
    ) -> list[tuple[Document, float]]:
        """Return the *top_n* documents sorted by descending relevance."""
        if not documents:
            return []

        if self._cross_encoder is not None:
            pairs = [(query, doc.page_content) for doc in documents]
            scores: list[float] = self._cross_encoder.predict(pairs).tolist()
        else:
            query_vec = np.array(
                self._embeddings.embed_query(query)
            ).reshape(1, -1)
            doc_vecs = np.array(
                self._embeddings.embed_documents(
                    [d.page_content for d in documents]
                )
            )
            scores = cosine_similarity(query_vec, doc_vecs).flatten().tolist()

        ranked = sorted(
            zip(documents, scores), key=lambda x: x[1], reverse=True
        )
        return ranked[:top_n]


# ---------------------------------------------------------------------------
# Main retriever class
# ---------------------------------------------------------------------------


class EvidenceRetriever:
    """Build and query a FAISS-backed crisis-event evidence index.

    Parameters
    ----------
    embedding_model:
        OpenAI embedding model name.  Defaults to ``text-embedding-3-small``.
    top_k:
        Number of candidates returned by the initial MMR retrieval pass.
    lambda_mmr:
        Diversity parameter for MMR (0 = maximum diversity, 1 = pure
        relevance).  Paper default is 0.7.
    top_n_rerank:
        Number of final evidence fragments after cross-encoder re-ranking.
    """

    def __init__(
        self,
        *,
        embedding_model: str = "text-embedding-3-small",
        top_k: int = 20,
        lambda_mmr: float = 0.7,
        top_n_rerank: int = 5,
    ) -> None:
        self._embedding_model = embedding_model
        self._top_k = top_k
        self._lambda_mmr = lambda_mmr
        self._top_n_rerank = top_n_rerank

        self._embeddings = OpenAIEmbeddings(model=embedding_model)
        self._vectorstore: FAISS | None = None
        self._reranker = _CrossEncoderReranker(self._embeddings)

    # ------------------------------------------------------------------
    # Index construction
    # ------------------------------------------------------------------

    def build_index(
        self,
        documents: Sequence[Document] | None = None,
        document_dir: str | Path | None = None,
    ) -> None:
        """Build (or rebuild) the FAISS vector index.

        Provide *either* pre-constructed ``Document`` objects **or** a path to
        a directory of plain-text / markdown files.

        Parameters
        ----------
        documents:
            Iterable of LangChain ``Document`` objects.
        document_dir:
            Path to a directory whose files will each become one document.
        """
        if documents is None and document_dir is None:
            raise ValueError("Supply either `documents` or `document_dir`.")

        if documents is None:
            documents = self._load_documents_from_dir(Path(document_dir))  # type: ignore[arg-type]

        if not documents:
            raise ValueError("No documents to index.")

        logger.info("Building FAISS index over %d documents …", len(documents))
        self._vectorstore = FAISS.from_documents(documents, self._embeddings)
        logger.info("Index ready.")

    def save_index(self, path: str | Path) -> None:
        """Persist the FAISS index to disk."""
        if self._vectorstore is None:
            raise RuntimeError("No index built yet — call build_index() first.")
        self._vectorstore.save_local(str(path))

    def load_index(self, path: str | Path) -> None:
        """Load a previously-saved FAISS index."""
        self._vectorstore = FAISS.load_local(
            str(path),
            self._embeddings,
            allow_dangerous_deserialization=True,
        )

    # ------------------------------------------------------------------
    # Retrieval
    # ------------------------------------------------------------------

    def retrieve(self, query: str) -> list[EvidenceFragment]:
        """Retrieve evidence fragments for *query*.

        Pipeline:
          1. MMR retrieval (top-k = 20, λ = 0.7)
          2. Cross-encoder re-ranking → top-5
          3. Package as ``EvidenceFragment`` with provenance
        """
        if self._vectorstore is None:
            raise RuntimeError("No index loaded — call build_index() or load_index().")

        mmr_docs = self._vectorstore.max_marginal_relevance_search(
            query,
            k=self._top_k,
            lambda_mult=self._lambda_mmr,
        )

        reranked = self._reranker.rerank(
            query, mmr_docs, top_n=self._top_n_rerank
        )

        fragments: list[EvidenceFragment] = []
        for doc, score in reranked:
            doc_id = doc.metadata.get("doc_id", doc.metadata.get("source", "unknown"))
            fragments.append(
                EvidenceFragment(
                    doc_id=str(doc_id),
                    text=doc.page_content,
                    relevance_score=float(score),
                    metadata=dict(doc.metadata),
                )
            )
        return fragments

    # ------------------------------------------------------------------
    # Formatting helpers
    # ------------------------------------------------------------------

    @staticmethod
    def format_evidence(
        fragments: Sequence[EvidenceFragment],
        *,
        include_scores: bool = True,
    ) -> str:
        """Render fragments into a single string suitable for prompt injection.

        Parameters
        ----------
        fragments:
            Ordered evidence fragments (most relevant first).
        include_scores:
            Whether to include relevance scores in the output.
        """
        parts: list[str] = []
        for i, frag in enumerate(fragments, 1):
            header = f"Fragment {i} [{frag.doc_id}]"
            if include_scores:
                header += f" (relevance={frag.relevance_score:.3f})"
            parts.append(f"{header}\n{frag.text}")
        return "\n\n".join(parts)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _load_documents_from_dir(directory: Path) -> list[Document]:
        """Read plain-text / markdown files from *directory* into Documents."""
        docs: list[Document] = []
        if not directory.is_dir():
            raise FileNotFoundError(f"Document directory not found: {directory}")

        for fp in sorted(directory.iterdir()):
            if fp.suffix in {".txt", ".md", ".json", ".csv"}:
                text = fp.read_text(encoding="utf-8")
                if text.strip():
                    docs.append(
                        Document(
                            page_content=text,
                            metadata={"source": str(fp), "doc_id": fp.stem},
                        )
                    )
        return docs
