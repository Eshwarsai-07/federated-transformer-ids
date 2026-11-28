import logging
import os
from pathlib import Path
from typing import Any
import numpy as np
from pydantic import BaseModel, Field

from data.indexing.embedder import EmbeddingGenerator
from data.indexing.vector_store import FaissVectorStore

logger = logging.getLogger("rag_retriever")


class RetrievedChunk(BaseModel):
    chunk_id: str
    document_id: str
    source: str
    reference_id: str
    title: str
    content: str
    url: str
    document_type: str
    similarity_score: float
    metadata: dict[str, Any] = Field(default_factory=dict)
    vector_position: int = 0


class SecurityKnowledgeRetriever:
    """
    RAG retrieval engine querying the persistent FAISS vector store.
    Uses the exact same sentence-transformers/all-MiniLM-L6-v2 embedding model
    (384-dim, unit normalized) for exact cosine similarity via inner product.
    
    Operates independently of the LLM layer.
    """
    DEFAULT_VECTOR_STORE_DIR = "data/knowledge_base/processed/vector_store"
    DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

    def __init__(
        self,
        vector_store_dir: str | Path = DEFAULT_VECTOR_STORE_DIR,
        embedding_model_name: str = DEFAULT_MODEL,
        device: str = "cpu"
    ):
        self.vector_store_dir = Path(vector_store_dir)
        self.embedding_model_name = embedding_model_name
        self.device = device

        self._vector_store: FaissVectorStore | None = None
        self._embedder: EmbeddingGenerator | None = None

    def is_index_available(self) -> bool:
        """Checks whether the FAISS index and associated metadata files exist."""
        idx_file = self.vector_store_dir / FaissVectorStore.INDEX_FILENAME
        meta_file = self.vector_store_dir / FaissVectorStore.METADATA_FILENAME
        mani_file = self.vector_store_dir / FaissVectorStore.MANIFEST_FILENAME
        return idx_file.is_file() and meta_file.is_file() and mani_file.is_file()

    def load_index(self, force_reload: bool = False):
        """Loads or reloads the FAISS vector store and metadata mapping."""
        if not self.is_index_available():
            raise FileNotFoundError(
                f"FAISS vector store files not found in '{self.vector_store_dir}'. "
                f"Please ensure Stage 2 indexing has completed and saved artifacts."
            )

        if self._vector_store is None or force_reload:
            logger.info(f"Loading FAISS vector store from {self.vector_store_dir}...")
            store = FaissVectorStore(self.vector_store_dir)
            store.load()
            self._vector_store = store
            logger.info(
                f"FAISS index loaded successfully: {store.index.ntotal:,} vectors, "
                f"dim={store.manifest.get('embedding_dimension', 384)}."
            )

    @property
    def embedder(self) -> EmbeddingGenerator:
        """Lazy-initializes the embedding generator."""
        if self._embedder is None:
            self._embedder = EmbeddingGenerator(
                model_name=self.embedding_model_name,
                batch_size=32,
                device=self.device
            )
        return self._embedder

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        source_filter: str | list[str] | None = None
    ) -> list[RetrievedChunk]:
        """
        Retrieves top-K most semantically similar chunks for a natural-language security query.
        
        Args:
            query: Security query string (e.g. "mitigations for denial of service flood")
            top_k: Number of relevant chunks to retrieve (default 5)
            source_filter: Optional source name (e.g. "MITRE ATT&CK", "CISA KEV", "NIST SP 800-61")
                           or list of sources to restrict results to.
        
        Returns:
            List of RetrievedChunk models sorted by cosine similarity in descending order.
        """
        clean_query = query.strip()
        if not clean_query:
            raise ValueError("Query string cannot be empty or whitespace.")

        if top_k <= 0:
            raise ValueError(f"top_k must be positive, got {top_k}")

        self.load_index()
        assert self._vector_store is not None and self._vector_store.index is not None

        # Generate L2-normalized 384-dim query embedding
        query_embedding = self.embedder.embed_texts([clean_query])

        # If filtering by source, over-sample to ensure sufficient candidates after filtering
        search_k = min(
            max(top_k * 5, 25) if source_filter else top_k,
            self._vector_store.index.ntotal
        )

        scores, indices = self._vector_store.index.search(query_embedding, k=search_k)

        allowed_sources: set[str] | None = None
        if source_filter:
            if isinstance(source_filter, str):
                allowed_sources = {source_filter.lower()}
            else:
                allowed_sources = {s.lower() for s in source_filter}

        results: list[RetrievedChunk] = []

        for rank in range(search_k):
            pos = int(indices[0][rank])
            if pos < 0 or pos >= len(self._vector_store.metadata):
                continue

            meta = self._vector_store.metadata[pos]
            chunk_source = meta.get("source", "")

            if allowed_sources and chunk_source.lower() not in allowed_sources:
                continue

            similarity_score = float(scores[0][rank])

            retrieved = RetrievedChunk(
                chunk_id=meta.get("chunk_id", f"chk_{pos}"),
                document_id=meta.get("document_id", ""),
                source=chunk_source,
                reference_id=meta.get("reference_id", ""),
                title=meta.get("title", ""),
                content=meta.get("content", ""),
                url=meta.get("url", ""),
                document_type=meta.get("document_type", ""),
                similarity_score=round(similarity_score, 4),
                metadata=meta.get("metadata", {}),
                vector_position=pos
            )
            results.append(retrieved)

            if len(results) >= top_k:
                break

        return results

    def build_query_from_incident(
        self,
        predicted_class: str,
        top_features: list[dict[str, Any]],
        anomaly_detected: bool = False
    ) -> str:
        """
        Constructs an evidence-targeted natural language query from IDS and SHAP outputs.
        """
        feature_parts = []
        for feat in top_features[:4]:
            name = feat.get("feature", "")
            val = feat.get("raw_value", "")
            contrib = feat.get("contribution", "")
            if name:
                feature_parts.append(f"{name}={val} ({contrib})")

        feature_summary = ", ".join(feature_parts) if feature_parts else "standard flow patterns"

        query_terms = [f"Network intrusion detected: attack class {predicted_class}."]
        if anomaly_detected:
            query_terms.append("Zero-day anomaly detected exceeding out-of-distribution threshold.")
        query_terms.append(f"Significant network indicators: {feature_summary}.")
        query_terms.append("Recommended defense actions, mitigations, and detection techniques.")

        return " ".join(query_terms)

    def retrieve_for_incident(
        self,
        predicted_class: str,
        top_features: list[dict[str, Any]],
        anomaly_detected: bool = False,
        top_k: int = 5,
        source_filter: str | list[str] | None = None
    ) -> list[RetrievedChunk]:
        """
        High-level retrieval method tailored for incident security analysis.
        """
        query = self.build_query_from_incident(
            predicted_class=predicted_class,
            top_features=top_features,
            anomaly_detected=anomaly_detected
        )
        return self.retrieve(query=query, top_k=top_k, source_filter=source_filter)
