import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
import numpy as np

logger = logging.getLogger("rag_vector_store")


class FaissVectorStore:
    """
    Persistent FAISS IndexFlatIP store for normalized embeddings (cosine similarity).
    Separates binary FAISS vector index from chunk metadata and index manifest.
    """
    INDEX_FILENAME = "faiss.index"
    METADATA_FILENAME = "index_metadata.json"
    MANIFEST_FILENAME = "index_manifest.json"

    def __init__(self, store_dir: str | Path):
        self.store_dir = Path(store_dir)
        self.store_dir.mkdir(parents=True, exist_ok=True)
        self.index = None
        self.metadata: list[dict[str, Any]] = []
        self.manifest: dict[str, Any] = {}

    def build_index(
        self,
        embeddings: np.ndarray,
        chunks: list[Any],
        embedding_model_name: str,
        chunk_config: dict[str, Any] | None = None
    ):
        import faiss

        if len(embeddings) != len(chunks):
            raise ValueError(
                f"Embedding count ({len(embeddings)}) must match chunk count ({len(chunks)})"
            )

        num_vectors, dim = embeddings.shape

        logger.info(f"Building FAISS IndexFlatIP with {num_vectors} vectors of dimension {dim}...")
        self.index = faiss.IndexFlatIP(dim)
        # Ensure float32 and contiguous
        embeddings_contiguous = np.ascontiguousarray(embeddings, dtype=np.float32)
        self.index.add(embeddings_contiguous)

        # Build clean vector position -> chunk metadata map
        self.metadata = []
        for pos, chk in enumerate(chunks):
            record = chk.model_dump() if hasattr(chk, "model_dump") else dict(chk)
            record["vector_position"] = pos
            self.metadata.append(record)

        self.manifest = {
            "embedding_model": embedding_model_name,
            "embedding_dimension": int(dim),
            "similarity_metric": "cosine_similarity_via_inner_product",
            "index_type": "IndexFlatIP",
            "indexed_vector_count": int(num_vectors),
            "chunk_count": int(len(self.metadata)),
            "created_at": datetime.now(timezone.utc).isoformat(),
            "chunk_config": chunk_config or {},
            "status": "VALID"
        }

    def save(self):
        import faiss

        if self.index is None or not self.metadata:
            raise RuntimeError("Cannot save an empty or uninitialized FAISS vector store.")

        # Save to temporary files first to guarantee atomic persistence
        tmp_idx_path = self.store_dir / f"tmp_{self.INDEX_FILENAME}"
        tmp_meta_path = self.store_dir / f"tmp_{self.METADATA_FILENAME}"
        tmp_mani_path = self.store_dir / f"tmp_{self.MANIFEST_FILENAME}"

        faiss.write_index(self.index, str(tmp_idx_path))

        with open(tmp_meta_path, "w", encoding="utf-8") as f:
            json.dump(self.metadata, f, indent=2)

        with open(tmp_mani_path, "w", encoding="utf-8") as f:
            json.dump(self.manifest, f, indent=2)

        # Atomic replacement
        final_idx = self.store_dir / self.INDEX_FILENAME
        final_meta = self.store_dir / self.METADATA_FILENAME
        final_mani = self.store_dir / self.MANIFEST_FILENAME

        if tmp_idx_path.is_file():
            tmp_idx_path.replace(final_idx)
        if tmp_meta_path.is_file():
            tmp_meta_path.replace(final_meta)
        if tmp_mani_path.is_file():
            tmp_mani_path.replace(final_mani)

        logger.info(f"FAISS index and metadata successfully persisted to {self.store_dir}")

    def load(self):
        import faiss

        idx_path = self.store_dir / self.INDEX_FILENAME
        meta_path = self.store_dir / self.METADATA_FILENAME
        mani_path = self.store_dir / self.MANIFEST_FILENAME

        if not idx_path.is_file():
            raise FileNotFoundError(f"Missing FAISS index file: {idx_path}")
        if not meta_path.is_file():
            raise FileNotFoundError(f"Missing metadata mapping file: {meta_path}")
        if not mani_path.is_file():
            raise FileNotFoundError(f"Missing manifest file: {mani_path}")

        self.index = faiss.read_index(str(idx_path))

        with open(meta_path, "r", encoding="utf-8") as f:
            self.metadata = json.load(f)

        with open(mani_path, "r", encoding="utf-8") as f:
            self.manifest = json.load(f)

        # Consistency verification
        if self.index.ntotal != len(self.metadata):
            raise ValueError(
                f"Index vector count ({self.index.ntotal}) does not match metadata count ({len(self.metadata)})"
            )

        logger.info(f"Loaded FAISS index: {self.index.ntotal} vectors, {len(self.metadata)} metadata records.")
        return self
