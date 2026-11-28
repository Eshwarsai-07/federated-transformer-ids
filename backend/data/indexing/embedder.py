import logging
from typing import Any
import numpy as np

logger = logging.getLogger("rag_embedding")


class EmbeddingGenerator:
    """
    Batched embedding generator wrapping sentence-transformers/all-MiniLM-L6-v2.
    Produces L2-normalized float32 vectors (unit length) for exact cosine similarity via inner product.

    Separates tokenizer initialization from heavy embedding model loading to allow
    fast token counting and chunking without downloading or instantiating model weights.
    """
    DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
    EXPECTED_DIM = 384
    MAX_SEQ_LENGTH = 256

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        batch_size: int = 64,
        device: str = "cpu"
    ):
        self.model_name = model_name
        self.batch_size = batch_size
        self.device = device
        self._model = None
        self._tokenizer = None

    @property
    def is_model_loaded(self) -> bool:
        return self._model is not None

    @property
    def is_tokenizer_loaded(self) -> bool:
        return self._tokenizer is not None

    def load_tokenizer(self):
        """
        Loads only the lightweight tokenizer independently without loading
        the full SentenceTransformer embedding weights.
        """
        if self._tokenizer is None:
            logger.info(f"Loading standalone tokenizer for '{self.model_name}'...")
            from transformers import AutoTokenizer
            try:
                self._tokenizer = AutoTokenizer.from_pretrained(self.model_name, local_files_only=True)
            except Exception:
                self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            logger.info("Standalone tokenizer loaded successfully.")
        return self._tokenizer

    def load_model(self):
        """
        Loads the SentenceTransformer embedding model exactly once.
        Reuses the existing instance for all subsequent calls and batches.
        """
        if self._model is None:
            logger.info(f"Loading SentenceTransformer model '{self.model_name}' on device '{self.device}'...")
            from sentence_transformers import SentenceTransformer
            try:
                self._model = SentenceTransformer(self.model_name, device=self.device, local_files_only=True)
            except Exception:
                self._model = SentenceTransformer(self.model_name, device=self.device)
            # If tokenizer was not already loaded, attach from the model
            if self._tokenizer is None and hasattr(self._model, "tokenizer"):
                self._tokenizer = self._model.tokenizer
            logger.info("SentenceTransformer model loaded successfully.")
        return self._model

    @property
    def tokenizer(self):
        """Returns the tokenizer, initializing it independently if not already loaded."""
        return self.load_tokenizer()

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, self.EXPECTED_DIM), dtype=np.float32)

        # Ensure model is loaded (initialized exactly once and reused)
        model = self.load_model()

        # Batched inference with L2 normalization
        embeddings = model.encode(
            texts,
            batch_size=self.batch_size,
            show_progress_bar=False,
            normalize_embeddings=True,
            convert_to_numpy=True
        )

        embeddings = np.asarray(embeddings, dtype=np.float32)

        # Numerical validation checks
        if embeddings.shape[1] != self.EXPECTED_DIM:
            raise ValueError(f"Expected embedding dimension {self.EXPECTED_DIM}, got {embeddings.shape[1]}")

        if not np.isfinite(embeddings).all():
            raise ValueError("Generated embeddings contain NaN or infinite values.")

        # Assert unit norm within tolerance
        norms = np.linalg.norm(embeddings, axis=1)
        if not np.allclose(norms, 1.0, atol=1e-3):
            raise ValueError("Embeddings are not properly L2-normalized to unit length.")

        return embeddings
