import argparse
import json
import logging
import time
from pathlib import Path
from typing import Any

from data.ingestion.schema import CanonicalDocument
from data.indexing.schema import CanonicalChunk
from data.indexing.chunker import SourceAwareChunker
from data.indexing.embedder import EmbeddingGenerator
from data.indexing.vector_store import FaissVectorStore

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("stage2_indexing")


class KnowledgeIndexingPipeline:
    def __init__(
        self,
        canonical_docs_path: str | Path = "data/knowledge_base/processed/canonical_documents.jsonl",
        chunks_path: str | Path = "data/knowledge_base/processed/chunks.jsonl",
        vector_store_dir: str | Path = "data/knowledge_base/processed/vector_store",
        embedding_model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        target_tokens: int = 200,
        overlap_tokens: int = 30,
        batch_size: int = 64,
        device: str = "cpu"
    ):
        self.canonical_docs_path = Path(canonical_docs_path)
        self.chunks_path = Path(chunks_path)
        self.vector_store_dir = Path(vector_store_dir)
        self.embedding_model_name = embedding_model_name
        self.target_tokens = target_tokens
        self.overlap_tokens = overlap_tokens
        self.batch_size = batch_size
        self.device = device

        self.chunker = None
        self.embedder = None
        self.vector_store = FaissVectorStore(self.vector_store_dir)

    def load_canonical_documents(self) -> list[CanonicalDocument]:
        if not self.canonical_docs_path.is_file():
            raise FileNotFoundError(f"Canonical documents file not found: {self.canonical_docs_path}")

        logger.info(f"Loading canonical documents from {self.canonical_docs_path}...")
        documents = []
        with open(self.canonical_docs_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    documents.append(CanonicalDocument.model_validate_json(line))

        logger.info(f"Loaded {len(documents):,} canonical documents.")
        return documents

    def chunk_documents(self, documents: list[CanonicalDocument]) -> list[CanonicalChunk]:
        t0 = time.time()
        logger.info(f"Chunking {len(documents):,} documents with target={self.target_tokens}, overlap={self.overlap_tokens}...")

        # Initialize embedder wrapper if not already present
        if self.embedder is None:
            self.embedder = EmbeddingGenerator(
                model_name=self.embedding_model_name,
                batch_size=self.batch_size,
                device=self.device
            )

        # Load ONLY the lightweight standalone tokenizer (never load embedding model weights for chunking)
        tokenizer = self.embedder.load_tokenizer()
        if self.embedder.is_model_loaded:
            logger.warning("Embedding model weights were unexpectedly initialized before embedding phase.")

        self.chunker = SourceAwareChunker(
            target_tokens=self.target_tokens,
            overlap_tokens=self.overlap_tokens,
            max_model_tokens=EmbeddingGenerator.MAX_SEQ_LENGTH,
            tokenizer=tokenizer
        )

        all_chunks: list[CanonicalChunk] = []
        counts_by_source: dict[str, int] = {}

        for doc in documents:
            doc_chunks = self.chunker.chunk_document(doc)
            all_chunks.extend(doc_chunks)
            counts_by_source[doc.source] = counts_by_source.get(doc.source, 0) + len(doc_chunks)

        # Write chunks to disk
        self.chunks_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.chunks_path, "w", encoding="utf-8") as f:
            for chk in all_chunks:
                f.write(chk.model_dump_json() + "\n")

        elapsed = time.time() - t0
        logger.info(
            f"Generated {len(all_chunks):,} chunks across {len(counts_by_source)} sources in {elapsed:.2f}s."
        )
        for src, cnt in counts_by_source.items():
            logger.info(f"  * {src}: {cnt:,} chunks")

        return all_chunks

    def load_chunks_from_disk(self) -> list[CanonicalChunk]:
        if not self.chunks_path.is_file():
            raise FileNotFoundError(f"Chunks file not found: {self.chunks_path}")

        logger.info(f"Loading chunks from {self.chunks_path}...")
        chunks = []
        with open(self.chunks_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    chunks.append(CanonicalChunk.model_validate_json(line))
        logger.info(f"Loaded {len(chunks):,} chunks from disk.")
        return chunks

    def build_vector_index(self, chunks: list[CanonicalChunk]) -> dict[str, Any]:
        t0 = time.time()
        logger.info(f"Generating embeddings for {len(chunks):,} chunks using '{self.embedding_model_name}'...")

        if self.embedder is None:
            self.embedder = EmbeddingGenerator(
                model_name=self.embedding_model_name,
                batch_size=self.batch_size,
                device=self.device
            )

        # Initialize the SentenceTransformer model exactly once for all embedding batches
        self.embedder.load_model()

        texts = [chk.content for chk in chunks]
        embeddings = self.embedder.embed_texts(texts)
        t_embed = time.time() - t0
        logger.info(f"Generated {len(embeddings):,} embeddings (dim {embeddings.shape[1]}) in {t_embed:.2f}s.")

        # Build and save FAISS index
        chunk_config = {
            "target_tokens": self.target_tokens,
            "overlap_tokens": self.overlap_tokens,
            "max_model_tokens": EmbeddingGenerator.MAX_SEQ_LENGTH,
            "tokenizer": self.embedding_model_name
        }
        self.vector_store.build_index(
            embeddings=embeddings,
            chunks=chunks,
            embedding_model_name=self.embedding_model_name,
            chunk_config=chunk_config
        )
        self.vector_store.save()

        total_time = time.time() - t0
        return {
            "total_chunks_indexed": len(chunks),
            "vector_dimension": int(embeddings.shape[1]),
            "embedding_time_sec": round(t_embed, 2),
            "total_indexing_time_sec": round(total_time, 2),
            "output_directory": str(self.vector_store_dir)
        }

    def run_all(self) -> dict[str, Any]:
        t_start = time.time()
        docs = self.load_canonical_documents()
        chunks = self.chunk_documents(docs)
        index_stats = self.build_vector_index(chunks)
        index_stats["total_pipeline_time_sec"] = round(time.time() - t_start, 2)
        return index_stats


def main():
    parser = argparse.ArgumentParser(description="Stage 2: Chunking, Embedding Generation and FAISS Indexing")
    parser.add_argument("--docs-path", default="data/knowledge_base/processed/canonical_documents.jsonl")
    parser.add_argument("--chunks-path", default="data/knowledge_base/processed/chunks.jsonl")
    parser.add_argument("--vector-store-dir", default="data/knowledge_base/processed/vector_store")
    parser.add_argument("--model-name", default="sentence-transformers/all-MiniLM-L6-v2")
    parser.add_argument("--target-tokens", type=int, default=200)
    parser.add_argument("--overlap-tokens", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()

    pipeline = KnowledgeIndexingPipeline(
        canonical_docs_path=args.docs_path,
        chunks_path=args.chunks_path,
        vector_store_dir=args.vector_store_dir,
        embedding_model_name=args.model_name,
        target_tokens=args.target_tokens,
        overlap_tokens=args.overlap_tokens,
        batch_size=args.batch_size
    )
    results = pipeline.run_all()
    print("\n========== STAGE 2 INDEXING SUMMARY ==========")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
