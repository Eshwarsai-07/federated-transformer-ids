import re
from typing import Any, Callable
from data.ingestion.schema import CanonicalDocument
from data.indexing.schema import CanonicalChunk


class SourceAwareChunker:
    """
    Source-aware adaptive chunker for MITRE ATT&CK, CISA KEV, and NIST SP 800-61.
    - Uses model tokenizer token counts (or whitespace surrogate for offline testing).
    - Target: ~200 tokens with ~30 token overlap.
    - Enforces maximum sequence length limit (e.g. 256 tokens for all-MiniLM-L6-v2).
    - Preserves semantic units for MITRE techniques, mitigations, and isolated CVE records.
    """
    def __init__(
        self,
        target_tokens: int = 200,
        overlap_tokens: int = 30,
        max_model_tokens: int = 256,
        tokenizer: Any = None
    ):
        if tokenizer is not None:
            tok_max = getattr(tokenizer, "model_max_length", None)
            if tok_max is not None and isinstance(tok_max, int) and 0 < tok_max < 100000:
                max_model_tokens = min(max_model_tokens, tok_max)

        self.max_model_tokens = max_model_tokens
        self.target_tokens = min(target_tokens, self.max_model_tokens)
        self.overlap_tokens = min(overlap_tokens, max(self.target_tokens // 2, 1))
        self.tokenizer = tokenizer

    def count_tokens(self, text: str) -> int:
        if self.tokenizer is not None:
            if hasattr(self.tokenizer, "encode"):
                return len(self.tokenizer.encode(text, add_special_tokens=False))
            elif callable(self.tokenizer):
                res = self.tokenizer(text)
                if isinstance(res, (list, tuple)):
                    return len(res)
                if hasattr(res, "get") and "input_ids" in res:
                    return len(res["input_ids"])
                if hasattr(res, "input_ids"):
                    return len(res.input_ids)
        # Deterministic whitespace-split surrogate for testing when tokenizer is None
        return len(text.split())

    def split_text_into_token_chunks(self, text: str, heading_context: str = "") -> list[tuple[str, int]]:
        """
        Splits text into passages targeting self.target_tokens with self.overlap_tokens overlap,
        preferring paragraph or sentence boundaries, and strictly capping at self.max_model_tokens.
        """
        paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
        if not paragraphs:
            paragraphs = [text.strip()] if text.strip() else []

        chunks: list[tuple[str, int]] = []
        current_passages: list[str] = []
        current_len = 0

        heading_prefix = f"[{heading_context}]\n" if heading_context else ""
        heading_tokens = self.count_tokens(heading_prefix) if heading_prefix else 0

        effective_target = max(self.target_tokens - heading_tokens, 10)
        effective_max = max(self.max_model_tokens - heading_tokens, 10)

        for para in paragraphs:
            para_tokens = self.count_tokens(para)

            # If a single paragraph is longer than effective target, split on sentence/word boundaries
            if para_tokens > effective_target:
                sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", para) if s.strip()]
                # If cannot split by sentence punctuation, split by words
                if len(sentences) <= 1:
                    words = para.split()
                    step = max(effective_target, 1)
                    sentences = [" ".join(words[i:i + step]) for i in range(0, len(words), step)]

                for sent in sentences:
                    sent_tokens = self.count_tokens(sent)
                    # If single sentence exceeds effective_max, split further into words
                    if sent_tokens > effective_max:
                        words = sent.split()
                        step = max(effective_target, 1)
                        sub_sents = [" ".join(words[i:i + step]) for i in range(0, len(words), step)]
                    else:
                        sub_sents = [sent]

                    for sub_sent in sub_sents:
                        sub_tokens = self.count_tokens(sub_sent)
                        if current_len + sub_tokens > effective_target and current_passages:
                            chunk_body = heading_prefix + " ".join(current_passages)
                            total_toks = self.count_tokens(chunk_body)
                            chunks.append((chunk_body.strip(), total_toks))
                            # Keep overlap
                            overlap_passages = []
                            overlap_len = 0
                            for p in reversed(current_passages):
                                p_tok = self.count_tokens(p)
                                if overlap_len + p_tok <= self.overlap_tokens:
                                    overlap_passages.insert(0, p)
                                    overlap_len += p_tok
                                else:
                                    break
                            current_passages = overlap_passages + [sub_sent]
                            current_len = overlap_len + sub_tokens
                        else:
                            current_passages.append(sub_sent)
                            current_len += sub_tokens
            else:
                if current_len + para_tokens > effective_target and current_passages:
                    chunk_body = heading_prefix + "\n\n".join(current_passages)
                    total_toks = self.count_tokens(chunk_body)
                    chunks.append((chunk_body, total_toks))
                    # Overlap
                    overlap_passages = []
                    overlap_len = 0
                    for p in reversed(current_passages):
                        p_tok = self.count_tokens(p)
                        if overlap_len + p_tok <= self.overlap_tokens:
                            overlap_passages.insert(0, p)
                            overlap_len += p_tok
                        else:
                            break
                    current_passages = overlap_passages + [para]
                    current_len = overlap_len + para_tokens
                else:
                    current_passages.append(para)
                    current_len += para_tokens

        if current_passages:
            chunk_body = heading_prefix + "\n\n".join(current_passages) if "\n\n" in text else heading_prefix + " ".join(current_passages)
            total_toks = self.count_tokens(chunk_body)
            chunks.append((chunk_body.strip(), total_toks))

        return chunks

    def chunk_document(self, doc: CanonicalDocument) -> list[CanonicalChunk]:
        raw_content = doc.content.strip()
        if not raw_content:
            return []

        doc_tokens = self.count_tokens(raw_content)

        # Source strategy 1: CISA KEV (Always single independent unit per CVE unless exceeding max limit)
        if doc.source == "CISA KEV":
            if doc_tokens <= min(int(self.target_tokens * 1.5), self.max_model_tokens):
                chunk = CanonicalChunk(
                    chunk_id=f"{doc.document_id}_chk0",
                    document_id=doc.document_id,
                    source=doc.source,
                    reference_id=doc.reference_id,
                    title=doc.title,
                    content=raw_content,
                    url=doc.url,
                    document_type=doc.document_type,
                    chunk_index=0,
                    token_count=doc_tokens,
                    metadata=dict(doc.metadata)
                )
                return [chunk]
            else:
                passages = self.split_text_into_token_chunks(raw_content, heading_context=doc.title)
                chunks = []
                for idx, (txt, toks) in enumerate(passages):
                    chunks.append(
                        CanonicalChunk(
                            chunk_id=f"{doc.document_id}_chk{idx}",
                            document_id=doc.document_id,
                            source=doc.source,
                            reference_id=doc.reference_id,
                            title=doc.title,
                            content=txt,
                            url=doc.url,
                            document_type=doc.document_type,
                            chunk_index=idx,
                            token_count=toks,
                            metadata=dict(doc.metadata)
                        )
                    )
                return chunks

        # Source strategy 2: MITRE ATT&CK (Keep techniques and mitigations intact if <= target * 1.35 and <= max)
        elif doc.source == "MITRE ATT&CK":
            if doc_tokens <= min(int(self.target_tokens * 1.35), self.max_model_tokens):
                chunk = CanonicalChunk(
                    chunk_id=f"{doc.document_id}_chk0",
                    document_id=doc.document_id,
                    source=doc.source,
                    reference_id=doc.reference_id,
                    title=doc.title,
                    content=raw_content,
                    url=doc.url,
                    document_type=doc.document_type,
                    chunk_index=0,
                    token_count=doc_tokens,
                    metadata=dict(doc.metadata)
                )
                return [chunk]
            else:
                passages = self.split_text_into_token_chunks(raw_content, heading_context=f"{doc.title} ({doc.reference_id})")
                chunks = []
                for idx, (txt, toks) in enumerate(passages):
                    chunks.append(
                        CanonicalChunk(
                            chunk_id=f"{doc.document_id}_chk{idx}",
                            document_id=doc.document_id,
                            source=doc.source,
                            reference_id=doc.reference_id,
                            title=f"{doc.title} (Part {idx+1})",
                            content=txt,
                            url=doc.url,
                            document_type=doc.document_type,
                            chunk_index=idx,
                            token_count=toks,
                            metadata=dict(doc.metadata)
                        )
                    )
                return chunks

        # Source strategy 3: NIST SP 800-61 (Section passages with heading context)
        else:
            sec_heading = doc.metadata.get("section_title", doc.title)
            passages = self.split_text_into_token_chunks(raw_content, heading_context=sec_heading)
            chunks = []
            for idx, (txt, toks) in enumerate(passages):
                chunks.append(
                    CanonicalChunk(
                        chunk_id=f"{doc.document_id}_chk{idx}",
                        document_id=doc.document_id,
                        source=doc.source,
                        reference_id=doc.reference_id,
                        title=f"{doc.title} (Part {idx+1})" if len(passages) > 1 else doc.title,
                        content=txt,
                        url=doc.url,
                        document_type=doc.document_type,
                        chunk_index=idx,
                        token_count=toks,
                        metadata=dict(doc.metadata)
                    )
                )
            return chunks
