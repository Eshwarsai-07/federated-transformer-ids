import hashlib
from typing import Any
from pydantic import BaseModel, Field, model_validator


class CanonicalChunk(BaseModel):
    chunk_id: str
    document_id: str
    source: str  # "MITRE ATT&CK", "CISA KEV", "NIST SP 800-61"
    reference_id: str  # e.g. "T1498.001", "CVE-2023-38606", "NIST-SP-800-61r3-Sec3.2"
    title: str
    content: str
    url: str
    document_type: str  # "attack_pattern", "mitigation", "vulnerability", "guideline_section"
    chunk_index: int = 0
    token_count: int = 0
    metadata: dict[str, Any] = Field(default_factory=dict)
    content_hash: str = ""

    def compute_hash(self) -> str:
        # Canonical hash strictly on normalized chunk content
        normalized = self.content.strip().encode("utf-8")
        return hashlib.sha256(normalized).hexdigest()

    @model_validator(mode="after")
    def validate_content_hash(self) -> "CanonicalChunk":
        expected_hash = self.compute_hash()
        if not self.content_hash:
            self.content_hash = expected_hash
        elif self.content_hash != expected_hash:
            raise ValueError(
                f"Chunk hash mismatch: supplied '{self.content_hash}' != expected '{expected_hash}'"
            )
        return self
