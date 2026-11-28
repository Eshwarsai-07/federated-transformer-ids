import hashlib
from datetime import datetime, timezone
from typing import Any
from pydantic import BaseModel, Field, model_validator


class CanonicalDocument(BaseModel):
    document_id: str
    source: str  # "MITRE ATT&CK", "CISA KEV", "NIST SP 800-61"
    reference_id: str  # e.g. "T1498.001", "CVE-2023-38606", "NIST-SP-800-61r3-Sec3.2"
    title: str
    content: str
    url: str
    document_type: str  # "attack_pattern", "mitigation", "vulnerability", "guideline_section"
    metadata: dict[str, Any] = Field(default_factory=dict)
    ingested_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    content_hash: str = ""

    def compute_hash(self) -> str:
        # Canonical hash strictly on normalized content body
        normalized_content = self.content.strip().encode("utf-8")
        return hashlib.sha256(normalized_content).hexdigest()

    @model_validator(mode="after")
    def validate_content_hash(self) -> "CanonicalDocument":
        expected_hash = self.compute_hash()
        if not self.content_hash:
            self.content_hash = expected_hash
        elif self.content_hash != expected_hash:
            raise ValueError(
                f"Content hash mismatch: supplied '{self.content_hash}' != expected '{expected_hash}'"
            )
        return self
