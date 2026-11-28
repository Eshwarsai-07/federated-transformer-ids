import re
from pathlib import Path
from typing import Any
from data.ingestion.schema import CanonicalDocument


class NistPublicationParser:
    """
    Parses NIST Cybersecurity Publications (e.g. NIST SP 800-61 Rev. 3 / Incident Response).
    Supports:
    - Official PDF files (extracted page by page via pypdf)
    - Plain text / Markdown files (.txt, .md)
    Splits into structured sections by section headers while preserving document and section metadata.
    """
    SOURCE_NAME = "NIST SP 800-61"
    OFFICIAL_URL = "https://csrc.nist.gov/pubs/sp/800/61/r3/final"
    OFFICIAL_PDF_URL = "https://nvlpubs.nist.gov/nistpubs/SpecialPublications/NIST.SP.800-61r3.pdf"

    @classmethod
    def extract_text_from_file(cls, file_path: Path) -> str:
        suffix = file_path.suffix.lower()
        if suffix == ".pdf":
            try:
                import pypdf
                reader = pypdf.PdfReader(str(file_path))
                pages_text = []
                for p in reader.pages:
                    txt = p.extract_text()
                    if txt:
                        pages_text.append(txt)
                return "\n".join(pages_text)
            except ImportError:
                raise ImportError("pypdf is required to extract text from NIST PDF files.")
        else:
            with open(file_path, "r", encoding="utf-8") as f:
                return f.read()

    @classmethod
    def parse(
        cls,
        file_path: str | Path,
        doc_title: str = "NIST SP 800-61 Rev. 3: Incident Response Recommendations"
    ) -> list[CanonicalDocument]:
        file_path = Path(file_path)
        if not file_path.is_file():
            raise FileNotFoundError(f"NIST publication file not found: {file_path}")

        raw_text = cls.extract_text_from_file(file_path)

        if not raw_text.strip():
            return []

        lines = raw_text.splitlines()
        sections: list[tuple[str, str, list[str]]] = []
        current_sec_id = ""
        current_sec_title = ""
        current_lines: list[str] = []

        header_pattern = re.compile(
            r"^(?:#{1,3}\s+|SECTION\s+[\d\.]+|[\d]+\.[\d]*\s+)([A-Za-z0-9\s\-_:\(\)]+)",
            re.IGNORECASE
        )

        for line in lines:
            stripped = line.strip()
            match = header_pattern.match(stripped)
            if match and len(current_lines) > 0 and any(l.strip() for l in current_lines):
                sec_text = "\n".join(current_lines).strip()
                if sec_text:
                    title_to_save = current_sec_title if current_sec_title else "Overview & Introduction"
                    id_to_save = current_sec_id if current_sec_id else "Overview"
                    sections.append((id_to_save, title_to_save, current_lines))
                current_sec_title = stripped.lstrip("#").strip()
                clean_id = re.sub(r"[^A-Za-z0-9_]", "_", current_sec_title[:30]).strip("_")
                current_sec_id = clean_id if clean_id else "Section"
                current_lines = [line]
            else:
                if not current_sec_title and match:
                    current_sec_title = stripped.lstrip("#").strip()
                    clean_id = re.sub(r"[^A-Za-z0-9_]", "_", current_sec_title[:30]).strip("_")
                    current_sec_id = clean_id if clean_id else "Section"
                current_lines.append(line)

        if current_lines:
            sec_text = "\n".join(current_lines).strip()
            if sec_text:
                title_to_save = current_sec_title if current_sec_title else "Overview & Introduction"
                id_to_save = current_sec_id if current_sec_id else "Section"
                sections.append((id_to_save, title_to_save, current_lines))

        documents: list[CanonicalDocument] = []
        for idx, (sec_id, sec_title, sec_lines) in enumerate(sections):
            content = "\n".join(sec_lines).strip()
            if not content or len(content) < 40:
                continue

            ref_id = f"SP800-61r3-Sec{idx+1}-{sec_id[:20]}"
            doc_id = f"nist_{ref_id.lower().replace('-', '_')}"

            doc = CanonicalDocument(
                document_id=doc_id,
                source=cls.SOURCE_NAME,
                reference_id=ref_id,
                title=f"{doc_title} - {sec_title}",
                content=content,
                url=cls.OFFICIAL_URL,
                document_type="guideline_section",
                metadata={
                    "publication": "NIST SP 800-61 Rev. 3",
                    "section_index": idx + 1,
                    "section_title": sec_title,
                    "word_count": len(content.split()),
                    "original_file": file_path.name
                }
            )
            documents.append(doc)

        return documents
