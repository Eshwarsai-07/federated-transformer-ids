import argparse
import json
import logging
import urllib.request
from pathlib import Path
from typing import Any

from data.ingestion.schema import CanonicalDocument
from data.ingestion.mitre_parser import MitreAttackParser
from data.ingestion.cisa_parser import CisaKevParser
from data.ingestion.nist_parser import NistPublicationParser

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("rag_ingestion")

# Official public download URLs
MITRE_ENTERPRISE_URL = "https://raw.githubusercontent.com/mitre-attack/attack-stix-data/master/enterprise-attack/enterprise-attack.json"
CISA_KEV_URL = "https://www.cisa.gov/sites/default/files/feeds/known_exploited_vulnerabilities.json"
NIST_SP_800_61_URL = "https://csrc.nist.gov/pubs/sp/800/61/r3/final"


class KnowledgeIngestionPipeline:
    def __init__(
        self,
        raw_dir: str | Path = "data/knowledge_base/raw",
        processed_dir: str | Path = "data/knowledge_base/processed"
    ):
        self.raw_dir = Path(raw_dir)
        self.processed_dir = Path(processed_dir)
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        self.processed_dir.mkdir(parents=True, exist_ok=True)

    def download_file(self, url: str, dest_path: Path, timeout: int = 60) -> bool:
        logger.info(f"Downloading from {url} to {dest_path}...")
        try:
            req = urllib.request.Request(
                url,
                headers={"User-Agent": "Cybersecurity-IDS-RAG-Ingestion/1.0"}
            )
            with urllib.request.urlopen(req, timeout=timeout) as response:
                content = response.read()
            with open(dest_path, "wb") as f:
                f.write(content)
            logger.info(f"Downloaded {dest_path.name} ({len(content):,} bytes).")
            return True
        except Exception as e:
            logger.error(f"Failed to download {url}: {e}")
            return False

    def ingest_mitre(self, force_download: bool = False, local_file: Path | None = None) -> list[CanonicalDocument]:
        raw_file = local_file or (self.raw_dir / "enterprise-attack.json")
        if force_download or not raw_file.is_file():
            success = self.download_file(MITRE_ENTERPRISE_URL, raw_file)
            if not success:
                logger.warning("MITRE download failed; skipping or using cached file if available.")

        if not raw_file.is_file():
            logger.error(f"MITRE STIX raw file not available at {raw_file}")
            return []

        logger.info(f"Parsing MITRE ATT&CK STIX from {raw_file}...")
        docs = MitreAttackParser.parse(raw_file)
        logger.info(f"Extracted {len(docs)} canonical MITRE ATT&CK documents.")
        return docs

    def ingest_cisa_kev(self, force_download: bool = False, local_file: Path | None = None) -> list[CanonicalDocument]:
        raw_file = local_file or (self.raw_dir / "known_exploited_vulnerabilities.json")
        if force_download or not raw_file.is_file():
            success = self.download_file(CISA_KEV_URL, raw_file)
            if not success:
                logger.warning("CISA KEV download failed; skipping or using cached file if available.")

        if not raw_file.is_file():
            logger.error(f"CISA KEV raw file not available at {raw_file}")
            return []

        logger.info(f"Parsing CISA KEV catalog from {raw_file}...")
        docs = CisaKevParser.parse(raw_file)
        logger.info(f"Extracted {len(docs)} canonical CISA KEV documents.")
        return docs

    def ingest_nist(self, force_download: bool = False, local_file: Path | None = None) -> list[CanonicalDocument]:
        pdf_file = self.raw_dir / "NIST.SP.800-61r3.pdf"
        txt_file = self.raw_dir / "nist_sp_800_61_r3.txt"
        raw_file = local_file or (pdf_file if pdf_file.is_file() else txt_file)

        if not raw_file.is_file():
            logger.warning(f"NIST SP 800-61 publication file not found at {raw_file}.")
            return []

        logger.info(f"Parsing NIST Cybersecurity publication from {raw_file}...")
        docs = NistPublicationParser.parse(raw_file)
        logger.info(f"Extracted {len(docs)} canonical NIST publication documents.")
        return docs

    def run_all(
        self,
        force_download: bool = False,
        sources: list[str] | None = None
    ) -> dict[str, Any]:
        target_sources = [s.lower() for s in (sources or ["mitre", "cisa", "nist"])]
        summary: dict[str, Any] = {"counts": {}, "status": {}}
        all_docs: list[CanonicalDocument] = []

        # 1. MITRE ATT&CK
        if "mitre" in target_sources:
            try:
                mitre_docs = self.ingest_mitre(force_download=force_download)
                summary["counts"]["MITRE ATT&CK"] = len(mitre_docs)
                summary["status"]["MITRE ATT&CK"] = "SUCCESS" if mitre_docs else "NO_DATA"
                all_docs.extend(mitre_docs)
            except Exception as e:
                logger.error(f"Error in MITRE ingestion: {e}", exc_info=True)
                summary["status"]["MITRE ATT&CK"] = f"ERROR: {str(e)}"

        # 2. CISA KEV
        if "cisa" in target_sources:
            try:
                cisa_docs = self.ingest_cisa_kev(force_download=force_download)
                summary["counts"]["CISA KEV"] = len(cisa_docs)
                summary["status"]["CISA KEV"] = "SUCCESS" if cisa_docs else "NO_DATA"
                all_docs.extend(cisa_docs)
            except Exception as e:
                logger.error(f"Error in CISA KEV ingestion: {e}", exc_info=True)
                summary["status"]["CISA KEV"] = f"ERROR: {str(e)}"

        # 3. NIST
        if "nist" in target_sources:
            try:
                nist_docs = self.ingest_nist(force_download=force_download)
                summary["counts"]["NIST SP 800-61"] = len(nist_docs)
                summary["status"]["NIST SP 800-61"] = "SUCCESS" if nist_docs else "NO_DATA"
                all_docs.extend(nist_docs)
            except Exception as e:
                logger.error(f"Error in NIST ingestion: {e}", exc_info=True)
                summary["status"]["NIST SP 800-61"] = f"ERROR: {str(e)}"

        # Deduplicate deterministically by document_id
        unique_docs: dict[str, CanonicalDocument] = {}
        duplicates_removed = 0
        for doc in all_docs:
            if doc.document_id in unique_docs:
                duplicates_removed += 1
            else:
                unique_docs[doc.document_id] = doc

        final_docs = list(unique_docs.values())
        summary["total_unique_documents"] = len(final_docs)
        summary["duplicates_removed"] = duplicates_removed

        # Persist as JSONL
        output_file = self.processed_dir / "canonical_documents.jsonl"
        with open(output_file, "w", encoding="utf-8") as f:
            for doc in final_docs:
                f.write(doc.model_dump_json() + "\n")

        summary["output_file"] = str(output_file)
        logger.info(
            f"Ingestion complete: {len(final_docs)} total unique canonical documents saved to {output_file}."
        )
        return summary


def main():
    parser = argparse.ArgumentParser(description="Cybersecurity Knowledge Ingestion Pipeline")
    parser.add_argument("--force-download", action="store_true", help="Force redownload of external sources")
    parser.add_argument("--sources", nargs="+", default=["mitre", "cisa", "nist"], help="Sources to ingest")
    parser.add_argument("--raw-dir", default="data/knowledge_base/raw", help="Path to raw storage directory")
    parser.add_argument("--processed-dir", default="data/knowledge_base/processed", help="Path to processed storage directory")
    args = parser.parse_args()

    pipeline = KnowledgeIngestionPipeline(raw_dir=args.raw_dir, processed_dir=args.processed_dir)
    res = pipeline.run_all(force_download=args.force_download, sources=args.sources)
    print("\n========== INGESTION SUMMARY ==========")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
