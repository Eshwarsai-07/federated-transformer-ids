import json
from pathlib import Path
from typing import Any
from data.ingestion.schema import CanonicalDocument


class CisaKevParser:
    """
    Parses official CISA Known Exploited Vulnerabilities (KEV) JSON catalog.
    Source format:
    {
      "title": "CISA Catalog of Known Exploited Vulnerabilities",
      "catalogVersion": "...",
      "vulnerabilities": [
         {
           "cveID": "CVE-...",
           "vendorProject": "...",
           "product": "...",
           "vulnerabilityName": "...",
           "dateAdded": "...",
           "shortDescription": "...",
           "requiredAction": "...",
           "dueDate": "...",
           "knownRansomwareCampaignUse": "...",
           "notes": "...",
           "cwes": [...]
         }
      ]
    }
    """
    SOURCE_NAME = "CISA KEV"

    @staticmethod
    def parse(file_path: str | Path) -> list[CanonicalDocument]:
        file_path = Path(file_path)
        if not file_path.is_file():
            raise FileNotFoundError(f"CISA KEV file not found: {file_path}")

        with open(file_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        if "vulnerabilities" not in data or not isinstance(data.get("vulnerabilities"), list):
            raise ValueError("CISA KEV JSON must contain a 'vulnerabilities' list.")

        vulnerabilities = data.get("vulnerabilities", [])

        documents: list[CanonicalDocument] = []

        for item in vulnerabilities:
            cve_id = item.get("cveID", "").strip()
            vendor = item.get("vendorProject", "").strip()
            product = item.get("product", "").strip()
            vuln_name = item.get("vulnerabilityName", "").strip()
            desc = item.get("shortDescription", "").strip()
            action = item.get("requiredAction", "").strip()
            date_added = item.get("dateAdded", "").strip()
            due_date = item.get("dueDate", "").strip()
            ransomware = item.get("knownRansomwareCampaignUse", "").strip()
            notes = item.get("notes", "").strip()
            cwes = item.get("cwes", [])

            if not cve_id:
                continue

            title = vuln_name if vuln_name else f"{vendor} {product} Vulnerability ({cve_id})"

            content_parts = [
                f"Vulnerability: {title} ({cve_id})",
                f"Vendor/Product: {vendor} - {product}",
                f"Description: {desc}",
                f"Required Mitigation Action: {action}",
                f"Remediation Due Date: {due_date}",
                f"Ransomware Campaign Use: {ransomware}"
            ]
            if notes:
                content_parts.append(f"Notes: {notes}")
            if cwes:
                content_parts.append(f"Common Weakness Enumerations: {', '.join(cwes)}")

            doc = CanonicalDocument(
                document_id=f"cisa_kev_{cve_id.lower().replace('-', '_')}",
                source=CisaKevParser.SOURCE_NAME,
                reference_id=cve_id,
                title=title,
                content="\n\n".join(content_parts),
                url=f"https://nvd.nist.gov/vuln/detail/{cve_id}",
                document_type="vulnerability",
                metadata={
                    "cve_id": cve_id,
                    "vendor": vendor,
                    "product": product,
                    "date_added": date_added,
                    "due_date": due_date,
                    "ransomware_campaign_use": ransomware,
                    "cwes": cwes
                }
            )
            documents.append(doc)

        return documents
