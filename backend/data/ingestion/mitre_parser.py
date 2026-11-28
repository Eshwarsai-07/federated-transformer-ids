import json
from pathlib import Path
from typing import Any, Iterator
from data.ingestion.schema import CanonicalDocument


class MitreAttackParser:
    """
    Parses official MITRE ATT&CK Enterprise STIX 2.1 JSON dataset.
    Extracts attack-pattern and course-of-action (mitigation) objects
    along with relationship mappings.
    """
    SOURCE_NAME = "MITRE ATT&CK"

    @staticmethod
    def parse(file_path: str | Path) -> list[CanonicalDocument]:
        file_path = Path(file_path)
        if not file_path.is_file():
            raise FileNotFoundError(f"MITRE STIX file not found: {file_path}")

        with open(file_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        if "objects" not in data or not isinstance(data.get("objects"), list):
            raise ValueError("STIX JSON must contain an 'objects' list.")

        objects = data.get("objects", [])

        # Pass 1: Build relationship maps (mitigates: mitigation_stix_id -> list of attack_pattern_stix_ids)
        mitigation_to_techniques: dict[str, list[str]] = {}
        for obj in objects:
            if obj.get("type") == "relationship" and obj.get("relationship_type") == "mitigates":
                source_ref = obj.get("source_ref")
                target_ref = obj.get("target_ref")
                if source_ref and target_ref:
                    mitigation_to_techniques.setdefault(source_ref, []).append(target_ref)

        documents: list[CanonicalDocument] = []

        # Pass 2: Extract attack-patterns and course-of-action
        for obj in objects:
            # Skip deprecated or revoked objects
            if obj.get("x_mitre_deprecated", False) or obj.get("revoked", False):
                continue

            obj_type = obj.get("type")
            stix_id = obj.get("id", "")
            name = obj.get("name", "").strip()
            description = obj.get("description", "").strip()

            if not name or not description:
                continue

            ext_refs = obj.get("external_references", [])
            mitre_ref_id = ""
            mitre_url = ""
            for ref in ext_refs:
                if ref.get("source_name") in ("mitre-attack", "mitre-enterprise-attack"):
                    mitre_ref_id = ref.get("external_id", "")
                    mitre_url = ref.get("url", "")
                    break

            if not mitre_ref_id:
                mitre_ref_id = stix_id

            if obj_type == "attack-pattern":
                tactics = [
                    phase.get("phase_name", "")
                    for phase in obj.get("kill_chain_phases", [])
                    if phase.get("kill_chain_name") == "mitre-attack"
                ]
                platforms = obj.get("x_mitre_platforms", [])
                detection = obj.get("x_mitre_detection", "")
                is_subtechnique = obj.get("x_mitre_is_subtechnique", False)

                content_parts = [
                    f"Technique: {name} ({mitre_ref_id})",
                    f"Tactics: {', '.join(tactics) if tactics else 'N/A'}",
                    f"Platforms: {', '.join(platforms) if platforms else 'N/A'}",
                    f"Description: {description}"
                ]
                if detection:
                    content_parts.append(f"Detection Guidance: {detection}")

                doc = CanonicalDocument(
                    document_id=f"mitre_{mitre_ref_id.lower().replace('.', '_')}",
                    source=MitreAttackParser.SOURCE_NAME,
                    reference_id=mitre_ref_id,
                    title=name,
                    content="\n\n".join(content_parts),
                    url=mitre_url or f"https://attack.mitre.org/techniques/{mitre_ref_id.replace('.', '/')}",
                    document_type="attack_pattern",
                    metadata={
                        "stix_id": stix_id,
                        "tactics": tactics,
                        "platforms": platforms,
                        "is_subtechnique": is_subtechnique,
                        "network_related": any(
                            p.lower() in ("network", "cloud") or "network" in description.lower()
                            for p in platforms
                        )
                    }
                )
                documents.append(doc)

            elif obj_type == "course-of-action":
                mitigated_tech_stix_ids = mitigation_to_techniques.get(stix_id, [])

                content_parts = [
                    f"Mitigation: {name} ({mitre_ref_id})",
                    f"Description: {description}"
                ]

                doc = CanonicalDocument(
                    document_id=f"mitre_mitigation_{mitre_ref_id.lower().replace('.', '_')}",
                    source=MitreAttackParser.SOURCE_NAME,
                    reference_id=mitre_ref_id,
                    title=f"Mitigation: {name}",
                    content="\n\n".join(content_parts),
                    url=mitre_url or f"https://attack.mitre.org/mitigations/{mitre_ref_id}",
                    document_type="mitigation",
                    metadata={
                        "stix_id": stix_id,
                        "mitigates_count": len(mitigated_tech_stix_ids),
                        "mitigated_stix_ids": mitigated_tech_stix_ids
                    }
                )
                documents.append(doc)

        return documents
