"""
PDF security incident report generator for Federated Transformer IDS.

Generates a formal, professionally styled multi-page PDF document
from a stored Incident record using ReportLab Platypus components.
Uses an in-memory BytesIO buffer without writing files to disk.
"""

import io
import json
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional
from xml.sax.saxutils import escape as xml_escape

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    KeepTogether,
    HRFlowable
)
from reportlab.pdfgen import canvas


class NumberedCanvas(canvas.Canvas):
    """
    Two-pass canvas that computes and prints running headers and total page counts.
    (e.g., 'Page 1 of 4').
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._saved_page_states = []

    def showPage(self):
        self._saved_page_states.append(dict(self.__dict__))
        self._startPage()

    def save(self):
        num_pages = len(self._saved_page_states)
        for state in self._saved_page_states:
            self.__dict__.update(state)
            self.draw_header_footer(num_pages)
            super().showPage()
        super().save()

    def draw_header_footer(self, page_count: int):
        self.saveState()
        self.setFont("Helvetica", 8)
        self.setFillColor(colors.HexColor("#64748B"))

        # Running Header (pages > 1)
        if self._pageNumber > 1:
            self.drawString(54, 800, "Federated Transformer IDS — Security Incident Assessment")
            self.drawRightString(541, 800, "CONFIDENTIAL / INTERNAL")
            self.setStrokeColor(colors.HexColor("#CBD5E1"))
            self.setLineWidth(0.5)
            self.line(54, 794, 541, 794)

        # Running Footer (all pages)
        self.setStrokeColor(colors.HexColor("#CBD5E1"))
        self.setLineWidth(0.5)
        self.line(54, 45, 541, 45)
        self.drawString(54, 32, "Automated Security Report • Generated via Dual-Head FT-Transformer & Cybersecurity RAG")
        self.drawRightString(541, 32, f"Page {self._pageNumber} of {page_count}")
        self.restoreState()


def _sanitize(val: Any) -> str:
    """Escapes special XML/HTML entities for ReportLab Paragraphs and replaces unsupported characters."""
    if val is None:
        return "N/A"
    text = str(val)
    # Replace non-standard unicode dashes / quotes that might break ReportLab Helvetica
    text = text.replace("\u2011", "-").replace("\u2013", "-").replace("\u2014", "-")
    text = text.replace("\u2018", "'").replace("\u2019", "'").replace("\u201c", '"').replace("\u201d", '"')
    return xml_escape(text)


def _parse_json_field(val: Any) -> Optional[Any]:
    """Helper to safely extract JSON dict/list whether stored as string or already parsed."""
    if val is None:
        return None
    if isinstance(val, (dict, list)):
        return val
    if isinstance(val, str):
        val_str = val.strip()
        if not val_str:
            return None
        try:
            return json.loads(val_str)
        except Exception:
            return None
    return None


def generate_incident_pdf(incident: Any) -> bytes:
    """
    Builds a professional PDF incident report in memory from an Incident record.

    Args:
        incident: An Incident SQLAlchemy instance or dictionary with equivalent fields.

    Returns:
        Raw PDF file bytes.
    """
    buffer = io.BytesIO()

    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        leftMargin=54,
        rightMargin=54,
        topMargin=54,
        bottomMargin=54
    )

    styles = getSampleStyleSheet()

    # Custom typography & styles
    primary_color = colors.HexColor("#0F172A")    # Slate 900
    brand_blue = colors.HexColor("#1D4ED8")       # Blue 700
    text_muted = colors.HexColor("#475569")       # Slate 600

    title_style = ParagraphStyle(
        "DocTitle",
        parent=styles["Heading1"],
        fontName="Helvetica-Bold",
        fontSize=18,
        leading=22,
        textColor=primary_color,
        spaceAfter=3
    )

    subtitle_style = ParagraphStyle(
        "DocSubtitle",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=9.5,
        leading=13,
        textColor=text_muted,
        spaceAfter=10
    )

    h1_style = ParagraphStyle(
        "Heading1_Custom",
        parent=styles["Heading2"],
        fontName="Helvetica-Bold",
        fontSize=11.5,
        leading=15,
        textColor=brand_blue,
        spaceBefore=12,
        spaceAfter=5,
        keepWithNext=True
    )

    h2_style = ParagraphStyle(
        "Heading2_Custom",
        parent=styles["Heading3"],
        fontName="Helvetica-Bold",
        fontSize=9.5,
        leading=13,
        textColor=colors.HexColor("#334155"),
        spaceBefore=7,
        spaceAfter=3,
        keepWithNext=True
    )

    body_style = ParagraphStyle(
        "Body_Custom",
        parent=styles["BodyText"],
        fontName="Helvetica",
        fontSize=8.5,
        leading=12,
        textColor=primary_color
    )

    body_bold = ParagraphStyle(
        "Body_Bold",
        parent=body_style,
        fontName="Helvetica-Bold"
    )

    caption_style = ParagraphStyle(
        "Caption_Custom",
        parent=body_style,
        fontSize=7.5,
        leading=10,
        textColor=text_muted
    )

    disclaimer_style = ParagraphStyle(
        "Disclaimer_Style",
        parent=body_style,
        fontSize=7.5,
        leading=10.5,
        textColor=text_muted
    )

    story = []

    # -------------------------------------------------------------------------
    # A. Report Header
    # -------------------------------------------------------------------------
    gen_time_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    created_at_val = getattr(incident, "created_at", None)
    if isinstance(created_at_val, datetime):
        incident_time_str = created_at_val.strftime("%Y-%m-%d %H:%M:%S UTC")
    else:
        incident_time_str = str(created_at_val or "Unknown")

    incident_id = str(getattr(incident, "incident_id", "N/A"))

    story.append(Paragraph("Federated Transformer IDS", title_style))
    story.append(Paragraph("Network Security Incident Assessment Report & Forensic Evidence", subtitle_style))
    story.append(HRFlowable(width="100%", thickness=1.5, color=brand_blue, spaceBefore=0, spaceAfter=8))

    header_meta_data = [
        [
            Paragraph("<b>Incident UUID:</b>", body_style), Paragraph(f"<code>{_sanitize(incident_id)}</code>", body_style),
            Paragraph("<b>Report Generated:</b>", body_style), Paragraph(_sanitize(gen_time_utc), body_style)
        ],
        [
            Paragraph("<b>Ingestion Source:</b>", body_style), Paragraph(_sanitize(getattr(incident, "source", "single")), body_style),
            Paragraph("<b>Incident Timestamp:</b>", body_style), Paragraph(_sanitize(incident_time_str), body_style)
        ],
        [
            Paragraph("<b>Report Version:</b>", body_style), Paragraph("v1.0 (Dual-Head FT-Transformer RAG)", body_style),
            Paragraph("<b>Classification:</b>", body_style), Paragraph("INTERNAL SECURITY USE ONLY", body_bold)
        ]
    ]

    header_table = Table(header_meta_data, colWidths=[90, 150, 110, 137])
    header_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, -1), colors.HexColor("#F8FAFC")),
        ('BOX', (0, 0), (-1, -1), 0.5, colors.HexColor("#E2E8F0")),
        ('INNERGRID', (0, 0), (-1, -1), 0.5, colors.HexColor("#F1F5F9")),
        ('TOPPADDING', (0, 0), (-1, -1), 4),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 4),
        ('LEFTPADDING', (0, 0), (-1, -1), 6),
        ('RIGHTPADDING', (0, 0), (-1, -1), 6),
    ]))
    story.append(header_table)
    story.append(Spacer(1, 8))

    # -------------------------------------------------------------------------
    # B. Executive Summary Card
    # -------------------------------------------------------------------------
    story.append(Paragraph("1. Executive Summary", h1_style))

    pred_class = str(getattr(incident, "predicted_class", "Unknown"))
    conf = float(getattr(incident, "confidence", 0.0)) * 100.0
    risk_score = float(getattr(incident, "risk_score", 0.0))
    risk_level = str(getattr(incident, "risk_level", "LOW")).upper()
    is_alert = bool(getattr(incident, "alert", False))
    is_anomaly = bool(getattr(incident, "anomaly_detected", False))
    anomaly_score = float(getattr(incident, "anomaly_score", 0.0))

    if risk_level == "CRITICAL":
        risk_color = colors.HexColor("#DC2626")  # Red 600
        risk_bg = colors.HexColor("#FEF2F2")
    elif risk_level == "HIGH":
        risk_color = colors.HexColor("#EA580C")  # Orange 600
        risk_bg = colors.HexColor("#FFF7ED")
    elif risk_level == "MEDIUM":
        risk_color = colors.HexColor("#D97706")  # Amber 600
        risk_bg = colors.HexColor("#FFFBEB")
    else:
        risk_color = colors.HexColor("#16A34A")  # Green 600
        risk_bg = colors.HexColor("#F0FDF4")

    summary_matrix = [
        [
            Paragraph("<b>Predicted Traffic Class:</b>", body_style),
            Paragraph(f"<font color='{risk_color.hexval()}'><b>{_sanitize(pred_class)}</b></font>", body_style),
            Paragraph("<b>Prediction Confidence:</b>", body_style),
            Paragraph(f"<b>{conf:.2f}%</b>", body_style)
        ],
        [
            Paragraph("<b>Fused Risk Score:</b>", body_style),
            Paragraph(f"<font color='{risk_color.hexval()}'><b>{risk_score:.2f} / 100 ({_sanitize(risk_level)})</b></font>", body_style),
            Paragraph("<b>Security Alert Status:</b>", body_style),
            Paragraph(f"<b>{'ALERT TRIGGERED' if is_alert else 'NORMAL MONITORING'}</b>", body_style)
        ],
        [
            Paragraph("<b>Anomaly (Zero-Day) Detected:</b>", body_style),
            Paragraph(f"<b>{'YES (Potential Zero-Day)' if is_anomaly else 'NO (Known Pattern)'}</b>", body_style),
            Paragraph("<b>Anomaly Distance Score:</b>", body_style),
            Paragraph(f"{anomaly_score:.4f}", body_style)
        ]
    ]

    summary_table = Table(summary_matrix, colWidths=[120, 123, 120, 124])
    summary_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, -1), risk_bg),
        ('BOX', (0, 0), (-1, -1), 1, risk_color),
        ('INNERGRID', (0, 0), (-1, -1), 0.5, colors.HexColor("#E2E8F0")),
        ('TOPPADDING', (0, 0), (-1, -1), 4),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 4),
        ('LEFTPADDING', (0, 0), (-1, -1), 8),
        ('RIGHTPADDING', (0, 0), (-1, -1), 8),
    ]))
    story.append(summary_table)

    summary_text = (
        f"The Federated Transformer Intrusion Detection System classified this flow as "
        f"<b>{_sanitize(pred_class)}</b> with <b>{conf:.1f}%</b> confidence. "
        f"Multi-criteria risk scoring assigned a risk evaluation of <b>{risk_score:.1f} ({_sanitize(risk_level)})</b>, "
        f"{'requiring immediate defensive triage' if is_alert else 'within safe operating baseline parameters'}. "
        f"Deterministic autoencoder reconstruction reported an anomaly score of <b>{anomaly_score:.4f}</b> "
        f"({'flagging an out-of-distribution pattern' if is_anomaly else 'conforming to known historical traffic profiles'})."
    )
    story.append(Spacer(1, 4))
    story.append(Paragraph(summary_text, body_style))
    story.append(Spacer(1, 6))

    # -------------------------------------------------------------------------
    # C. Model Prediction & Uncertainty Quantification
    # -------------------------------------------------------------------------
    story.append(Paragraph("2. Model Prediction & Uncertainty Quantification", h1_style))

    pred_entropy = float(getattr(incident, "predictive_entropy", 0.0))
    mutual_info = float(getattr(incident, "mutual_information", 0.0))
    attack_prob = float(getattr(incident, "attack_probability", 0.0)) * 100.0

    class_probs_raw = getattr(incident, "class_probabilities", None)
    class_probs = _parse_json_field(class_probs_raw) or {}
    prob_strs = []
    if isinstance(class_probs, dict):
        for cname, pval in class_probs.items():
            prob_strs.append(f"{cname}: {float(pval)*100.0:.2f}%")
    prob_display = ", ".join(prob_strs) if prob_strs else "Not Available"

    unc_data = [
        [
            Paragraph("<b>Overall Attack Probability:</b>", body_style), Paragraph(f"{attack_prob:.2f}%", body_style),
            Paragraph("<b>Predictive Entropy:</b>", body_style), Paragraph(f"{pred_entropy:.4f} nats", body_style)
        ],
        [
            Paragraph("<b>Mutual Information:</b>", body_style), Paragraph(f"{mutual_info:.4f} nats", body_style),
            Paragraph("<b>MC Dropout Passes:</b>", body_style), Paragraph("20 passes", body_style)
        ],
        [
            Paragraph("<b>Class Distribution:</b>", body_style),
            Paragraph(f"<font size='7'>{_sanitize(prob_display)}</font>", body_style),
            Paragraph("", body_style), Paragraph("", body_style)
        ]
    ]

    unc_table = Table(unc_data, colWidths=[110, 133, 110, 134])
    unc_table.setStyle(TableStyle([
        ('SPAN', (1, 2), (3, 2)),
        ('BACKGROUND', (0, 0), (-1, -1), colors.HexColor("#F8FAFC")),
        ('BOX', (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
        ('INNERGRID', (0, 0), (-1, -1), 0.5, colors.HexColor("#E2E8F0")),
        ('TOPPADDING', (0, 0), (-1, -1), 3),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 3),
        ('LEFTPADDING', (0, 0), (-1, -1), 6),
        ('RIGHTPADDING', (0, 0), (-1, -1), 6),
    ]))
    story.append(unc_table)
    story.append(Spacer(1, 6))

    # -------------------------------------------------------------------------
    # D. Anomaly & Zero-Day Detection
    # -------------------------------------------------------------------------
    story.append(Paragraph("3. Anomaly & Zero-Day Out-of-Distribution Analysis", h1_style))
    anomaly_desc = (
        f"<b>Anomaly Detected:</b> {'YES' if is_anomaly else 'NO'} | "
        f"<b>Autoencoder Reconstruction Distance:</b> {anomaly_score:.4f}<br/>"
        "<i>Contextual Disclaimer:</i> The anomaly detection head evaluates reconstructed latent error against the "
        "empirical normal distribution. An anomaly flag indicates statistical deviation from known training patterns, "
        "which can indicate a novel zero-day attack or previously unseen benign protocol variance. "
        "It should be corroborated with network logs rather than treated as conclusive proof of breach."
    )
    story.append(Paragraph(anomaly_desc, body_style))
    story.append(Spacer(1, 6))

    # -------------------------------------------------------------------------
    # E. SHAP Feature Attribution
    # -------------------------------------------------------------------------
    story.append(Paragraph("4. Explainable AI: SHAP Feature Attributions", h1_style))
    shap_raw = getattr(incident, "shap_explanation", None)
    shap_data = _parse_json_field(shap_raw)

    top_features = []
    if isinstance(shap_data, dict):
        top_features = shap_data.get("top_features", [])

    if top_features and isinstance(top_features, list):
        target_class_display = shap_data.get("explanation_target") or shap_data.get("predicted_class") or pred_class
        base_val = shap_data.get("base_value")
        base_val_str = f" | <b>Base Value:</b> {base_val:.4f}" if isinstance(base_val, (int, float)) else ""
        story.append(Paragraph(f"<b>Explanation Target:</b> {_sanitize(target_class_display)}{base_val_str}", body_style))
        story.append(Spacer(1, 3))

        shap_table_rows = [
            [
                Paragraph("<b>Feature Name</b>", body_bold),
                Paragraph("<b>Observed Value</b>", body_bold),
                Paragraph("<b>SHAP Attribution</b>", body_bold),
                Paragraph("<b>Contribution Impact</b>", body_bold)
            ]
        ]
        for feat in top_features[:10]:
            fname = str(feat.get("feature", "Unknown"))
            rval = str(feat.get("raw_value", "N/A"))
            try:
                sval = float(feat.get("shap_value", 0.0))
                sval_str = f"{sval:+.4f}"
            except Exception:
                sval_str = str(feat.get("shap_value", "0.0"))
            contrib = str(feat.get("contribution", "Attribution"))
            shap_table_rows.append([
                Paragraph(f"<code>{_sanitize(fname)}</code>", body_style),
                Paragraph(_sanitize(rval), body_style),
                Paragraph(sval_str, body_style),
                Paragraph(_sanitize(contrib), body_style)
            ])

        shap_table = Table(shap_table_rows, colWidths=[110, 95, 85, 197])
        shap_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor("#E2E8F0")),
            ('BOX', (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
            ('INNERGRID', (0, 0), (-1, -1), 0.5, colors.HexColor("#F1F5F9")),
            ('TOPPADDING', (0, 0), (-1, -1), 3),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 3),
            ('LEFTPADDING', (0, 0), (-1, -1), 5),
            ('RIGHTPADDING', (0, 0), (-1, -1), 5),
        ]))
        story.append(shap_table)

        # Zero-day context if present in SHAP explanation
        zd_ctx = shap_data.get("zero_day_context")
        if isinstance(zd_ctx, dict) and zd_ctx.get("disclaimer"):
            story.append(Spacer(1, 3))
            story.append(Paragraph(f"<b>Zero-Day Attribution Note:</b> {_sanitize(zd_ctx.get('disclaimer'))}", caption_style))

        story.append(Spacer(1, 3))
        story.append(Paragraph(
            "<i>Note: SHAP values represent localized model feature contributions toward the predicted class. "
            "They explain model reasoning rather than direct network causality.</i>",
            caption_style
        ))
    else:
        story.append(Paragraph(
            "<i>SHAP explanation was not generated or associated with this incident.</i>",
            body_style
        ))
    story.append(Spacer(1, 6))

    # -------------------------------------------------------------------------
    # F. RAG-Based Security Intelligence Analysis
    # -------------------------------------------------------------------------
    story.append(Paragraph("5. Threat Intelligence & RAG Cybersecurity Analysis", h1_style))
    rag_raw = getattr(incident, "security_analysis", None)
    rag_data = _parse_json_field(rag_raw)

    if isinstance(rag_data, dict) and (rag_data.get("threat_overview") or rag_data.get("technical_analysis")):
        overview = rag_data.get("threat_overview", {}) or {}
        analysis_body = str(overview.get("summary", "No summary provided."))
        attack_category = str(overview.get("attack_category", "N/A"))
        conf_interp = str(overview.get("confidence_interpretation", "N/A"))
        severity = str(overview.get("severity_assessment", risk_level))

        # Overview Table
        story.append(Paragraph("<b>Threat Overview & Severity Assessment:</b>", h2_style))
        overview_grid = [
            [
                Paragraph("<b>Attack Category:</b>", body_style), Paragraph(_sanitize(attack_category), body_style),
                Paragraph("<b>Assessed Severity:</b>", body_style), Paragraph(f"<b>{_sanitize(severity)}</b>", body_style)
            ],
            [
                Paragraph("<b>Summary:</b>", body_style), Paragraph(_sanitize(analysis_body), body_style),
                Paragraph("", body_style), Paragraph("", body_style)
            ],
            [
                Paragraph("<b>Confidence Context:</b>", body_style), Paragraph(_sanitize(conf_interp), body_style),
                Paragraph("", body_style), Paragraph("", body_style)
            ]
        ]
        ov_table = Table(overview_grid, colWidths=[105, 138, 105, 139])
        ov_table.setStyle(TableStyle([
            ('SPAN', (1, 1), (3, 1)),
            ('SPAN', (1, 2), (3, 2)),
            ('BACKGROUND', (0, 0), (-1, -1), colors.HexColor("#F8FAFC")),
            ('BOX', (0, 0), (-1, -1), 0.5, colors.HexColor("#E2E8F0")),
            ('INNERGRID', (0, 0), (-1, -1), 0.5, colors.HexColor("#F1F5F9")),
            ('TOPPADDING', (0, 0), (-1, -1), 3),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 3),
            ('LEFTPADDING', (0, 0), (-1, -1), 5),
            ('RIGHTPADDING', (0, 0), (-1, -1), 5),
        ]))
        story.append(ov_table)
        story.append(Spacer(1, 5))

        # Technical Analysis Section
        tech_analysis = rag_data.get("technical_analysis", {}) or {}
        if isinstance(tech_analysis, dict):
            story.append(Paragraph("<b>Technical Analysis Details:</b>", h2_style))
            ids_obs = tech_analysis.get("ids_observations")
            shap_fa = tech_analysis.get("shap_feature_analysis")
            ano_fa = tech_analysis.get("anomaly_status_analysis")

            if ids_obs:
                story.append(Paragraph(f"• <b>IDS Observations:</b> {_sanitize(ids_obs)}", body_style))
            if shap_fa:
                story.append(Paragraph(f"• <b>SHAP Feature Analysis:</b> {_sanitize(shap_fa)}", body_style))
            if ano_fa:
                story.append(Paragraph(f"• <b>Anomaly Status Analysis:</b> {_sanitize(ano_fa)}", body_style))
            story.append(Spacer(1, 5))

        # Potential Impact
        pot_impact = rag_data.get("potential_impact", {}) or {}
        if isinstance(pot_impact, dict) and (pot_impact.get("technical_impact") or pot_impact.get("operational_impact")):
            story.append(Paragraph("<b>Potential Impact:</b>", h2_style))
            tech_imp = pot_impact.get("technical_impact")
            oper_imp = pot_impact.get("operational_impact")
            if tech_imp:
                story.append(Paragraph(f"• <b>Technical Impact:</b> {_sanitize(tech_imp)}", body_style))
            if oper_imp:
                story.append(Paragraph(f"• <b>Operational Impact:</b> {_sanitize(oper_imp)}", body_style))
            story.append(Spacer(1, 5))

        # Recommended Mitigations
        mitigations = rag_data.get("recommended_mitigations") or rag_data.get("mitigation_recommendations") or []
        if mitigations and isinstance(mitigations, list):
            story.append(Paragraph("<b>Recommended Defensive Mitigations:</b>", h2_style))
            mit_rows = [
                [
                    Paragraph("<b>Priority</b>", body_bold),
                    Paragraph("<b>Action / Recommendation</b>", body_bold),
                    Paragraph("<b>Reference</b>", body_bold)
                ]
            ]
            for idx, rec in enumerate(mitigations, 1):
                prio = str(rec.get("priority") or rec.get("urgency") or "MEDIUM").upper()
                action_text = str(rec.get("action") or rec.get("description") or f"Mitigation {idx}")
                ref_text = str(rec.get("source_reference") or rec.get("reference_id") or "N/A")

                if prio == "IMMEDIATE":
                    prio_color = "#DC2626"
                elif prio in ("SHORT_TERM", "HIGH"):
                    prio_color = "#EA580C"
                else:
                    prio_color = "#2563EB"

                mit_rows.append([
                    Paragraph(f"<font color='{prio_color}'><b>{_sanitize(prio)}</b></font>", body_style),
                    Paragraph(_sanitize(action_text), body_style),
                    Paragraph(f"<code>{_sanitize(ref_text)}</code>", caption_style)
                ])

            mit_table = Table(mit_rows, colWidths=[75, 335, 77])
            mit_table.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor("#E2E8F0")),
                ('BOX', (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                ('INNERGRID', (0, 0), (-1, -1), 0.5, colors.HexColor("#F1F5F9")),
                ('TOPPADDING', (0, 0), (-1, -1), 3),
                ('BOTTOMPADDING', (0, 0), (-1, -1), 3),
                ('LEFTPADDING', (0, 0), (-1, -1), 5),
                ('RIGHTPADDING', (0, 0), (-1, -1), 5),
            ]))
            story.append(mit_table)
            story.append(Spacer(1, 5))

        # Retrieved Cybersecurity Evidence (MITRE ATT&CK / CISA KEV / NIST SP 800-61)
        evidence = rag_data.get("supporting_evidence") or rag_data.get("retrieved_evidence") or []
        if evidence and isinstance(evidence, list):
            story.append(Paragraph("<b>Retrieved Authoritative Evidence (MITRE ATT&CK / CISA / NIST):</b>", h2_style))
            ev_rows = [
                [
                    Paragraph("<b>Ref ID / Source</b>", body_bold),
                    Paragraph("<b>Evidence Title & Excerpt</b>", body_bold),
                    Paragraph("<b>Similarity</b>", body_bold)
                ]
            ]
            for cite in evidence[:5]:
                src_name = cite.get("source") or cite.get("source_name") or "Knowledge Base"
                ref_id = cite.get("reference_id") or cite.get("document_id") or cite.get("citation_id") or "N/A"
                title = cite.get("title") or "Security Citation"
                excerpt = cite.get("relevant_excerpt") or cite.get("excerpt") or ""
                url = cite.get("url") or ""
                try:
                    sim = float(cite.get("similarity_score", 0.0))
                    sim_str = f"{sim:.4f}"
                except Exception:
                    sim_str = str(cite.get("similarity_score", "N/A"))

                # Include clickable hyperlink if URL available
                if url:
                    ref_disp = f"<b>{_sanitize(ref_id)}</b><br/><font size='7' color='#475569'>{_sanitize(src_name)}</font><br/><a href='{url}'><font color='#1D4ED8' size='6.5'><u>View Reference</u></font></a>"
                else:
                    ref_disp = f"<b>{_sanitize(ref_id)}</b><br/><font size='7' color='#475569'>{_sanitize(src_name)}</font>"

                content_disp = f"<b>{_sanitize(title)}</b><br/><font size='7.5' color='#334155'>\"{_sanitize(excerpt[:200])}{'...' if len(excerpt) > 200 else ''}\"</font>"

                ev_rows.append([
                    Paragraph(ref_disp, body_style),
                    Paragraph(content_disp, body_style),
                    Paragraph(sim_str, body_style)
                ])

            ev_table = Table(ev_rows, colWidths=[105, 322, 60])
            ev_table.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor("#E2E8F0")),
                ('BOX', (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                ('INNERGRID', (0, 0), (-1, -1), 0.5, colors.HexColor("#F1F5F9")),
                ('TOPPADDING', (0, 0), (-1, -1), 3),
                ('BOTTOMPADDING', (0, 0), (-1, -1), 3),
                ('LEFTPADDING', (0, 0), (-1, -1), 5),
                ('RIGHTPADDING', (0, 0), (-1, -1), 5),
            ]))
            story.append(ev_table)
            story.append(Spacer(1, 5))

        # Uncertainties and Limitations
        limits = rag_data.get("uncertainties_and_limitations") or rag_data.get("uncertainty_and_limitations") or []
        if limits and isinstance(limits, list):
            story.append(Paragraph("<b>Uncertainty & Analysis Limitations:</b>", h2_style))
            for lim in limits:
                story.append(Paragraph(f"• {_sanitize(str(lim))}", caption_style))
            story.append(Spacer(1, 4))

        # Zero-Day Disclaimer if present
        zd_disc = rag_data.get("zero_day_disclaimer")
        if zd_disc:
            story.append(Paragraph(f"<font color='#B45309'><b>{_sanitize(zd_disc)}</b></font>", caption_style))
            story.append(Spacer(1, 4))

        # Metadata footer: Model provider & model name
        provider = rag_data.get("analysis_provider") or rag_data.get("model_provider") or "Local RAG"
        model_name = rag_data.get("model_name") or "llama-3.3-70b-versatile"
        meta_note = f"Synthesis Provider: <b>{_sanitize(provider)}</b> | Model: <b>{_sanitize(model_name)}</b> | Knowledge Base: FAISS Inner-Product Flat Index (4,485 Canonical Chunks)"
        story.append(Paragraph(meta_note, caption_style))

    else:
        story.append(Paragraph(
            "<i>Security intelligence analysis has not yet been associated with this incident. "
            "To attach authoritative MITRE/NIST intelligence, call <code>POST /security-analysis</code> "
            "with this incident ID.</i>",
            body_style
        ))
    story.append(Spacer(1, 6))

    # -------------------------------------------------------------------------
    # G. Network Flow Feature Snapshot
    # -------------------------------------------------------------------------
    flow_features_raw = getattr(incident, "flow_features", None)
    flow_features = _parse_json_field(flow_features_raw)
    if isinstance(flow_features, dict) and flow_features:
        story.append(Paragraph("6. Network Traffic Flow Attributes (NSL-KDD 41 Features)", h1_style))

        # Format features in a clean 4-column compact key-value grid
        items = list(flow_features.items())
        grid_rows = []
        for i in range(0, len(items), 2):
            k1, v1 = items[i]
            col1_k = Paragraph(f"<b>{_sanitize(k1)}:</b>", caption_style)
            col1_v = Paragraph(_sanitize(str(v1)), caption_style)

            if i + 1 < len(items):
                k2, v2 = items[i + 1]
                col2_k = Paragraph(f"<b>{_sanitize(k2)}:</b>", caption_style)
                col2_v = Paragraph(_sanitize(str(v2)), caption_style)
            else:
                col2_k = Paragraph("", caption_style)
                col2_v = Paragraph("", caption_style)

            grid_rows.append([col1_k, col1_v, col2_k, col2_v])

        flow_table = Table(grid_rows, colWidths=[110, 133, 110, 134])
        flow_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, -1), colors.HexColor("#FFFFFF")),
            ('BOX', (0, 0), (-1, -1), 0.5, colors.HexColor("#E2E8F0")),
            ('INNERGRID', (0, 0), (-1, -1), 0.5, colors.HexColor("#F1F5F9")),
            ('TOPPADDING', (0, 0), (-1, -1), 2),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 2),
            ('LEFTPADDING', (0, 0), (-1, -1), 4),
            ('RIGHTPADDING', (0, 0), (-1, -1), 4),
        ]))
        story.append(flow_table)
        story.append(Spacer(1, 6))

    # -------------------------------------------------------------------------
    # H. Disclaimer Notice
    # -------------------------------------------------------------------------
    story.append(KeepTogether([
        HRFlowable(width="100%", thickness=0.5, color=colors.HexColor("#CBD5E1"), spaceBefore=4, spaceAfter=4),
        Paragraph("<b>Legal & Operational Disclaimer:</b>", body_bold),
        Paragraph(
            "This automated security assessment was synthesized by the Federated Transformer IDS platform using "
            "deep tabular representation learning, Monte Carlo dropout uncertainty estimation, and local retrieval-augmented "
            "generation. Machine learning predictions are probabilistic indicators and must be validated by qualified SOC "
            "analysts before initiating high-impact isolation or remediation measures.",
            disclaimer_style
        )
    ]))

    # Build PDF with multi-pass NumberedCanvas
    doc.build(story, canvasmaker=NumberedCanvas)

    pdf_bytes = buffer.getvalue()
    buffer.close()
    return pdf_bytes
