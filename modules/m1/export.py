"""Exportación de resultados a PDF y CSV."""
import json
import pandas as pd
from io import StringIO, BytesIO
from typing import Dict, Any, List
from reportlab.lib.pagesizes import letter
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib import colors

def to_csv(explanations: Dict[str, Any], include_narratives: bool = False) -> str:
    """Convierte explicaciones a formato CSV."""
    rows = []
    for method, data in explanations.items():
        if "error" in data:
            continue
        # Global
        if "global" in data:
            for feat, imp in data["global"].feature_importances.items():
                rows.append({
                    "method": method,
                    "type": "global",
                    "feature": feat,
                    "importance": imp,
                    "narrative": data.get("global", {}).get("executive_summary", "") if include_narratives else ""
                })
        # Local
        if "local" in data:
            for i, local in enumerate(data["local"]):
                for feat, val in local.local_explanation.items():
                    rows.append({
                        "method": method,
                        "type": "local",
                        "instance": i,
                        "feature": feat,
                        "contribution": val,
                        "narrative": local.get("executive_summary", "") if include_narratives else ""
                    })
    df = pd.DataFrame(rows)
    return df.to_csv(index=False)

def to_pdf(explanations: Dict[str, Any], filename: str = "explicaciones.pdf") -> BytesIO:
    """Genera un PDF con las explicaciones."""
    buffer = BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=letter)
    styles = getSampleStyleSheet()
    story = []

    # Título
    title_style = ParagraphStyle('Title', parent=styles['Title'], fontSize=16, spaceAfter=12)
    story.append(Paragraph("Reporte de Explicaciones XAI", title_style))
    story.append(Spacer(1, 12))

    for method, data in explanations.items():
        if "error" in data:
            continue
        # Método
        story.append(Paragraph(f"Método: {method.upper()}", styles['Heading2']))
        story.append(Spacer(1, 6))

        # Global
        if "global" in data:
            story.append(Paragraph("Importancia Global", styles['Heading3']))
            items = sorted(data["global"].feature_importances.items(), key=lambda x: x[1], reverse=True)[:10]
            table_data = [["Feature", "Importance"]]
            for feat, imp in items:
                table_data.append([feat, f"{imp:.4f}"])
            table = Table(table_data)
            table.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (-1, 0), colors.grey),
                ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
                ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
                ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
                ('FONTSIZE', (0, 0), (-1, 0), 10),
                ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
                ('GRID', (0, 0), (-1, -1), 1, colors.black),
            ]))
            story.append(table)
            story.append(Spacer(1, 12))

        # Local (primeras 3 instancias)
        if "local" in data and data["local"]:
            story.append(Paragraph("Explicaciones Locales (primeras 3)", styles['Heading3']))
            for i, local in enumerate(data["local"][:3]):
                story.append(Paragraph(f"Instancia {i+1} - Predicción: {local.prediction}", styles['Normal']))
                items = sorted(local.local_explanation.items(), key=lambda x: abs(x[1]), reverse=True)[:5]
                table_data = [["Feature", "Contribución"]]
                for feat, val in items:
                    table_data.append([feat, f"{val:+.4f}"])
                table = Table(table_data)
                table.setStyle(TableStyle([
                    ('BACKGROUND', (0, 0), (-1, 0), colors.lightgrey),
                    ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
                    ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
                    ('GRID', (0, 0), (-1, -1), 1, colors.black),
                ]))
                story.append(table)
                story.append(Spacer(1, 12))

    doc.build(story)
    buffer.seek(0)
    return buffer