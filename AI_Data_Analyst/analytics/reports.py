"""EDA report generation and PDF export."""
import json
import re
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_LEFT
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
from xml.sax.saxutils import escape
from services.api_clients import get_llm

def generate_report(summary, rag_context=""):
    prompt = f"""You are a senior business data analyst. Produce an evidence-based EDA report for ONE uploaded CSV.

Verified analysis:
{json.dumps(summary, indent=2, default=str)}

RAG context from the uploaded dataset:
{rag_context}

Use exactly these sections:
1. **Executive Summary** — 3-5 concise sentences.
2. **Dataset Overview** — rows, columns, important field types and analytical scope.
3. **Data Quality & Cleaning Suggestions** — missing values, duplicates, type issues, outliers and only the cleaning suggestions actually supported by the data. Do NOT claim that cleaning was performed.
4. **EDA Findings** — distributions, category patterns, correlations, relationships and time trends when actually supported.
5. **Visual Insights** — explain only the visualizations that are genuinely useful for this dataset.
6. **Key Insights** — 4-8 concrete findings supported by the supplied numbers.
7. **Recommendations** — 3-5 practical next steps based only on the data.

Rules:
- This is RAW uploaded data. There is no before/after cleaning comparison.
- Do not say that the data was cleaned or transformed.
- Do not invent facts, values, trends, relationships, columns or business meaning.
- Use exact numbers where available.
- If an analysis is not applicable, say so briefly.
- Do not discuss every column. Focus on useful analytical variables.
- No code, JSON or markdown tables unless a tiny table is genuinely useful.
- Keep it professional and readable."""
    return get_llm().invoke(prompt).content


def save_report_as_pdf(report_text, output_path):
    """Create a readable PDF from the generated EDA report."""
    doc = SimpleDocTemplate(
        output_path,
        pagesize=A4,
        rightMargin=42,
        leftMargin=42,
        topMargin=42,
        bottomMargin=42,
        title="EDA Report",
        author="AI Data Analyst"
    )
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "ReportTitle", parent=styles["Title"], fontSize=20, leading=24,
        spaceAfter=16, alignment=TA_LEFT
    )
    heading_style = ParagraphStyle(
        "ReportHeading", parent=styles["Heading2"], fontSize=13, leading=17,
        spaceBefore=12, spaceAfter=7
    )
    body_style = ParagraphStyle(
        "ReportBody", parent=styles["BodyText"], fontSize=9.5, leading=14,
        spaceAfter=7
    )
    story = [Paragraph("EDA Report", title_style)]
    for raw_line in str(report_text).splitlines():
        line = raw_line.strip()
        if not line:
            story.append(Spacer(1, 5))
            continue
        if re.match(r"^#{1,6}\s+", line):
            heading = re.sub(r"^#{1,6}\s+", "", line)
            story.append(Paragraph(escape(heading), heading_style))
            continue
        if re.match(r"^\d+\.\s+", line):
            text = re.sub(r"^\d+\.\s+", "", line)
            story.append(Paragraph(escape(text), heading_style))
            continue
        if line.startswith("- ") or line.startswith("• "):
            text = line[2:].strip()
            text = re.sub(r"\*\*(.*?)\*\*", r"<b>\1</b>", escape(text))
            story.append(Paragraph("• " + text, body_style))
            continue
        text = re.sub(r"\*\*(.*?)\*\*", r"<b>\1</b>", escape(line))
        text = text.replace("`", "")
        story.append(Paragraph(text, body_style))

    doc.build(story)
