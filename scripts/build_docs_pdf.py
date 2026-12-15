"""Build docs/join_diagram_and_feature_dictionary.pdf from docs/join_diagram.png and
docs/feature_dictionary.csv (the deliverable 'join diagram and feature dictionary').

    python scripts/build_docs_pdf.py
"""
from pathlib import Path

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer,
                                Table, TableStyle)

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
OUT = DOCS / "join_diagram_and_feature_dictionary.pdf"
ACCENT = colors.HexColor("#1F3A5F")

FONT, BOLD = "Helvetica", "Helvetica-Bold"
for reg, bold in [("C:/Windows/Fonts/arial.ttf", "C:/Windows/Fonts/arialbd.ttf"),
                  ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
                   "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf")]:
    if Path(reg).exists() and Path(bold).exists():
        pdfmetrics.registerFont(TTFont("Body", reg)); pdfmetrics.registerFont(TTFont("Body-Bold", bold))
        pdfmetrics.registerFontFamily("Body", normal="Body", bold="Body-Bold")
        FONT, BOLD = "Body", "Body-Bold"
        break

BODY = ParagraphStyle("b", fontName=FONT, fontSize=9, leading=11.5, spaceAfter=3)
TITLE = ParagraphStyle("t", parent=BODY, fontName=BOLD, fontSize=15, leading=19, textColor=ACCENT, spaceAfter=4)
H2 = ParagraphStyle("h", parent=BODY, fontName=BOLD, fontSize=11.5, leading=14, textColor=ACCENT,
                    spaceBefore=6, spaceAfter=3)
CELL = ParagraphStyle("c", parent=BODY, fontSize=7.4, leading=9, spaceAfter=0)
HEAD = ParagraphStyle("hc", parent=CELL, fontName=BOLD, textColor=colors.white)


def esc(t):
    return str(t).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def footer(c, doc):
    c.saveState(); c.setFont(FONT, 7.5); c.setFillColor(colors.grey)
    c.drawString(1.5 * cm, 0.9 * cm, "OULAD: identifying students at risk | Join diagram and feature dictionary")
    c.drawRightString(landscape(A4)[0] - 1.5 * cm, 0.9 * cm, f"Page {doc.page}")
    c.restoreState()


story = [
    Paragraph("Join diagram and feature dictionary", TITLE),
    Paragraph("Second-year AI Engineering · Identifying students at risk (OULAD) · prediction point "
              "<b>P = day 28</b> (end of week 4; OULAD dates are days since the module start)", BODY),
    Paragraph("1. Join diagram", H2),
]
img = DOCS / "join_diagram.png"
w = 19.5 * cm
from reportlab.lib.utils import ImageReader
iw, ih = ImageReader(str(img)).getSize()
story += [Image(str(img), width=w, height=w * ih / iw), Spacer(1, 4)]
story += [
    Paragraph("<b>Aggregation level of the final table:</b> one row per enrollment, key "
              "<b>(id_student, code_module, code_presentation)</b>. 27,522 rows, key checked unique.", BODY),
    Paragraph("<b>Keys.</b> studentInfo and studentRegistration are joined 1:1 on the enrollment key (inner). "
              "studentVle is filtered to <i>date ≤ P</i> and aggregated by the key <i>before</i> the join. "
              "studentAssessment has no module columns, so it is joined to assessments on <b>id_assessment</b> "
              "(this attaches the right module presentation, deadline and weight), filtered to "
              "<i>date_submitted ≤ P</i>, exams excluded, then aggregated by the key. Both aggregates are "
              "LEFT-joined to the base enrollments, so enrollments with no activity are kept (counts = 0).", BODY),
    Paragraph("<b>Checks.</b> Unique key, no row multiplication (row count unchanged after each join), forbidden "
              "columns absent from the inputs, and a leakage test: deleting every VLE row and submission after "
              "day 28 and rebuilding gives an identical table.", BODY),
    PageBreak(),
    Paragraph("2. Feature dictionary", H2),
    Paragraph("Every feature, its source table, its calculation and when it becomes available. Profile features "
              "(group <i>profile</i>) form Experiment A; Experiment B adds the <i>activity</i> and "
              "<i>assessment</i> features. Scores are not used (a mark is not known when the work is submitted).",
              BODY),
]
d = pd.read_csv(DOCS / "feature_dictionary.csv").fillna("")
cols = ["feature", "group", "source_csv", "calculation", "available_at", "notes"]
heads = ["Feature", "Group", "Source", "Calculation", "Time of availability", "Notes"]
rows = [[Paragraph(h, HEAD) for h in heads]]
rows += [[Paragraph(esc(r[c]), CELL) for c in cols] for _, r in d.iterrows()]
t = Table(rows, colWidths=[4.2 * cm, 2.3 * cm, 3.6 * cm, 7.0 * cm, 4.2 * cm, 5.4 * cm], repeatRows=1)
t.setStyle(TableStyle([
    ("BACKGROUND", (0, 0), (-1, 0), ACCENT),
    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F2F5F9")]),
    ("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#C8CFD8")),
    ("VALIGN", (0, 0), (-1, -1), "TOP"),
    ("TOPPADDING", (0, 0), (-1, -1), 2), ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
]))
story.append(t)

SimpleDocTemplate(str(OUT), pagesize=landscape(A4), leftMargin=1.5 * cm, rightMargin=1.5 * cm,
                  topMargin=1.3 * cm, bottomMargin=1.5 * cm,
                  title="Join diagram and feature dictionary").build(story, onFirstPage=footer, onLaterPages=footer)
print("saved", OUT)
