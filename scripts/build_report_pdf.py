"""Build report/final_report.pdf from report/report_draft.md (+ the figures in results/figures).

    python scripts/build_report_pdf.py

Run `python scripts/run_all.py` first so that results/figures/ exists.
Supports the Markdown used in the draft: #/## headings, paragraphs, - bullets, > notes,
| tables |, ![caption](path) images (two on one line = side by side), **bold**, *italic*,
`code`, and <!-- comments --> (not printed).
"""
import re
import sys
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (Image, KeepTogether, ListFlowable, ListItem, Paragraph,
                                SimpleDocTemplate, Spacer, Table, TableStyle)

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "report" / "report_draft.md"
OUT = ROOT / "report" / "final_report.pdf"
ACCENT = colors.HexColor("#1F3A5F")

# ---- font: Arial (Windows) or DejaVu (Linux) for symbols such as → ≤ −; else Helvetica
FONT, BOLD, ITALIC = "Helvetica", "Helvetica-Bold", "Helvetica-Oblique"
for reg, bold, ital in [("C:/Windows/Fonts/arial.ttf", "C:/Windows/Fonts/arialbd.ttf", "C:/Windows/Fonts/ariali.ttf"),
                        ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
                         "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
                         "/usr/share/fonts/truetype/dejavu/DejaVuSans-Oblique.ttf")]:
    if all(Path(p).exists() for p in (reg, bold, ital)):
        pdfmetrics.registerFont(TTFont("Body", reg))
        pdfmetrics.registerFont(TTFont("Body-Bold", bold))
        pdfmetrics.registerFont(TTFont("Body-Italic", ital))
        pdfmetrics.registerFontFamily("Body", normal="Body", bold="Body-Bold", italic="Body-Italic")
        FONT, BOLD, ITALIC = "Body", "Body-Bold", "Body-Italic"
        break

# characters that common fonts lack
SUBST = {"⨝": "join", "⚠️": "", "⚠": ""}

ss = getSampleStyleSheet()
BODY = ParagraphStyle("body", parent=ss["Normal"], fontName=FONT, fontSize=9.0, leading=11.5, spaceAfter=3.5)
TITLE = ParagraphStyle("title", parent=BODY, fontName=BOLD, fontSize=15, leading=19, textColor=ACCENT, spaceAfter=2)
SUB = ParagraphStyle("sub", parent=BODY, fontSize=8.8, textColor=colors.HexColor("#555555"), spaceAfter=8)
H2 = ParagraphStyle("h2", parent=BODY, fontName=BOLD, fontSize=11.5, leading=14, textColor=ACCENT,
                    spaceBefore=6, spaceAfter=2)
CELL = ParagraphStyle("cell", parent=BODY, fontSize=8.3, leading=10, spaceAfter=0)
CAP = ParagraphStyle("cap", parent=BODY, fontName=ITALIC, fontSize=8, leading=10, alignment=TA_CENTER)
NOTE = ParagraphStyle("note", parent=BODY, fontSize=8.8, leading=11.5, textColor=colors.HexColor("#7A4B00"))


def inline(text):
    for a, b in SUBST.items():
        text = text.replace(a, b)
    text = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    text = re.sub(r"`([^`]+)`", r'<font face="Courier" size="8.3">\1</font>', text)
    text = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text)
    text = re.sub(r"(?<![\w*])\*(?!\s)(.+?)(?<!\s)\*(?![\w*])", r"<i>\1</i>", text)
    return text


def image(path, caption, width):
    p = (SRC.parent / path).resolve()
    if not p.exists():
        sys.exit(f"Missing figure {p}: run `python scripts/run_all.py` first.")
    iw, ih = ImageReader(str(p)).getSize()
    img = Image(str(p), width=width, height=width * ih / iw)
    return [img, Spacer(1, 2), Paragraph(inline(caption), CAP)]


def table(rows, avail):
    cells = [[c.strip() for c in r.strip().strip("|").split("|")] for r in rows]
    cells = [r for r in cells if not all(re.fullmatch(r":?-+:?", c) for c in r)]
    align_right = [bool(re.fullmatch(r"[−+\-]?[\d.,]+\s*(%|pts)?", c.replace("*", "")))
                   for c in cells[1]] if len(cells) > 1 else []
    data = [[Paragraph(("<b>%s</b>" if i == 0 else "%s") % inline(c), CELL) for c in r]
            for i, r in enumerate(cells)]
    n = len(cells[0])
    first = min(max(len(r[0]) for r in cells) * 4.4 + 14, 0.42 * avail)
    widths = [first] + [(avail - first) / (n - 1)] * (n - 1) if n > 1 else [avail]
    t = Table(data, hAlign="LEFT", colWidths=widths, repeatRows=1)
    style = [("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E8EEF5")),
             ("LINEBELOW", (0, 0), (-1, 0), 0.6, ACCENT),
             ("LINEBELOW", (0, -1), (-1, -1), 0.4, colors.grey),
             ("TOPPADDING", (0, 0), (-1, -1), 1.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 1.5),
             ("VALIGN", (0, 0), (-1, -1), "MIDDLE")]
    for j, right in enumerate(align_right):
        if right:
            for row in data:
                row[j].style = ParagraphStyle("r", parent=CELL, alignment=2)
    t.setStyle(TableStyle(style))
    return [t, Spacer(1, 5)]


def build():
    md = re.sub(r"<!--.*?-->", "", SRC.read_text(encoding="utf-8"), flags=re.S)
    doc = SimpleDocTemplate(str(OUT), pagesize=A4, leftMargin=1.7 * cm, rightMargin=1.7 * cm,
                            topMargin=1.3 * cm, bottomMargin=1.4 * cm,
                            title="Identifying students at risk with OULAD",
                            author="BaSSoumi, Hasnaoui, Achour, Chaaben, Gtari")
    W = doc.width
    story, para, bullets, quote, rows = [], [], [], [], []

    def flush():
        nonlocal para, bullets, quote, rows
        if para:
            story.append(Paragraph(inline(" ".join(para)), BODY))
        if bullets:
            story.append(ListFlowable([ListItem(Paragraph(inline(b), BODY), leftIndent=10)
                                       for b in bullets], bulletType="bullet", start="•",
                                      leftIndent=10, bulletFontSize=7))
        if quote:
            box = Table([[Paragraph(inline(" ".join(quote)), NOTE)]], colWidths=[W])
            box.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#FFF4DE")),
                                     ("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor("#E0A030")),
                                     ("LEFTPADDING", (0, 0), (-1, -1), 6)]))
            story.extend([box, Spacer(1, 5)])
        if rows:
            t, sp = table(rows, W)
            # keep a "Table N" caption on the same page as its table
            if story and isinstance(story[-1], Paragraph) and story[-1].text.startswith("<b>Table"):
                t = KeepTogether([story.pop(), t])
            else:
                t = KeepTogether([t])
            story.extend([t, sp])
        para, bullets, quote, rows = [], [], [], []

    for line in md.splitlines():
        s = line.rstrip()
        imgs = re.findall(r"!\[(.*?)\]\((.*?)\)", s)
        if imgs:
            flush()
            if len(imgs) == 1:
                story.append(KeepTogether(image(imgs[0][1], imgs[0][0], W * 0.92)))
            else:
                # widths proportional to aspect ratio, so the images get the same height
                ar = [(lambda s: s[0] / s[1])(ImageReader(str((SRC.parent / p).resolve())).getSize())
                      for _, p in imgs]
                widths = [W * a / sum(ar) for a in ar]
                cols = [image(p, c, w - 8) for (c, p), w in zip(imgs, widths)]
                t = Table([cols], colWidths=widths)
                t.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP")]))
                story.append(t)
            story.append(Spacer(1, 6))
        elif s.startswith("# "):
            flush(); story.append(Paragraph(inline(s[2:]), TITLE))
        elif s.startswith("## "):
            flush(); story.append(Paragraph(inline(s[3:]), H2))
        elif s.strip() == "---":
            flush()
        elif s.startswith(">"):
            if para or bullets or rows:
                flush()
            quote.append(s.lstrip("> ").strip())
        elif s.startswith("|"):
            if para or bullets or quote:
                flush()
            rows.append(s)
        elif s.startswith("- "):
            if para or quote or rows:
                flush()
            bullets.append(s[2:])
        elif s.startswith("  ") and bullets and s.strip():
            bullets[-1] += " " + s.strip()
        elif not s.strip():
            flush()
        else:
            if bullets or quote or rows:
                flush()
            para.append(s.strip())
    flush()

    # the byline under the title uses the smaller "sub" style
    for i, f in enumerate(story[:3]):
        if isinstance(f, Paragraph) and "Team:" in f.text:
            story[i] = Paragraph(f.text, SUB)

    def footer(canvas, d):
        canvas.saveState()
        canvas.setFont(FONT, 7.5)
        canvas.setFillColor(colors.grey)
        canvas.drawString(d.leftMargin, 0.9 * cm, "OULAD: identifying students at risk")
        canvas.drawRightString(d.leftMargin + d.width, 0.9 * cm, f"Page {d.page}")
        canvas.restoreState()

    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    print("saved", OUT)


if __name__ == "__main__":
    build()
