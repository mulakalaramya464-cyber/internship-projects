"""
Builds ONE PDF with the whole assignment: Task1_Complete_Assignment.pdf

Part A  Setup and how to run
Part B  Project report (real results; filled in automatically once metrics.json exists)
Part C  Complete notebook: every explanation and every line of code, section by section
Part D  Saved model, new-data prediction and the Streamlit app

Usage:  python generate_full_pdf.py        (run_all.py calls it for you)
"""
import json
import re
import textwrap
from datetime import date
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.platypus import (KeepTogether, PageBreak, Paragraph, Preformatted, SimpleDocTemplate, Spacer, Table,
                                TableStyle)

import generate_report as gr

BASE = Path(__file__).resolve().parent
NOTEBOOK = BASE / "task1_ml_linear_regression.ipynb"
OUT = BASE / "Task1_Complete_Assignment.pdf"
HAS_RESULTS = (BASE / "metrics.json").exists() and all((gr.FIG_DIR / n).exists() for n in gr.REQUIRED_FIGURES)

CODE = ParagraphStyle("Code", fontName="Courier", fontSize=7, leading=8.6, backColor=colors.HexColor("#F4F6F8"),
                      borderColor=colors.HexColor("#D5DBE3"), borderWidth=0.4, borderPadding=4, spaceBefore=3,
                      spaceAfter=7, leftIndent=4)
H2 = ParagraphStyle("H2b", parent=gr.H1, fontSize=13.5, leading=17, spaceBefore=12, spaceAfter=4)
H3 = ParagraphStyle("H3b", parent=gr.H1, fontSize=10.8, leading=14, spaceBefore=6, spaceAfter=2)
PART = ParagraphStyle("Part", parent=gr.TITLE, fontSize=17, leading=21)
NOTE = ParagraphStyle("Note", parent=gr.BODY, backColor=colors.HexColor("#FFF6E0"), borderColor=colors.HexColor("#E0B04A"),
                      borderWidth=0.6, borderPadding=6, spaceBefore=4, spaceAfter=8, alignment=0)

CHAR_FIX = {"\u2192": "->", "\u2265": ">=", "\u2264": "<=", "\u2248": "~", "\u2026": "...", "\u2014": "-",
            "\u2713": "ok", "\u2082": "2", "\u00b2": "2", "\u2260": "!=", "\u03c3": "sigma"}


def clean(text):
    for a, b in CHAR_FIX.items():
        text = text.replace(a, b)
    return text.encode("cp1252", "replace").decode("cp1252")


def inline(text):
    text = clean(text).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    text = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text)
    text = re.sub(r"`([^`]+)`", r"<font face='Courier'>\1</font>", text)
    text = re.sub(r"(?<![\w*])\*([^*\n]+)\*(?![\w*])", r"<i>\1</i>", text)
    return text


def code_block(source):
    lines = []
    for line in clean(source).splitlines():
        lines += textwrap.wrap(line, 112, subsequent_indent="    ", drop_whitespace=False,
                               replace_whitespace=False) or [""]
    return Preformatted("\n".join(lines), CODE)


def markdown_to_flowables(md_text):
    out, lines, i = [], md_text.splitlines(), 0
    while i < len(lines):
        line = lines[i]
        s = line.strip()
        if s.startswith("```"):
            block = []
            i += 1
            while i < len(lines) and not lines[i].strip().startswith("```"):
                block.append(lines[i])
                i += 1
            out.append(code_block("\n".join(block)))
        elif s.startswith("|"):
            rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                if not re.match(r"^\|[\s\-:|]+\|$", lines[i].strip()):
                    rows.append([gr.P(inline(c.strip()), gr.CELLH if not rows else gr.CELL)
                                 for c in lines[i].strip().strip("|").split("|")])
                i += 1
            n = max(len(r) for r in rows)
            width = 17.4 * cm / n
            out += [gr.grid_table([r + [gr.P("", gr.CELL)] * (n - len(r)) for r in rows], [width] * n), Spacer(1, 5)]
            continue
        elif s.startswith("#"):
            level = len(s) - len(s.lstrip("#"))
            out.append(Paragraph(inline(s.lstrip("# ")), H2 if level <= 1 else H3))
        elif re.match(r"^(\*|-|\d+\.)\s", s):
            marker = "\u2022" if s[0] in "*-" else s.split()[0]
            out.append(Paragraph(inline(re.sub(r"^(\*|-|\d+\.)\s", "", s)), gr.BULLET, bulletText=marker))
        elif s.startswith(">"):
            out.append(Paragraph(inline(s.lstrip("> ")), NOTE))
        elif s in ("---", ""):
            pass
        else:
            para = [s]
            while i + 1 < len(lines) and lines[i + 1].strip() and not re.match(r"^(\*|-|\d+\.|#|\||```|>)", lines[i + 1].strip()):
                i += 1
                para.append(lines[i].strip())
            out.append(Paragraph(inline(" ".join(para)), gr.BODY))
        i += 1
    return out


def part_banner(title, subtitle=""):
    t = Table([[Paragraph(clean(title), PART)], [Paragraph(clean(subtitle), gr.SUB)]], colWidths=[17.4 * cm])
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), gr.NAVY), ("LEFTPADDING", (0, 0), (-1, -1), 10),
                           ("TOPPADDING", (0, 0), (0, 0), 8), ("BOTTOMPADDING", (0, -1), (-1, -1), 8)]))
    return [t, Spacer(1, 6)]


def cover():
    edition = ("Results edition: all numbers come from your own run (metrics.json)." if HAS_RESULTS else
               "Guide edition: results not generated yet. Run  python run_all.py  (README, step 3) and this PDF "
               "is rebuilt automatically with your real metrics and charts in Part B.")
    return (part_banner("Task 1: Build & Evaluate a Linear Regression Model (House Price Predictor)",
                        f"Complete assignment | {gr.AUTHOR} | AI & ML Intern, Maincrafts Technology | {date.today():%d %B %Y}")
            + [Paragraph(inline(edition), NOTE), gr.P("<b>Contents</b>", gr.H1)]
            + gr.bullets(["<b>Part A:</b> Environment setup and how to run the project",
                          "<b>Part B:</b> Project report (2-4 pages): objective, EDA, preprocessing, training, metrics, "
                          "visualizations, interpretation, limitations, conclusion",
                          "<b>Part C:</b> The complete notebook, section by section: explanations and full code",
                          "<b>Part D:</b> Saved model, prediction on new data, and the Streamlit app"])
            + [Spacer(1, 6), gr.P("Dataset: California Housing (scikit-learn). Tools: Python, NumPy, Pandas, Matplotlib, "
                                  "Seaborn, scikit-learn, Jupyter Notebook, Streamlit. Split: test_size=0.2, "
                                  "random_state=42.")])


def part_a():
    text = textwrap.dedent("""
        ## 1. Create a virtual environment
        ```
        python -m venv venv
        venv\\Scripts\\Activate.ps1        (Windows PowerShell)
        source venv/bin/activate           (macOS / Linux)
        ```
        ## 2. Install the libraries
        ```
        pip install -r requirements.txt
        ```
        ## 3. Run everything with one command
        ```
        python run_all.py
        ```
        It executes the notebook, creates the charts, saves house_price_model.pkl and metrics.json, builds the report PDF
        and this complete PDF, and verifies that the notebook, saved model and report agree. The first run downloads the
        dataset, so an internet connection is needed once.
        ## 4. Run the notebook interactively (optional)
        ```
        jupyter notebook
        ```
        Open task1_ml_linear_regression.ipynb and choose Kernel -> Restart and Run All.
        ## 5. Run the prediction app
        ```
        streamlit run app.py
        ```
        ## Project files
        | File | Purpose |
        |---|---|
        | task1_ml_linear_regression.ipynb | Main notebook |
        | Task1_Linear_Regression_Report.pdf | 2-4 page report |
        | Task1_Complete_Assignment.pdf | This document |
        | house_price_model.pkl | Saved model |
        | app.py | Streamlit app |
        | requirements.txt, README.md | Libraries and instructions |
        """)
    return part_banner("Part A: Environment Setup and How to Run") + markdown_to_flowables(text)


def part_b():
    if HAS_RESULTS:
        results = json.loads((BASE / "metrics.json").read_text(encoding="utf-8"))
        return [PageBreak()] + part_banner("Part B: Project Report") + gr.build_story(results)[2:]
    return ([PageBreak()] + part_banner("Part B: Project Report")
            + [Paragraph(inline("**Results not generated yet.** The report is written from your real run so that no "
                                "number is invented. Run `python run_all.py`; this part is then filled in automatically "
                                "with the actual MAE, RMSE, R-squared, EDA findings, charts and interpretation."), NOTE)])


def part_c():
    nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    story = [PageBreak()] + part_banner("Part C: Complete Notebook", "Explanations and code, in notebook order")
    skip_first = True
    for cell in nb["cells"]:
        source = "".join(cell["source"])
        if cell["cell_type"] == "markdown":
            if skip_first:          # the notebook title cell repeats the cover
                skip_first = False
                continue
            story += markdown_to_flowables(source)
        else:
            story.append(code_block(source))
    return story


def part_d():
    app_code = (BASE / "app.py").read_text(encoding="utf-8")
    return ([PageBreak()] + part_banner("Part D: Streamlit Prediction App", "app.py (run with: streamlit run app.py)")
            + [gr.P("The app loads <font face='Courier'>house_price_model.pkl</font>, lets the user enter the eight "
                    "housing features, and shows the predicted median house value in US dollars. Input ranges come from "
                    "<font face='Courier'>metrics.json</font>, and a warning appears when an input is outside the range "
                    "seen in the training data."), code_block(app_code)])


def on_page(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(colors.HexColor("#666666"))
    canvas.drawString(1.8 * cm, 1.1 * cm, "Maincrafts Technology | AI & ML Internship | Task 1 | Complete Assignment")
    canvas.drawRightString(A4[0] - 1.8 * cm, 1.1 * cm, f"Page {doc.page}")
    canvas.restoreState()


def main():
    story = cover() + part_a() + part_b() + part_c() + part_d()
    doc = SimpleDocTemplate(str(OUT), pagesize=A4, leftMargin=1.8 * cm, rightMargin=1.8 * cm, topMargin=1.5 * cm,
                            bottomMargin=1.7 * cm, title="Task 1: Complete Assignment - House Price Predictor",
                            author=gr.AUTHOR)
    doc.build(story, onFirstPage=on_page, onLaterPages=on_page)
    print(f"Written: {OUT.name}  ({'with real results' if HAS_RESULTS else 'guide edition, no results yet'})")


if __name__ == "__main__":
    main()
