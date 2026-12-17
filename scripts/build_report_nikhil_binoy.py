"""Builds Nikhil Binoy's visualization assignment PDF: reports/visualization_assignment_Nikhil_Binoy.pdf

Run scripts/figures_income_vs_cases.py first so the figures exist, then:
    python3 scripts/build_report_nikhil_binoy.py      (run from the repo root)
Needs: pip install reportlab
"""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer

FIG = Path("figures")
OUT = Path("reports/visualization_assignment_Nikhil_Binoy.pdf")
PAGE_W = letter[0] - 1.8 * inch  # usable width with 0.9in margins


# ---------- screenshot of the Census file (the other two screenshots already exist) ----------
def census_screenshot(path):
    cen = pd.read_csv("data/census/cc-est2023-alldata-37.csv",
                      usecols=["STNAME", "CTYNAME", "YEAR", "AGEGRP", "TOT_POP"])
    rows = cen[cen.AGEGRP == 0].head(6)
    fig, ax = plt.subplots(figsize=(6.3, 1.85), dpi=200)
    t_widths = [0.26, 0.28, 0.12, 0.12, 0.16]
    ax.axis("off")
    t = ax.table(cellText=rows.values, colLabels=rows.columns, loc="center", cellLoc="center",
                 colWidths=t_widths)
    t.auto_set_font_size(False)
    t.set_fontsize(10)
    t.scale(1, 1.35)
    for (r, _), cell in t.get_celld().items():
        cell.set_edgecolor("#d0d4d9")
        if r == 0:
            cell.set_facecolor("#eceff2")
            cell.set_text_props(fontweight="bold")
    ax.set_title("cc-est2023-alldata-37.csv  (Census; county population estimates)",
                 loc="left", fontsize=9, color="#444444")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


shot_census = FIG / "data_screenshots" / "census_population.png"
census_screenshot(shot_census)

# ---------- styles ----------
ss = getSampleStyleSheet()
H1 = ParagraphStyle("H1", parent=ss["Heading1"], fontSize=18, spaceAfter=10)
H2 = ParagraphStyle("H2", parent=ss["Heading2"], fontSize=13, spaceBefore=8, spaceAfter=4)
BODY = ParagraphStyle("Body", parent=ss["BodyText"], fontSize=11, leading=15, spaceAfter=8)
CITE = ParagraphStyle("Cite", parent=BODY, fontSize=9.5, leading=12.5, leftIndent=18, firstLineIndent=-18)


def img(path, width=PAGE_W):
    from PIL import Image as PILImage
    w, h = PILImage.open(path).size
    return Image(str(path), width=width, height=width * h / w)


story = []

# ---------- page 1 ----------
story += [
    Paragraph("Data Visualization Assignment", H1),
    Paragraph("<b>Name:</b> Nikhil Binoy", BODY),
    Paragraph("<b>Group:</b> Team Biomedical: Harrison Cohen, Nikhil Binoy, Graham Dickey, Sean Helaili", BODY),
    Paragraph("Data story", H2),
    Paragraph(
        "Across 15 North Carolina counties, lower-income counties had more COVID-19 cases per person, "
        "and a larger share of those cases ended in death. My scatterplot shows this pattern over the "
        "whole pandemic, and my heatmap shows it week by week: the gap between poorer and richer counties "
        "was widest in the winter 2020-21 and Delta waves, then Omicron hit every county about equally.",
        BODY),
    PageBreak(),
]

# ---------- page 2 ----------
story += [
    Paragraph("Data Sets Used", H1),
    Paragraph("<b>NYT COVID-19 data</b>: daily cumulative cases and deaths for 15 NC counties "
              "(excerpt of the file below).", BODY),
    img(FIG / "data_screenshots" / "nyt_covid.png", PAGE_W * 0.72),
    Spacer(1, 8),
    Paragraph("<b>FRED median household income</b>: annual estimates for the same 15 counties "
              "(excerpt of the file below).", BODY),
    img(FIG / "data_screenshots" / "fred_income.png", PAGE_W * 0.72),
    Spacer(1, 8),
    Paragraph("<b>Census population estimates</b>: used to turn case counts into cases per 100,000 "
              "residents (excerpt of the file below).", BODY),
    img(shot_census, PAGE_W * 0.72),
    Paragraph("Citations", H2),
    Paragraph("The New York Times. (2021). <i>Coronavirus (Covid-19) Data in the United States</i> "
              "[Data set]. GitHub. https://github.com/nytimes/covid-19-data", CITE),
    Paragraph("U.S. Census Bureau. <i>Estimated Median Household Income for North Carolina counties</i> "
              "[series MHINC37###A052NCEN]. Retrieved from FRED, Federal Reserve Bank of St. Louis. "
              "https://fred.stlouisfed.org/", CITE),
    Paragraph("U.S. Census Bureau. (2024). <i>County Population by Characteristics: 2020-2023</i> "
              "[file cc-est2023-alldata-37]. https://www2.census.gov/programs-surveys/popest/datasets/"
              "2020-2023/counties/asrh/", CITE),
    PageBreak(),
]

# ---------- page 3 ----------
story += [
    Paragraph("Visualization #1: Median Income vs. Total COVID Cases of NC Counties", H1),
    img(FIG / "income_vs_cases_scatter.png"),
    Spacer(1, 6),
    Paragraph(
        "<b>How I created it.</b> Python (pandas + matplotlib). I divided each county's total cases (NYT, through "
        "March 2023) by its 2020 population (Census) to get cases per 100k, joined 2020 median income (FRED), "
        "and colored each dot by its case fatality rate (deaths / cases).", BODY),
    Paragraph(
        "<b>How to read it.</b> Each dot is a county; further right means higher income, higher up means more "
        "cases per person, and darker means more cases were fatal. The downward slope (r = -0.68) and the "
        "dark dots on the left show that poorer counties had more cases and deadlier ones.", BODY),
    PageBreak(),
]

# ---------- page 4 ----------
story += [
    Paragraph("Visualization #2: Weekly New COVID Cases of NC Counties by Median Income", H1),
    img(FIG / "weekly_cases_heatmap.png"),
    Spacer(1, 6),
    Paragraph(
        "<b>How I created it.</b> Python (pandas + matplotlib). I turned the NYT running totals into new cases "
        "per week, divided by Census population, and picked 5 counties spread from lowest to highest income.",
        BODY),
    Paragraph(
        "<b>How to read it.</b> Each row is a county (lowest income on top) and each column is a week; darker "
        "means more new cases. The poorer counties are darker in the winter 2020-21 and Delta waves, while "
        "Omicron hit all five about equally.", BODY),
]

doc = SimpleDocTemplate(str(OUT), pagesize=letter, leftMargin=0.9 * inch, rightMargin=0.9 * inch,
                        topMargin=0.8 * inch, bottomMargin=0.8 * inch,
                        title="Data Visualization Assignment - Nikhil Binoy", author="Nikhil Binoy")
doc.build(story)
print(f"wrote {OUT}")
