"""Build the final presentation: presentation/index.html (self-contained HTML slide deck).

Angle: "Twin Counties" - compare NC counties that match on size and age but not income,
so the income gap is not hidden behind population or age differences.

Usage:  python3 scripts/make_presentation.py      (run from the repo root)
Keys in the deck:  -> / space = next,  <- = back,  N = speaker notes,  F = fullscreen.

Every number on the slides is computed here from data/ (NYT, FRED, Census).
Vaccination figures on slide 4 come from news reports (cited on the slide), not our data.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path("presentation")
OUT.mkdir(exist_ok=True)

LOW, HIGH = 37155, 37135  # Robeson (low income), Orange (high income)

# ---------------------------------------------------------------- data
covid = pd.read_csv("data/nyt/nc_selected_counties_covid.csv", parse_dates=["date"])
income = pd.read_csv("data/fred/nc_selected_counties_median_hh_income.csv")
poverty = pd.read_csv("data/fred/nc_selected_counties_poverty_pct.csv")
cen_all = pd.read_csv("data/census/cc-est2023-alldata-37.csv", encoding="latin1")
cen_all = cen_all[cen_all.YEAR == 2]  # July 1, 2020 estimate
cen_all = cen_all.assign(fips=37000 + cen_all.COUNTY)
pop = cen_all[cen_all.AGEGRP == 0].set_index("fips").TOT_POP
age65 = 100 * cen_all[cen_all.AGEGRP >= 14].groupby("fips").TOT_POP.sum() / pop

names = covid.drop_duplicates("fips").set_index("fips").county
final = covid.sort_values("date").groupby("fips").tail(1).set_index("fips")
t = pd.DataFrame({
    "name": names, "pop": pop, "age65": age65,
    "income": income[income.year == 2020].set_index("fips").median_household_income,
    "poverty": poverty[poverty.year == 2020].set_index("fips").poverty_pct_all_ages,
    "cases": final.cases, "deaths": final.deaths,
}).dropna()
t["cases100k"] = 1e5 * t.cases / t["pop"]
t["deaths100k"] = 1e5 * t.deaths / t["pop"]
t["cfr"] = 100 * t.deaths / t.cases

days = pd.date_range("2020-02-29", covid.date.max())
cumd = (covid.pivot(index="date", columns="fips", values="deaths")
        .reindex(days).ffill().fillna(0).cummax())  # cummax removes NYT downward corrections
d100k = cumd / pop[cumd.columns] * 1e5

L, H = t.loc[LOW], t.loc[HIGH]
case_ratio = L.cases100k / H.cases100k
death_ratio = L.deaths100k / H.deaths100k
excess = L.deaths - L["pop"] * H.deaths100k / 1e5  # Robeson deaths at Orange's rate


def gained(fips, a, b):
    return d100k.loc[b, fips] - d100k.loc[a, fips]


PHASES = [  # label, start, end
    ("Before vaccines", "2020-02-29", "2021-02-28"),
    ("Vaccine rollout", "2021-02-28", "2021-06-30"),
    ("Delta", "2021-06-30", "2021-11-30"),
    ("Omicron", "2021-11-30", "2022-03-31"),
    ("After", "2022-03-31", str(covid.date.max().date())),
]
phase_tbl = [(lab, gained(LOW, a, b), gained(HIGH, a, b)) for lab, a, b in PHASES]
r_inc_deaths = np.corrcoef(t.income, t.deaths100k)[0, 1]
r_inc_cases = np.corrcoef(t.income, t.cases100k)[0, 1]
r_inc_age = np.corrcoef(t.income, t.age65)[0, 1]

print(t.sort_values("income").round(1).to_string())
print(f"cases ratio {case_ratio:.2f}  deaths ratio {death_ratio:.2f}  excess {excess:.0f}")
print("phases", [(p, round(a), round(b)) for p, a, b in phase_tbl])
print(f"r income~deaths {r_inc_deaths:.2f}  income~cases {r_inc_cases:.2f}  income~age65 {r_inc_age:.2f}")


def k(v):
    return f"{v / 1000:.0f}k"


def money(v):
    return f"${v / 1000:.0f}k"


# ---------------------------------------------------------------- SVG helpers
def esc(s):
    return str(s).replace("&", "&amp;").replace("<", "&lt;")


def text(x, y, s, cls="", anchor="start", extra=""):
    return f'<text x="{x:.1f}" y="{y:.1f}" class="{cls}" text-anchor="{anchor}" {extra}>{esc(s)}</text>'


# ---------- NC locator map (slide 1)
geo = json.load(open("data/geo/nc_counties.geojson"))


def nc_map(w=560, h=230):
    rings = []
    for f in geo["features"]:
        g = f["geometry"]
        polys = [g["coordinates"]] if g["type"] == "Polygon" else g["coordinates"]
        rings.append((int(f["id"]), [p[0] for p in polys]))
    xs = [x for _, ps in rings for p in ps for x, _ in p]
    ys = [y for _, ps in rings for p in ps for _, y in p]
    kx = np.cos(np.radians(35.5))
    sx = (w - 8) / ((max(xs) - min(xs)) * kx)
    sy = (h - 8) / (max(ys) - min(ys))
    s = min(sx, sy)

    def pt(x, y):
        return f"{4 + (x - min(xs)) * kx * s:.1f},{4 + (max(ys) - y) * s:.1f}"

    out = []
    for fips, ps in rings:
        cls = {LOW: "m-low", HIGH: "m-high"}.get(fips, "m-in" if fips in t.index else "m-out")
        d = "".join("M" + "L".join(pt(x, y) for x, y in p) + "Z" for p in ps)
        out.append(f'<path d="{d}" class="{cls}"/>')
    # labels near each twin
    def centroid(fips):
        p = np.array([pp for f_, ps in rings if f_ == fips for pp in ps[0]])
        return 4 + (p[:, 0].mean() - min(xs)) * kx * s, 4 + (max(ys) - p[:, 1].mean()) * s
    lx, ly = centroid(LOW)
    hx, hy = centroid(HIGH)
    out.append(text(lx, ly + 36, "Robeson", "lab-low", "middle"))
    out.append(text(hx, hy - 18, "Orange", "lab-high", "middle"))
    return (f'<svg viewBox="0 -10 {w} {h + 30}" class="map" role="img" '
            f'aria-label="Map of North Carolina highlighting Robeson and Orange counties">{"".join(out)}</svg>')


# ---------- twin comparison (slide 2)
def twin_rows():
    rows = [
        ("Population (2020)", L["pop"], H["pop"], k, "match", "similar size"),
        ("Residents 65 and older", L.age65, H.age65, lambda v: f"{v:.1f}%", "match", "same age profile"),
        ("Median household income", L.income, H.income, money, "gap", "less than half"),
        ("Living in poverty", L.poverty, H.poverty, lambda v: f"{v:.1f}%", "gap", "2.6× higher"),
    ]
    html = []
    for label, lv, hv, fmt, kind, note in rows:
        m = max(lv, hv)
        html.append(f"""
        <div class="trow t-{kind}">
          <div class="tlabel">{label}</div>
          <div class="tbars">
            <div class="tb"><span class="bar low" style="width:{100 * lv / m:.1f}%"></span><b class="v-low">{fmt(lv)}</b></div>
            <div class="tb"><span class="bar high" style="width:{100 * hv / m:.1f}%"></span><b class="v-high">{fmt(hv)}</b></div>
          </div>
          <div class="tag t-{kind}">{'Match' if kind == 'match' else 'Differs'}<small>{note}</small></div>
        </div>""")
    return "".join(html)


# ---------- catching vs dying (slide 3)
def ratio_chart(w=1040, h=250):
    x0, unit = 170, (w - 170 - 250) / 5.0  # 5x fits the axis; right side holds the big ratio
    rows = [("Caught COVID", "cases per 100k", H.cases100k, L.cases100k, case_ratio, 30),
            ("Died of COVID", "deaths per 100k", H.deaths100k, L.deaths100k, death_ratio, 140)]
    out = []
    for i in range(0, 6):
        x = x0 + i * unit
        out.append(f'<line x1="{x:.1f}" y1="12" x2="{x:.1f}" y2="{h - 26}" class="grid"/>')
        out.append(text(x, h - 6, f"{i}×", "tick", "middle"))
    for lab, sub, hv, lv, r, y in rows:
        out.append(text(0, y + 26, lab, "rlab"))
        out.append(text(0, y + 48, sub, "rsub"))
        out.append(f'<rect x="{x0}" y="{y}" width="{unit:.1f}" height="30" class="b-high"/>')
        out.append(text(x0 + unit + 10, y + 21, f"Orange  {hv:,.0f}", "val-high"))
        out.append(f'<rect x="{x0}" y="{y + 36}" width="{unit * r:.1f}" height="30" class="b-low"/>')
        out.append(text(x0 + unit * r + 10, y + 59, f"Robeson  {lv:,.0f}", "val-low"))
        bx = w - 4
        out.append(text(bx, y + 52, f"{r:.1f}×", "rbig " + ("big-low" if r > 3 else "big-mut"), "end"))
    return f'<svg viewBox="0 0 {w} {h}" class="chart" role="img" aria-label="Robeson vs Orange: 1.6 times the cases, 4.8 times the deaths">{"".join(out)}</svg>'


# ---------- timeline (slide 4)
def timeline(w=1040, h=290):
    l, r, top, bot = 54, 150, 26, 44
    wk = d100k[[LOW, HIGH]].resample("W-SUN").last()
    t0, t1 = wk.index[0], wk.index[-1]
    ymax = 600

    def X(d):
        return l + (pd.Timestamp(d) - t0) / (t1 - t0) * (w - l - r)

    def Y(v):
        return top + (1 - v / ymax) * (h - top - bot)

    out = []
    # phase bands
    for lab, a, b in PHASES[:4]:
        cls = "band-hot" if lab == "Delta" else "band"
        out.append(f'<rect x="{X(a):.1f}" y="{top}" width="{X(b) - X(a):.1f}" height="{h - top - bot}" class="{cls}"/>')
        out.append(text((X(a) + X(b)) / 2, top - 8, lab, "phase" + (" phase-hot" if lab == "Delta" else ""), "middle"))
    for v in range(0, ymax + 1, 100):
        out.append(f'<line x1="{l}" y1="{Y(v):.1f}" x2="{w - r}" y2="{Y(v):.1f}" class="grid"/>')
        out.append(text(l - 8, Y(v) + 4, f"{v}", "tick", "end"))
    for yr in (2021, 2022, 2023):
        out.append(text(X(f"{yr}-01-01"), h - bot + 20, str(yr), "tick", "middle"))
        out.append(f'<line x1="{X(f"{yr}-01-01"):.1f}" y1="{h - bot}" x2="{X(f"{yr}-01-01"):.1f}" y2="{h - bot + 6}" class="axis"/>')
    # gap fill
    up = " ".join(f"{X(d):.1f},{Y(v):.1f}" for d, v in wk[LOW].items())
    dn = " ".join(f"{X(d):.1f},{Y(v):.1f}" for d, v in wk[HIGH][::-1].items())
    out.append(f'<polygon points="{up} {dn}" class="gapfill"/>')
    for f, cls in ((HIGH, "ln-high"), (LOW, "ln-low")):
        pts = " ".join(f"{X(d):.1f},{Y(v):.1f}" for d, v in wk[f].items())
        out.append(f'<polyline points="{pts}" class="{cls}"/>')
    ex = w - r + 10
    out.append(text(ex, Y(wk[LOW].iloc[-1]) + 5, f"Robeson {wk[LOW].iloc[-1]:.0f}", "end-low"))
    out.append(text(ex, Y(wk[HIGH].iloc[-1]) + 5, f"Orange {wk[HIGH].iloc[-1]:.0f}", "end-high"))
    # phase increments under the Delta band
    delta = next(p for p in phase_tbl if p[0] == "Delta")
    pre = phase_tbl[0]
    dx = (X(PHASES[2][1]) + X(PHASES[2][2])) / 2
    out.append(text(dx, Y(560), f"+{delta[1]:.0f} vs +{delta[2]:.0f}", "anno-hot", "middle"))
    out.append(text(dx, Y(560) + 20, "deaths per 100k", "anno-sub", "middle"))
    px = (X(PHASES[0][1]) + X(PHASES[0][2])) / 2
    out.append(text(px, Y(560), f"+{pre[1]:.0f} vs +{pre[2]:.0f}", "anno", "middle"))
    out.append(text(px, Y(560) + 20, "deaths per 100k", "anno-sub", "middle"))
    out.append(text(l, h - 2, "Cumulative COVID deaths per 100,000 residents", "axlab"))
    return f'<svg viewBox="0 0 {w} {h}" class="chart" role="img" aria-label="Cumulative deaths per 100k, Robeson vs Orange, 2020-2023">{"".join(out)}</svg>'


# ---------- all 15 counties (slide 5)
def scatter(w=640, h=430):
    l, r, top, bot = 56, 20, 16, 50
    x0, x1, y0, y1 = 35000, 95000, 0, 600

    def X(v):
        return l + (v - x0) / (x1 - x0) * (w - l - r)

    def Y(v):
        return top + (1 - (v - y0) / (y1 - y0)) * (h - top - bot)

    out = []
    for v in range(0, 601, 100):
        out.append(f'<line x1="{l}" y1="{Y(v):.1f}" x2="{w - r}" y2="{Y(v):.1f}" class="grid"/>')
        out.append(text(l - 8, Y(v) + 4, str(v), "tick", "end"))
    for v in range(40000, 95000, 10000):
        out.append(text(X(v), h - bot + 20, money(v), "tick", "middle"))
    m, b = np.polyfit(t.income, t.deaths100k, 1)
    out.append(f'<line x1="{X(38000):.1f}" y1="{Y(m * 38000 + b):.1f}" x2="{X(90000):.1f}" '
               f'y2="{Y(m * 90000 + b):.1f}" class="trend"/>')
    # pair connectors
    pairs = [(LOW, HIGH, "pr-main"), (37081, 37067, "pr-check"), (37063, 37021, "pr-check")]
    for a, c, cls in pairs:
        out.append(f'<line x1="{X(t.income[a]):.1f}" y1="{Y(t.deaths100k[a]):.1f}" '
                   f'x2="{X(t.income[c]):.1f}" y2="{Y(t.deaths100k[c]):.1f}" class="{cls}"/>')
    lab_off = {37155: (0, -14, "middle"), 37135: (10, 16), 37081: (-10, -8, "end"), 37067: (10, 14),
               37063: (10, 16), 37021: (10, -6), 37061: (8, -8), 37083: (8, 16)}
    for f, row in t.iterrows():
        cls = {LOW: "pt-low", HIGH: "pt-high"}.get(f, "pt-check" if f in (37081, 37067, 37063, 37021) else "pt")
        out.append(f'<circle cx="{X(row.income):.1f}" cy="{Y(row.deaths100k):.1f}" r="{7 if f in (LOW, HIGH) else 5.5}" class="{cls}"/>')
        if f in lab_off:
            o = lab_off[f]
            out.append(text(X(row.income) + o[0], Y(row.deaths100k) + o[1], row["name"],
                            "plab " + cls, o[2] if len(o) > 2 else "start"))
    out.append(text(w - r, top + 14, f"r = {r_inc_deaths:.2f}, 15 counties", "rnote", "end"))
    out.append(text((l + w - r) / 2, h - 6, "Median household income, 2020", "axlab", "middle"))
    return f'<svg viewBox="0 0 {w} {h}" class="chart" role="img" aria-label="COVID deaths per 100k vs median income, 15 NC counties">{"".join(out)}</svg>'


# ---------------------------------------------------------------- slides
gf, fo = t.loc[37081], t.loc[37067]
du, bu = t.loc[37063], t.loc[37021]
dup, hal = t.loc[37061], t.loc[37083]
pre, delta = phase_tbl[0], phase_tbl[2]

slides = []


def dhhs(msg):
    """Takeaway line for the stakeholder, shown at the bottom of each findings slide."""
    return f'<p class="dhhs"><b>For DHHS:</b> {msg}</p>'


slides.append(f"""
<section class="slide s-title">
  <p class="course">STOR 320 final presentation</p>
  <div class="hero">
    <div class="hero-copy">
      <h1>COVID-19 deaths in two matched North Carolina counties</h1>
      <p class="lede">Robeson and Orange counties have similar populations and the same share of residents over 65.
      Robeson's median household income is less than half of Orange's, and its COVID-19 death rate was
      {death_ratio:.1f} times higher.</p>
      <div class="client">
        <p class="client-name">Prepared for the NC Department of Health and Human Services, Office of Health Equity</p>
        <p>The office decides where testing, vaccines and outreach go first when a pandemic hits.
        Our findings are meant to help it make that call next time.</p>
      </div>
    </div>
    <div class="hero-map">{nc_map()}</div>
  </div>
  <p class="foot">Harrison Cohen, Nikhil Binoy, Grace Dickey, Sean Helaili</p>
  <aside class="notes">
    <b>~1:15.</b> Open with the two counties, not with the method.
    "Picture two North Carolina counties. Same size: about 116,000 and 144,000 people. Same age: about 15% of residents
    in each are over 65. The one real difference is money. Robeson's median household makes $39k; Orange's makes $83k.
    By March 2023, Robeson had lost {L.deaths:.0f} people to COVID, a rate {death_ratio:.1f} times Orange's."
    Then name the audience: "We're presenting this to NC DHHS's Office of Health Equity, the people who decide where
    testing, vaccines and outreach go in the next pandemic." Gray counties on the map are the other 13 counties in our sample;
    white counties are outside it.
  </aside>
</section>""")

slides.append(f"""
<section class="slide">
  <div class="eyebrow">Our method · why twins</div>
  <h2>Compare counties that match on everything except money</h2>
  <div class="two">
    <div class="twins">
      <div class="legend"><span class="key low"></span>Robeson <span class="key high"></span>Orange</div>
      {twin_rows()}
    </div>
    <div class="side">
      <p class="callout">In our 15 counties, poorer places are also older (r = {r_inc_age:.2f}). Older residents die of COVID
      at much higher rates, so a plain income-vs-deaths chart can't separate the two causes.</p>
      <p>Pairing counties with the same size and age profile holds those factors fixed. Both twins also faced the same
      state policies and the same variant waves.</p>
      <p class="src">Sources: Census county estimates (2020), FRED/Census SAIPE income and poverty (2020).</p>
    </div>
  </div>
  {dhhs("Income data is available before an outbreak starts, so DHHS can use it to plan ahead instead of waiting for cases to rise.")}
  <aside class="notes">
    <b>~1:30.</b> This slide earns trust. Point out that the first two rows are "Match" and the last two "Differ".
    Explain the confounder: across our 15 counties, income and the share of residents over 65 are correlated at {r_inc_age:.2f}.
    Age is the strongest risk factor for dying of COVID, so a raw scatter mixes the two. Twins solve that.
    Credit: the pair-matching idea came from Grace's notebook (matching counties on income and population).
  </aside>
</section>""")

slides.append(f"""
<section class="slide">
  <div class="eyebrow">Finding 1 · catching vs. dying</div>
  <h2>Money changed who survived COVID more than who caught it</h2>
  {ratio_chart()}
  <div class="row3">
    <div><b class="c-low">{L.cfr * 10:.0f} in 1,000</b><span>Robeson residents with a reported case died</span></div>
    <div><b class="c-high">{H.cfr * 10:.0f} in 1,000</b><span>Orange residents with a reported case died</span></div>
    <div><b>{case_ratio:.1f}× → {death_ratio:.1f}×</b><span>the gap triples from infection to death</span></div>
  </div>
  {dhhs(f"Planning by case counts would have made Robeson look {case_ratio:.1f}× worse off than Orange. Its real death toll was {death_ratio:.1f}× worse.")}
  <p class="src">NYT cumulative cases and deaths through {covid.date.max():%b %d, %Y}, divided by 2020 Census population. Orange = 1×.</p>
  <aside class="notes">
    <b>~1:30.</b> Read the chart top to bottom. "Robeson did have more cases: {case_ratio:.1f} times as many per person.
    But deaths are where the gap really opens: {death_ratio:.1f} times." Then the per-case number: of every 1,000 reported
    cases, about {L.cfr * 10:.0f} died in Robeson and {H.cfr * 10:.0f} in Orange. Same age profile, so this isn't
    explained by Robeson simply being older. The takeaway for DHHS: case counts alone understate where the danger is.
  </aside>
</section>""")

slides.append(f"""
<section class="slide">
  <div class="eyebrow">Finding 2 · when the gap opened</div>
  <h2>The gap widened most once vaccines were available</h2>
  {timeline()}
  <div class="row2">
    <p><b>Before vaccines</b>, Robeson's death rate grew {pre[1] / pre[2]:.1f}× faster than Orange's.
    <b class="c-low">During Delta</b>, it grew about {5 * round(delta[1] / max(delta[2], 1) / 5):.0f}× faster.</p>
    <p>By Sept 2021, fewer than a third of Robeson residents were fully vaccinated, the lowest rate in NC.
    Orange was at about 70% by October.</p>
  </div>
  {dhhs("The months right after a vaccine arrives are when outreach in low-income counties saves the most lives.")}
  <p class="src">Deaths: NYT. Vaccination: WFAE, Sept 16 2021; The Daily Tar Heel, Oct 2021 (corrected NC DHHS figure).</p>
  <aside class="notes">
    <b>~1:45.</b> Walk left to right. Before vaccines the lines already separate (+{pre[1]:.0f} vs +{pre[2]:.0f} per 100k).
    Then point at the orange Delta band: Robeson added {delta[1]:.0f} deaths per 100k; Orange added {delta[2]:.0f}.
    Orange's Delta number is small (about {delta[2] * H['pop'] / 1e5:.0f} people), so say "about 20×", not an exact figure.
    The vaccine numbers are from news reports, not our dataset. WFAE reported that Robeson's low rate had complex causes:
    access, distance to sites, and trust. That points to an access problem DHHS can act on.
  </aside>
</section>""")

slides.append(f"""
<section class="slide">
  <div class="eyebrow">Does it hold beyond one pair?</div>
  <h2>Across all 15 counties, lower income tracks with more deaths</h2>
  <div class="two wide-left">
    <div><div class="ylab">COVID deaths per 100k residents, Mar 2020 – Mar 2023</div>{scatter()}</div>
    <div class="side checks">
      <div class="check ok"><h4>Same income, same outcome</h4>
        <p>Guilford ({money(gf.income)}) and Forsyth ({money(fo.income)}): {gf.deaths100k:.0f} vs {fo.deaths100k:.0f} deaths per 100k.</p></div>
      <div class="check warn"><h4>Age still matters</h4>
        <p>Durham and Buncombe both earn about {money(du.income)}. Buncombe is older ({bu.age65:.0f}% vs {du.age65:.0f}% over 65)
        and lost {bu.deaths100k / du.deaths100k:.1f}× as many.</p></div>
      <div class="check warn"><h4>Not the whole story</h4>
        <p>Duplin earns more than Halifax but lost more ({dup.deaths100k:.0f} vs {hal.deaths100k:.0f}). Jobs likely matter too.</p></div>
      <p class="src">Limits: 15 counties; county averages, not individuals; association, not proof of cause.</p>
    </div>
  </div>
  {dhhs("A county risk score should start with income and age, then account for local jobs.")}
  <aside class="notes">
    <b>~2:00.</b> This is the critical-thinking slide. The overall correlation is {r_inc_deaths:.2f} (cases only {r_inc_cases:.2f}),
    matching Finding 1. Then test it with other twins. Guilford/Forsyth: matched income, matched outcomes, which is what our
    story predicts. Durham/Buncombe: matched income, but Buncombe is older and lost twice as many, so age is a real second
    factor, and that's why we matched on it. Duplin is the exception: a richer county with more deaths. Our guess is its
    large food-processing workforce, which couldn't work from home. We didn't test that. Close with the limits:
    small sample, county-level averages, correlation not causation. (Race: in Sean's analysis % Black population had
    only a weak link to cases, r = 0.25, so we didn't center it.)
  </aside>
</section>""")

slides.append(f"""
<section class="slide s-ask">
  <div class="eyebrow">Recommendation · NC DHHS Office of Health Equity</div>
  <h2>For the next pandemic, send help by risk of dying, not by case counts</h2>
  <div class="ask">
    <div class="bignum"><b>≈{excess:,.0f}</b><span>fewer Robeson deaths if it had matched Orange's death rate</span></div>
    <ol>
      <li><h4>Weight resources by income and age, not cases</h4>
        <p>Cases showed a {case_ratio:.1f}× gap. Deaths showed {death_ratio:.1f}×. Allocating by case counts underfunds counties like Robeson.</p></li>
      <li><h4>Move first when a protective tool arrives</h4>
        <p>The gap grew most after vaccines existed. Put mobile clinics and trusted local messengers in low-income counties on day one.</p></li>
      <li><h4>Watch deaths per case, county by county</h4>
        <p>A county where deaths per case rise above its income twin is an early warning that care isn't reaching people.</p></li>
    </ol>
  </div>
  <p class="closer">Same size. Same age. Different income. <b class="c-low">{death_ratio:.1f}× the deaths.</b></p>
  <p class="src">Data: NYT COVID-19 data · FRED (Census SAIPE) income & poverty · Census county population estimates 2020–2023.</p>
  <aside class="notes">
    <b>~1:30.</b> Start with the number: {L.deaths:.0f} Robeson residents died. At Orange's rate it would have been about
    {L.deaths - excess:.0f}, a difference of roughly {excess:,.0f} people. That's an estimate from one pair, not a forecast.
    Then the three asks, each tied to a finding: (1) Finding 1, cases understate risk; (2) Finding 2, the gap grew after
    vaccines arrived; (3) the twin method itself becomes a monitoring tool. End: "Same size, same age, different income,
    {death_ratio:.1f} times the deaths. Thank you." Then take questions.
  </aside>
</section>""")

# ---------------------------------------------------------------- page
CSS = """
/* Layout: fixed 1280x720 slide canvas, scaled to fit the window; one slide visible at a time. */
:root{
  --paper:#f3f5f7; --ink:#16202a; --muted:#5a6876; --rule:#d5dce3; --faint:#e6ebef;
  --low:#c4601b; --low-soft:#f3dccb; --high:#235f8c; --high-soft:#d3e2ee; --other:#aab5bf;
  --display:"Archivo","Arial Narrow",system-ui,sans-serif; --body:"Public Sans",system-ui,-apple-system,"Segoe UI",sans-serif;
  --mono:"IBM Plex Mono",ui-monospace,Menlo,monospace; color-scheme:light;
}
html,body{height:100%}
body{background:#0f171f;color:var(--ink);font-family:var(--body);overflow:hidden;
  padding-left:max(0px,env(safe-area-inset-left,0px));padding-right:max(0px,env(safe-area-inset-right,0px))}
#stage{position:fixed;inset:0;display:grid;place-items:center}
#deck{width:1280px;height:720px;position:relative;transform-origin:center center;flex:none}
.slide{position:absolute;inset:0;background:var(--paper);padding:54px 72px 44px;display:none;flex-direction:column;gap:18px;overflow:hidden}
.slide.on{display:flex}
.eyebrow{font:600 13px/1 var(--mono);letter-spacing:.08em;text-transform:uppercase;color:var(--muted)}
h1{font:800 82px/0.98 var(--display);font-stretch:85%;margin:0;letter-spacing:-.01em;text-wrap:balance}
h2{font:750 40px/1.08 var(--display);font-stretch:88%;margin:0;max-width:30ch;text-wrap:balance}
h4{font:700 17px/1.2 var(--display);margin:0 0 4px}
p{margin:0;font-size:18px;line-height:1.45;max-width:62ch}
b{font-weight:700}
.c-low{color:var(--low)} .c-high{color:var(--high)}
.src{font:12px/1.4 var(--mono);color:var(--muted);margin-top:auto}
.notes{display:none}
body.show-notes .notes{display:block;position:absolute;left:0;right:0;bottom:0;background:#101a23;color:#e8eef3;
  font:15px/1.45 var(--body);padding:14px 72px 18px;max-height:46%;overflow:auto;border-top:3px solid var(--low);z-index:5}
body.show-notes .notes b{color:#f0a46b}

/* title */
.s-title{justify-content:space-between}
.hero{display:grid;grid-template-columns:1fr 560px;gap:40px;align-items:center}
.hero-copy{display:flex;flex-direction:column;gap:22px}
.s-title h1{font:700 52px/1.08 var(--display);font-stretch:100%;letter-spacing:0;max-width:16ch}
.lede{font-size:20px;line-height:1.5;max-width:40ch}
.course,.foot{font:500 16px/1.3 var(--body);color:var(--muted)}
.client{border-top:1px solid var(--rule);padding-top:16px;display:flex;flex-direction:column;gap:6px}
.client p{font-size:17px;max-width:44ch}
.client .client-name{font-weight:700;color:var(--ink)}
.dhhs{font-size:17px;max-width:none;margin-top:auto;padding-top:12px;border-top:1px solid var(--rule)}
.dhhs + .src{margin-top:0}
.map path{stroke:var(--paper);stroke-width:.7}
.m-out{fill:var(--faint)} .m-in{fill:var(--other)} .m-low{fill:var(--low)} .m-high{fill:var(--high)}
.lab-low,.lab-high{font:700 17px var(--body);paint-order:stroke;stroke:var(--paper);stroke-width:4px} .lab-low{fill:var(--low)} .lab-high{fill:var(--high)}

/* twins */
.two{display:grid;grid-template-columns:1.35fr 1fr;gap:44px;flex:1;min-height:0}
.two.wide-left{grid-template-columns:640px 1fr;gap:36px}
.legend{display:flex;gap:10px;align-items:center;font:600 14px var(--body);color:var(--muted);margin-bottom:6px}
.key{width:14px;height:14px;display:inline-block;border-radius:2px} .key.low{background:var(--low)} .key.high{background:var(--high);margin-left:12px}
.trow{display:grid;grid-template-columns:170px 1fr 108px;gap:16px;align-items:center;padding:13px 0;border-top:1px solid var(--rule)}
.tlabel{font:600 16px/1.25 var(--body)}
.tbars{display:flex;flex-direction:column;gap:5px}
.tb{display:flex;align-items:center;gap:10px;height:22px}
.bar{height:100%;display:block;border-radius:0 2px 2px 0;max-width:calc(100% - 64px)} .bar.low{background:var(--low)} .bar.high{background:var(--high)}
.tb b{font:600 15px var(--mono);font-variant-numeric:tabular-nums} .v-low{color:var(--low)} .v-high{color:var(--high)}
.tag{font:700 13px/1.2 var(--mono);text-transform:uppercase;letter-spacing:.06em;padding:8px 10px;border-radius:3px;text-align:center}
.tag small{display:block;font:500 11px/1.3 var(--body);text-transform:none;letter-spacing:0;margin-top:3px}
.tag.t-match{background:var(--faint);color:var(--muted)} .tag.t-gap{background:var(--ink);color:var(--paper)}

.side{display:flex;flex-direction:column;gap:16px;padding-top:28px;justify-content:flex-start}
.callout{font:600 20px/1.4 var(--body);border-left:4px solid var(--ink);padding-left:16px}

/* charts */
.chart{width:100%;height:auto;display:block;overflow:visible}
.chart .grid{stroke:var(--faint);stroke-width:1} .chart .axis{stroke:var(--muted)}
.tick{font:13px var(--mono);fill:var(--muted)} .axlab{font:600 13px var(--body);fill:var(--muted)}
.rlab{font:700 22px var(--display);fill:var(--ink)} .rsub{font:13px var(--mono);fill:var(--muted)}
.b-high{fill:var(--high)} .b-low{fill:var(--low)}
.val-high{font:600 14px var(--mono);fill:var(--high)} .val-low{font:600 14px var(--mono);fill:var(--low)}
.rbig{font:800 54px var(--display)} .big-low{fill:var(--low)} .big-mut{fill:var(--muted)}
.row3{display:grid;grid-template-columns:repeat(3,1fr);gap:28px;border-top:1px solid var(--rule);padding-top:16px}
.row3 b{display:block;font:800 30px/1.1 var(--display)} .row3 span{font-size:15px;color:var(--muted)}
.row2{display:grid;grid-template-columns:1fr 1fr;gap:36px} .row2 p{font-size:16px}
.band{fill:var(--faint);opacity:.6} .band-hot{fill:var(--low-soft)}
.phase{font:600 12px var(--mono);fill:var(--muted);text-transform:uppercase;letter-spacing:.06em} .phase-hot{fill:var(--low)}
.gapfill{fill:var(--low);opacity:.10}
.ln-low,.ln-high{fill:none;stroke-width:3.2;stroke-linejoin:round} .ln-low{stroke:var(--low)} .ln-high{stroke:var(--high)}
.end-low{font:700 16px var(--display);fill:var(--low)} .end-high{font:700 16px var(--display);fill:var(--high)}
.anno{font:700 17px var(--mono);fill:var(--muted)} .anno-hot{font:700 17px var(--mono);fill:var(--low)} .anno-sub{font:11px var(--mono);fill:var(--muted)}
.trend{stroke:var(--muted);stroke-width:1.4;stroke-dasharray:5 5}
.pt{fill:var(--other)} .pt-low{fill:var(--low)} .pt-high{fill:var(--high)} .pt-check{fill:var(--ink)}
circle.pt,circle.pt-low,circle.pt-high,circle.pt-check{stroke:var(--paper);stroke-width:1.5}
.plab{font:600 13px var(--body)} text.pt-check{fill:var(--ink)} text.pt{fill:var(--muted)}
.pr-main{stroke:var(--ink);stroke-width:1.5;stroke-dasharray:3 4} .pr-check{stroke:var(--ink);stroke-width:1.2;stroke-dasharray:2 3;opacity:.5}
.rnote{font:600 13px var(--mono);fill:var(--muted)}
.ylab{font:600 13px var(--body);color:var(--muted);margin:0 0 2px 0}
.checks{gap:12px;padding-top:4px}
.check{padding:12px 14px;border-radius:4px;background:#fff;border:1px solid var(--rule)}
.check p{font-size:15px;line-height:1.4}
.check.ok h4{color:var(--high)} .check.warn h4{color:var(--ink)}

/* ask */
.ask{display:grid;grid-template-columns:330px 1fr;gap:48px;align-items:start;margin-top:8px}
.bignum b{display:block;font:800 120px/0.9 var(--display);font-stretch:80%;color:var(--low)}
.bignum span{display:block;font-size:18px;line-height:1.4;margin-top:12px;max-width:22ch}
.ask ol{list-style:none;margin:0;padding:0;display:flex;flex-direction:column;gap:18px;counter-reset:a}
.ask li{counter-increment:a;display:grid;grid-template-columns:44px 1fr;column-gap:8px;border-top:1px solid var(--rule);padding-top:14px}
.ask li::before{content:counter(a);font:800 30px/1 var(--display);color:var(--ink);grid-row:span 2}
.ask li p{font-size:16px}
.closer{font:700 26px/1.2 var(--display);max-width:none;margin-top:auto;border-top:1px solid var(--rule);padding-top:18px}
.closer + .src{margin-top:0}

/* controls */
#bar{position:fixed;left:0;right:0;bottom:0;display:flex;justify-content:center;gap:10px;align-items:center;
  padding:8px max(12px,env(safe-area-inset-right,0px)) calc(8px + env(safe-area-inset-bottom,0px)) max(12px,env(safe-area-inset-left,0px));
  color:#9fb0bf;font:13px var(--mono);opacity:.35;transition:opacity .2s;z-index:10}
#bar:hover,#bar:focus-within{opacity:1}
#bar button{background:#1c2a36;color:#e8eef3;border:1px solid #2f4252;border-radius:4px;font:600 13px var(--mono);padding:6px 12px;cursor:pointer}
#bar button:focus-visible{outline:2px solid #f0a46b;outline-offset:2px}
@media (prefers-reduced-motion:no-preference){.slide.on{animation:in .25s ease-out}@keyframes in{from{opacity:.4}to{opacity:1}}}
"""

JS = """
const slides=[...document.querySelectorAll('.slide')];const deck=document.getElementById('deck');
let i=Math.max(0,Math.min(slides.length-1,(parseInt((location.hash.match(/^#s(\\d+)$/)||[])[1])||1)-1));
function fit(){const s=Math.min(innerWidth/1280,(innerHeight-40)/720);deck.style.transform=`scale(${s})`}
function show(n){i=Math.max(0,Math.min(slides.length-1,n));slides.forEach((s,k)=>s.classList.toggle('on',k===i));
  document.getElementById('count').textContent=`${i+1} / ${slides.length}`;history.replaceState(null,'','#s'+(i+1))}
addEventListener('keydown',e=>{if(['ArrowRight','PageDown',' '].includes(e.key)){e.preventDefault();show(i+1)}
  else if(['ArrowLeft','PageUp'].includes(e.key)){e.preventDefault();show(i-1)}
  else if(e.key==='n'||e.key==='N')document.body.classList.toggle('show-notes');
  else if(e.key==='f'||e.key==='F'){document.fullscreenElement?document.exitFullscreen():document.documentElement.requestFullscreen?.().catch(()=>{})}});
document.getElementById('prev').onclick=()=>show(i-1);document.getElementById('next').onclick=()=>show(i+1);
document.getElementById('nt').onclick=()=>document.body.classList.toggle('show-notes');
addEventListener('resize',fit);fit();show(i);
"""

html = f"""<title>Twin Counties</title>
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Archivo:wdth,wght@75..100,500..800&family=IBM+Plex+Mono:wght@400;500;600;700&family=Public+Sans:wght@400;500;600;700&display=swap">
<style>{CSS}</style>
<div id="stage"><div id="deck">{''.join(slides)}</div></div>
<div id="bar"><button id="prev" type="button" aria-label="Previous slide">←</button><span id="count"></span>
<button id="next" type="button" aria-label="Next slide">→</button><button id="nt" type="button">Notes (N)</button></div>
<script>{JS}</script>
"""
(OUT / "index.html").write_text('<!doctype html>\n<html lang="en"><head><meta charset="utf-8">\n' + html + "</html>\n")
print("wrote", OUT / "index.html")
