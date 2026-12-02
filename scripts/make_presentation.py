"""Build the final presentation: presentation/index.html (self-contained HTML slide deck).

Framing: a briefing for the NC DHHS Office of Health Equity. Each slide answers one of their questions.
Method: "matched counties". We search all 100 NC counties for pairs that are alike in population, age,
race mix and density (how rural), but differ in median income, then compare COVID cases and deaths.

Usage:  python3 scripts/make_presentation.py      (run from the repo root)
Needs:  python3 scripts/download_data.py --all-nc  (all-county NYT + Census SAIPE files)
Keys in the deck:  -> / space = next,  <- = back,  N = speaker notes,  F = fullscreen.
"""
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path("presentation")
OUT.mkdir(exist_ok=True)

LEAD = ("Richmond", "Pasquotank")  # main matched pair (poorer, richer)

# matching rules: what counts as "alike"
MAX_POP_RATIO = 1.5      # larger county at most 1.5x the smaller
MAX_AGE65_GAP = 2.0      # percentage points, share aged 65+
MAX_AGE75_GAP = 1.2      # percentage points, share aged 75+
MAX_RACE_GAP = 12.0      # percent of residents who'd need a different race/ethnicity group to make the mixes equal
MAX_DENSITY_RATIO = 2.0  # people per square mile
MIN_INCOME_RATIO = 1.25  # "different income" = richer county earns at least 25% more

# ---------------------------------------------------------------- data
nyt = pd.read_csv("data/nyt/nc_all_counties_covid.csv", parse_dates=["date"])
saipe = pd.read_csv("data/saipe/nc_all_counties_income_poverty_2020.csv").set_index("fips")
cen = pd.read_csv("data/census/cc-est2023-alldata-37.csv", encoding="latin1")
cen = cen[cen.YEAR == 2].assign(fips=lambda d: 37000 + d.COUNTY)  # July 1, 2020 estimate
ages = cen.pivot_table(index="fips", columns="AGEGRP", values="TOT_POP")
tot = cen[cen.AGEGRP == 0].set_index("fips")
geo = json.load(open("data/geo/nc_counties.geojson"))
area = pd.Series({int(f["id"]): f["properties"]["CENSUSAREA"] for f in geo["features"]})


def share(m, f):
    return 100 * (tot[m] + tot[f]) / tot.TOT_POP


final = nyt.sort_values("date").groupby("fips").tail(1).set_index("fips")
t = pd.DataFrame({
    "name": tot.CTYNAME.str.replace(" County", ""), "pop": tot.TOT_POP,
    "age65": 100 * ages.loc[:, 14:18].sum(1) / ages[0], "age75": 100 * ages.loc[:, 16:18].sum(1) / ages[0],
    "white": share("NHWA_MALE", "NHWA_FEMALE"), "black": share("BAC_MALE", "BAC_FEMALE"),
    "amind": share("IAC_MALE", "IAC_FEMALE"), "hisp": share("H_MALE", "H_FEMALE"),
    "income": saipe.median_household_income, "poverty": saipe.poverty_pct_all_ages,
    "cases": final.cases, "deaths": final.deaths,
})
t["density"] = t["pop"] / area
# race/ethnicity shares: non-Hispanic single race, plus Hispanic of any race (residents of color = 100 - x_white)
t["x_white"] = share("NHWA_MALE", "NHWA_FEMALE")
t["x_black"] = share("NHBA_MALE", "NHBA_FEMALE")
t["x_aian"] = share("NHIA_MALE", "NHIA_FEMALE")
t["x_hisp"] = share("H_MALE", "H_FEMALE")
t["x_other"] = 100 - t[["x_white", "x_black", "x_aian", "x_hisp"]].sum(1)
t["cases100k"] = 1e5 * t.cases / t["pop"]
t["deaths100k"] = 1e5 * t.deaths / t["pop"]
t["per1000cases"] = 1000 * t.deaths / t.cases
fips_of = {v: k for k, v in t.name.items()}
LAST = nyt.date.max()

days = pd.date_range("2020-02-29", LAST)
cumd = (nyt.pivot_table(index="date", columns="fips", values="deaths")
        .reindex(days).ffill().fillna(0).cummax())  # cummax removes NYT downward corrections
d100k = cumd / t["pop"][cumd.columns] * 1e5

# ---------------------------------------------------------------- matched pairs
rows = []
for i, j in combinations(t.index, 2):
    a, b = (t.loc[i], t.loc[j]) if t.income[i] < t.income[j] else (t.loc[j], t.loc[i])  # a = poorer
    rows.append(dict(
        poor=a["name"], rich=b["name"], inc_ratio=b.income / a.income,
        pop_ratio=max(a["pop"], b["pop"]) / min(a["pop"], b["pop"]),
        age65_gap=abs(a.age65 - b.age65), age75_gap=abs(a.age75 - b.age75),
        race_gap=sum(abs(a[k] - b[k]) for k in ("white", "black", "amind", "hisp")) / 2,
        dens_ratio=max(a.density, b.density) / min(a.density, b.density),
        d_poor=a.deaths100k, d_rich=b.deaths100k, death_ratio=a.deaths100k / b.deaths100k,
        c_poor=a.cases100k, c_rich=b.cases100k, inc_poor=a.income, inc_rich=b.income,
        case_ratio=a.cases100k / b.cases100k))
allpairs = pd.DataFrame(rows)
matched = allpairs[(allpairs.pop_ratio <= MAX_POP_RATIO) & (allpairs.age65_gap <= MAX_AGE65_GAP)
                   & (allpairs.age75_gap <= MAX_AGE75_GAP) & (allpairs.race_gap <= MAX_RACE_GAP)
                   & (allpairs.dens_ratio <= MAX_DENSITY_RATIO)]
tested = matched[matched.inc_ratio >= MIN_INCOME_RATIO].sort_values("inc_ratio", ascending=False)
n_poorer_worse = int((tested.death_ratio > 1).sum())
n_clear = int((tested.death_ratio >= 1.25).sum())


def gained(name, a, b):
    f = fips_of[name]
    return d100k.loc[b, f] - d100k.loc[a, f]


VAX_ALL_ADULTS = "2021-04-07"  # NC opened vaccine eligibility to everyone 16+
DELTA = ("2021-06-30", "2021-11-30")
PRE = ("2020-02-29", VAX_ALL_ADULTS)


def wave_ratio(poor, rich, span):
    return gained(poor, *span) / gained(rich, *span)


n_widened = int(sum(wave_ratio(p, r, DELTA) > wave_ratio(p, r, PRE) for p, r in zip(tested.poor, tested.rich)))

L, H = t.loc[fips_of[LEAD[0]]], t.loc[fips_of[LEAD[1]]]
med_case, med_death = tested.case_ratio.median(), tested.death_ratio.median()
n_death_bigger = int((tested.death_ratio > tested.case_ratio).sum())  # = poorer county had more deaths per case
steep = (tested.assign(lift=tested.death_ratio / tested.case_ratio)).sort_values('lift').iloc[-1]
flat_names = ', '.join(f'{p} vs {r}' for p, r in zip(tested[tested.death_ratio <= tested.case_ratio].poor, tested[tested.death_ratio <= tested.case_ratio].rich))
case_ratio = L.cases100k / H.cases100k
death_ratio = L.deaths100k / H.deaths100k
excess = L.deaths - L["pop"] * H.deaths100k / 1e5  # Columbus deaths at Person's death rate
pre_l, pre_h = gained(LEAD[0], *PRE), gained(LEAD[1], *PRE)
del_l, del_h = gained(LEAD[0], *DELTA), gained(LEAD[1], *DELTA)
ro = allpairs[(allpairs.poor == "Robeson") & (allpairs.rich == "Orange")].iloc[0]

print(tested[["poor", "rich", "inc_ratio", "pop_ratio", "age65_gap", "race_gap", "dens_ratio", "d_poor", "d_rich",
              "death_ratio", "case_ratio"]].round(2).to_string(index=False))
print(f"{len(matched)} matched pairs; {len(tested)} with >= {MIN_INCOME_RATIO}x income gap; poorer worse in "
      f"{n_poorer_worse}, by >=25% in {n_clear}; gap widened in Delta in {n_widened}")
print(f"lead: cases {case_ratio:.2f}x deaths {death_ratio:.2f}x excess {excess:.0f}; pre {pre_l:.0f}/{pre_h:.0f} "
      f"delta {del_l:.0f}/{del_h:.0f}")


def times(r):
    """Say a ratio in words for slide text: 2.05 -> 'twice'."""
    n = round(r)
    return "twice" if n == 2 else f"{n} times"


def inc_rank(name):
    return int(t.income.rank()[fips_of[name]])


def k(v):
    return f"{v / 1000:.0f}k"


def money(v):
    return f"${v / 1000:.0f}k"


# ---------------------------------------------------------------- SVG helpers
def esc(s):
    return str(s).replace("&", "&amp;").replace("<", "&lt;")


def text(x, y, s, cls="", anchor="start"):
    return f'<text x="{x:.1f}" y="{y:.1f}" class="{cls}" text-anchor="{anchor}">{esc(s)}</text>'


def svg(w, h, body, label, y0=0):
    return (f'<svg viewBox="0 {y0} {w} {h}" class="chart" preserveAspectRatio="xMidYMid meet" '
            f'role="img" aria-label="{esc(label)}">{body}</svg>')


# ---------- NC map (cover, dark background)
def nc_map(w=760, h=330):
    rings = []
    for f in geo["features"]:
        g = f["geometry"]
        polys = [g["coordinates"]] if g["type"] == "Polygon" else g["coordinates"]
        rings.append((int(f["id"]), [p[0] for p in polys]))
    xs = [x for _, ps in rings for p in ps for x, _ in p]
    ys = [y for _, ps in rings for p in ps for _, y in p]
    kx = np.cos(np.radians(35.5))
    s = min((w - 8) / ((max(xs) - min(xs)) * kx), (h - 8) / (max(ys) - min(ys)))

    def P(x, y):
        return 4 + (x - min(xs)) * kx * s, 4 + (max(ys) - y) * s

    lo, hi = fips_of[LEAD[0]], fips_of[LEAD[1]]
    out = []
    for fips, ps in rings:
        cls = {lo: "m-low", hi: "m-high"}.get(fips, "m-out")
        d = "".join("M" + "L".join("%.1f,%.1f" % P(x, y) for x, y in p) + "Z" for p in ps)
        out.append(f'<path d="{d}" class="{cls}"/>')

    def centroid(fips):
        p = np.array([pp for f_, ps in rings if f_ == fips for pp in ps[0]])
        return P(p[:, 0].mean(), p[:, 1].mean())

    lx, ly = centroid(lo)
    hx, hy = centroid(hi)
    out.append(text(lx, ly + 46, LEAD[0], "map-lab low", "middle"))
    if hx > w * 0.75:  # county near the coast: put its label to the left so it isn't clipped
        out.append(text(hx - 28, hy + 6, LEAD[1], "map-lab high", "end"))
    else:
        out.append(text(hx, hy - 42, LEAD[1], "map-lab high", "middle"))
    return svg(w, h + 80, "".join(out), f"Map of North Carolina highlighting {LEAD[0]} and {LEAD[1]} counties", y0=-50)


# ---------- side-by-side profile (slide 2)
RURAL_DENSITY = 250  # NC Rural Center: a county under 250 people per square mile is rural


def profile():
    def row(lab, lv, hv, same):
        return (f'<div class="prow {"same" if same else "diff"}"><span class="plabel">{lab}</span>'
                f'<b class="c-low">{lv}</b><b class="c-high">{hv}</b>'
                f'<span class="pverdict">{"Similar" if same else "Different"}</span></div>')

    rural = lambda r: "Rural" if r.density < RURAL_DENSITY else "Urban"
    head = (f'<div class="prow phead"><span></span><b class="c-low">{LEAD[0]}</b>'
            f'<b class="c-high">{LEAD[1]}</b><span></span></div>')
    return (f'<div class="profile">{head}'
            + row("People", k(L["pop"]), k(H["pop"]), True)
            + row("Age 65+", f"{L.age65:.0f}%", f"{H.age65:.0f}%", True)
            + row("Setting", rural(L), rural(H), True).replace("<b ", '<b data-word="1" ')
            + row("Median household income", money(L.income), money(H.income), False)
            + row("Living in poverty", f"{L.poverty:.0f}%", f"{H.poverty:.0f}%", False)
            + "</div>")


# ---------- average cases and deaths, poorer vs richer side of the matched pairs (slide 3)
def bars(w=740, h=510):
    groups = [("Cases per 100k people", tested.c_rich.mean(), tested.c_poor.mean()),
              ("Deaths per 100k people", tested.d_rich.mean(), tested.d_poor.mean())]
    top, base, bw, gap = 100, h - 50, 120, 24
    out = []
    for i, (lab, rv, pv) in enumerate(groups):
        cx = w * (0.26 + 0.5 * i)
        m = max(rv, pv)
        for j, (v, cls, name) in enumerate(((rv, "b-high", "Higher income"), (pv, "b-low", "Lower income"))):
            x = cx - bw - gap / 2 + j * (bw + gap)
            bh = (base - top) * v / m
            out.append(f'<rect x="{x:.1f}" y="{base - bh:.1f}" width="{bw}" height="{bh:.1f}" class="{cls}"/>')
            out.append(text(x + bw / 2, base - bh - 10, f"{v:,.0f}", "bval " + cls, "middle"))
            out.append(text(x + bw / 2, base + 26, name, "bname " + cls, "middle"))
        # how many times bigger the lower-income bar is, written inside the bottom of that bar
        out.append(text(cx + gap / 2 + bw / 2, base - 18, f"{pv / rv:.1f}x", "bmult", "middle"))
        out.append(f'<line x1="{cx - bw - 30:.1f}" y1="{base}" x2="{cx + bw + 30:.1f}" y2="{base}" class="base"/>')
        out.append(text(cx, 30, lab, "glab", "middle"))
    return svg(w, h, "".join(out), "Average cases and deaths per 100k, lower- vs higher-income counties in 10 matched pairs")


# ---------- timeline (slide 4)
def timeline(w=740, h=560):
    l, r, top, bot = 56, 140, 64, 66
    lo, hi = fips_of[LEAD[0]], fips_of[LEAD[1]]
    wk = d100k[[lo, hi]].resample("W-SUN").last()
    t0, t1 = wk.index[0], wk.index[-1]
    ymax = 550  # top just above Richmond's final ~500, axis still starts at zero

    def X(d):
        return l + (pd.Timestamp(d) - t0) / (t1 - t0) * (w - l - r)

    def Y(v):
        return top + (1 - v / ymax) * (h - top - bot)

    out = []
    da, db = DELTA
    out.append(f'<rect x="{X(da):.1f}" y="{top}" width="{X(db) - X(da):.1f}" height="{h - top - bot}" class="band"/>')
    for v in range(0, ymax + 1, 100):
        out.append(f'<line x1="{l}" y1="{Y(v):.1f}" x2="{w - r}" y2="{Y(v):.1f}" class="grid"/>')
        out.append(text(l - 10, Y(v) + 5, f"{v}", "tick", "end"))
    for yr in (2021, 2022, 2023):
        out.append(text(X(f"{yr}-01-01"), h - bot + 26, str(yr), "tick", "middle"))
    my = (top + h - bot) / 2
    out.append(text((l + w - r) / 2, 26, "Total COVID deaths per 100k residents", "ctitle", "middle"))
    out.append(text((l + w - r) / 2, h - 6, "Date", "axlab", "middle"))
    vx = X(VAX_ALL_ADULTS)
    out.append(f'<line x1="{vx:.1f}" y1="{top}" x2="{vx:.1f}" y2="{h - bot}" class="vax"/>')
    for f, cls in ((hi, "ln-high"), (lo, "ln-low")):
        pts = " ".join(f"{X(d):.1f},{Y(v):.1f}" for d, v in wk[f].items())
        out.append(f'<polyline points="{pts}" class="{cls}"/>')
    out.append(text(w - r + 10, Y(wk[lo].iloc[-1]) + 6, LEAD[0], "end-lab c-low"))
    out.append(text(w - r + 10, Y(wk[hi].iloc[-1]) + 6, LEAD[1], "end-lab c-high"))
    bx = (X(da) + X(db)) / 2
    in_band = wk[(wk.index >= pd.Timestamp(da)) & (wk.index <= pd.Timestamp(db))]
    out.append(text(bx, Y(in_band[lo].max()) - 26, f"+{del_l:.0f}", "dnum c-low", "middle"))  # above the orange line, inside the band
    out.append(text(bx, Y(in_band[hi].min()) + 34, f"+{del_h:.0f}", "dnum c-high", "middle"))  # below the blue line, inside the band
    return svg(w, h, "".join(out), f"Cumulative COVID deaths per 100k, {LEAD[0]} vs {LEAD[1]}")


# ---------- every tested pair (slide 5)
def dumbbell(w=740, h=560):
    l, r, top, bot = 250, 30, 34, 46
    xmax = 700

    def X(v):
        return l + v / xmax * (w - l - r)

    n = len(tested)
    step = (h - top - bot) / n
    out = []
    for v in range(0, xmax + 1, 100):
        out.append(f'<line x1="{X(v):.1f}" y1="{top - 10}" x2="{X(v):.1f}" y2="{h - bot}" class="grid"/>')
        out.append(text(X(v), h - bot + 22, str(v), "tick", "middle"))
    out.append(text((l + w - r) / 2, h - 2, "COVID deaths per 100k residents", "axlab", "middle"))
    out.append(text(l - 14, top - 14, "Lower- vs higher-income county", "colhead", "end"))
    for i, row in enumerate(tested.itertuples()):
        y = top + step * (i + 0.5)
        lead = (row.poor, row.rich) == LEAD
        out.append(f'<line x1="{X(row.d_rich):.1f}" y1="{y:.1f}" x2="{X(row.d_poor):.1f}" y2="{y:.1f}" class="db-line"/>')
        out.append(f'<circle cx="{X(row.d_rich):.1f}" cy="{y:.1f}" r="8" class="pt-high"/>')
        out.append(f'<circle cx="{X(row.d_poor):.1f}" cy="{y:.1f}" r="8" class="pt-low"/>')
        out.append(f'<text x="{l - 14}" y="{y + 5:.1f}" class="db-lab{" lead" if lead else ""}" text-anchor="end">'
                   f'<tspan class="c-low">{esc(row.poor)}</tspan> vs <tspan class="c-high">{esc(row.rich)}</tspan></text>')
    return svg(w, h, "".join(out), "Deaths per 100k in each matched pair: the lower-income county is never lower")


# ---------- scoreboard of every tested pair: which county lost more people
CLEAR = 1.25  # a death-rate gap of 25% or more counts as "clearly more"


def scoreboard():
    def tile(r):
        lead = " lead" if (r.poor, r.rich) == LEAD else ""
        return (f'<div class="tile{lead}"><b class="c-low">{esc(r.poor)}</b>'
                f'<span>vs</span><b class="c-high">{esc(r.rich)}</b></div>')

    groups = [
        ("Lower-income county lost clearly more", "g-low", tested[tested.death_ratio >= CLEAR]),
        ("About even", "g-even", tested[(tested.death_ratio < CLEAR) & (tested.death_ratio > 1 / CLEAR)]),
        ("Higher-income county lost clearly more", "g-high", tested[tested.death_ratio <= 1 / CLEAR]),
    ]
    out = []
    for lab, cls, g in groups:
        tiles = "".join(tile(r) for r in g.sort_values("death_ratio", ascending=False).itertuples())
        tiles = tiles or '<div class="tile none">None</div>'
        out.append(f'<div class="sgroup {cls}"><div class="shead"><span>{lab}</span><b>{len(g)}</b></div>'
                   f'<div class="tiles">{tiles}</div></div>')
    return f'<div class="scoreboard">{"".join(out)}</div>'


# ---------- one bar per tested pair: how much higher the lower-income county's death rate was
def gapbars(w=740, h=560):
    l, r, top, bot = 230, 24, 40, 70
    lo_v, hi_v = -50, 200

    def X(v):
        return l + (v - lo_v) / (hi_v - lo_v) * (w - l - r)

    rows = tested.assign(gap=100 * (tested.death_ratio - 1)).sort_values("gap", ascending=False)
    step = (h - top - bot) / len(rows)
    out = [f'<rect x="{X(lo_v):.1f}" y="{top - 6}" width="{X(0) - X(lo_v):.1f}" height="{h - top - bot + 6}" class="other-zone"/>',
           text((X(lo_v) + X(0)) / 2, top + (h - top - bot) / 2 - 10, "Higher-income", "zone-lab", "middle"),
           text((X(lo_v) + X(0)) / 2, top + (h - top - bot) / 2 + 10, "county worse", "zone-lab", "middle"),
           text((X(lo_v) + X(0)) / 2, top + (h - top - bot) / 2 + 34, "None", "zone-none", "middle")]
    for v in range(lo_v, hi_v + 1, 50):
        out.append(f'<line x1="{X(v):.1f}" y1="{top - 6}" x2="{X(v):.1f}" y2="{h - bot}" class="{"zero" if v == 0 else "grid"}"/>')
        out.append(text(X(v), h - bot + 22, f"{v:+d}%" if v else "0", "tick", "middle"))
    for i, row in enumerate(rows.itertuples()):
        y = top + step * i
        bh = step * 0.62
        cls = "b-low" if row.death_ratio >= CLEAR else "b-even"
        out.append(f'<rect x="{X(0):.1f}" y="{y + (step - bh) / 2:.1f}" width="{X(row.gap) - X(0):.1f}" height="{bh:.1f}" class="{cls}"/>')
        lead = " lead" if (row.poor, row.rich) == LEAD else ""
        out.append(f'<text x="{l - 14}" y="{y + step / 2 + 6:.1f}" class="db-lab{lead}" text-anchor="end">'
                   f'<tspan class="c-low">{esc(row.poor)}</tspan> vs <tspan class="c-high">{esc(row.rich)}</tspan></text>')
    out.append(text((l + w - r) / 2, h - 18, "How much higher the lower-income county's death rate was", "axlab", "middle"))
    out.append(text(l - 14, top - 16, "Lower- vs higher-income county", "colhead", "end"))
    return svg(w, h, "".join(out), "Death rate gap in each matched pair; the higher-income county was never clearly worse")


# ---------- simplest summary of every tested pair: how many pairs fell each way
def tally(w=740, h=620):
    l, r, top, bot = 10, 10, 120, 90
    groups = [("Lower-income county", "had more deaths", "b-low", tested[tested.death_ratio >= CLEAR]),
              ("About", "even", "b-even", tested[(tested.death_ratio < CLEAR) & (tested.death_ratio > 1 / CLEAR)]),
              ("Higher-income county", "had more deaths", "b-high", tested[tested.death_ratio <= 1 / CLEAR])]
    ymax = max(len(g) for *_, g in groups)  # tallest bar reaches the top; its count sits above it

    def Y(v):
        return top + (1 - v / ymax) * (h - top - bot)

    out = [text((l + w - r) / 2, 22, "In each matched pair, which county had more COVID deaths?", "ctitle", "middle")]
    weights = [1.15, 1.15, 0.7]  # the empty third column needs less room
    slots = [(w - l - r) * wt / sum(weights) for wt in weights]
    seg = Y(0) - Y(1)
    x = l
    for i, ((a, b, cls, g), slot) in enumerate(zip(groups, slots)):
        cx = x + slot / 2
        bw = min(slot * 0.86, 210)
        # one stacked block per pair, biggest gap at the bottom, each labeled with its two counties
        for j, row in enumerate(g.sort_values("death_ratio", ascending=False).itertuples()):
            y = Y(j + 1)
            lead = " lead" if (row.poor, row.rich) == LEAD else ""
            out.append(f'<rect x="{cx - bw / 2:.1f}" y="{y:.1f}" width="{bw:.1f}" height="{seg:.1f}" class="{cls} seg{lead}"/>')
            out.append(f'<text x="{cx:.1f}" y="{y + seg / 2 + 5:.1f}" class="seg-lab{lead}" text-anchor="middle">'
                       f'{esc(row.poor)} vs {esc(row.rich)}</text>')
        out.append(text(cx, Y(len(g)) - 12, str(len(g)), "tnum " + cls, "middle"))
        out.append(text(cx, h - bot + 30, a, "tlab", "middle"))
        out.append(text(cx, h - bot + 52, b, "tlab", "middle"))
        x += slot
    # explain the blocks in the empty space above the shorter bars
    kx = l + slots[0] + 24
    ny = Y(ymax) + seg * 0.8  # a bit below the top of the tallest bar
    note = ["Two counties with similar size, age,", "race and rurality, but different incomes"]
    pad, bw_note = 20, 362  # box sized to its text, centered over the two shorter bars
    kx = l + slots[0] + (slots[1] + slots[2] - bw_note) / 2
    out.append(f'<rect x="{kx:.1f}" y="{ny:.1f}" width="{bw_note}" height="{2 * pad + 22 + 24 * len(note):.1f}" rx="8" class="tnote"/>')
    out.append(text(kx + pad, ny + pad + 15, "Matched pair", "tnote-t"))
    for k, line in enumerate(note):
        out.append(text(kx + pad, ny + pad + 41 + 24 * k, line, "tnote-b"))
    out.append(f'<line x1="{l}" y1="{Y(0):.1f}" x2="{w - r}" y2="{Y(0):.1f}" class="base"/>')
    return svg(w, h, "".join(out), "Matched county pairs grouped by which county had more COVID deaths")


# ---------- small multiples: one mini bar chart per tested pair, deaths per 100k in each county
def minis(w=740, h=560):
    cols, rows_n = 5, 2
    top, gx, gy = 64, 14, 18
    cw = (w - gx * (cols - 1)) / cols
    ch = (h - top - 40 - gy * (rows_n - 1)) / rows_n
    vmax = 700
    order = tested.sort_values("death_ratio", ascending=False)
    out = [text(w / 2, 26, "COVID deaths per 100k residents, each matched county pair", "ctitle", "middle")]
    for i, row in enumerate(order.itertuples()):
        x0 = (i % cols) * (cw + gx)
        y0 = top + (i // cols) * (ch + gy)
        lead = " lead" if (row.poor, row.rich) == LEAD else ""
        out.append(f'<rect x="{x0:.1f}" y="{y0:.1f}" width="{cw:.1f}" height="{ch:.1f}" rx="8" class="mcard{lead}"/>')
        out.append(text(x0 + cw / 2, y0 + 24, row.poor, "mname c-low", "middle"))
        out.append(text(x0 + cw / 2, y0 + 44, row.rich, "mname c-high", "middle"))
        base = y0 + ch - 14
        hmax = ch - 100
        bw = cw * 0.3
        for j, (v, cls) in enumerate(((row.d_poor, "b-low"), (row.d_rich, "b-high"))):
            bx = x0 + cw / 2 - bw - 4 + j * (bw + 8)
            bh = hmax * v / vmax
            out.append(f'<rect x="{bx:.1f}" y="{base - bh:.1f}" width="{bw:.1f}" height="{bh:.1f}" class="{cls}"/>')
            out.append(text(bx + bw / 2, base - bh - 6, f"{v:.0f}", "mval " + cls, "middle"))
        out.append(f'<line x1="{x0 + 10:.1f}" y1="{base:.1f}" x2="{x0 + cw - 10:.1f}" y2="{base:.1f}" class="base"/>')
    ky = h - 12
    out.append(f'<rect x="{w / 2 - 190}" y="{ky - 13}" width="16" height="16" rx="3" class="b-low"/>')
    out.append(text(w / 2 - 166, ky, "Lower-income county", "dn-key"))
    out.append(f'<rect x="{w / 2 + 20}" y="{ky - 13}" width="16" height="16" rx="3" class="b-high"/>')
    out.append(text(w / 2 + 44, ky, "Higher-income county", "dn-key"))
    return svg(w, h, "".join(out), "Deaths per 100k in each of the 10 matched county pairs")


# ---------- all tested pairs in one grouped bar chart: deaths per 100k, lower- vs higher-income county
def grouped(w=740, h=570):
    l, r, top, bot = 200, 50, 56, 62
    vmax = 700

    def X(v):
        return l + v / vmax * (w - l - r)

    order = tested.sort_values("death_ratio", ascending=False)
    step = (h - top - bot) / len(order)
    bh = step * 0.34
    out = [text((l + w - r) / 2, 24, "COVID deaths per 100k residents", "ctitle", "middle")]
    for v in range(0, vmax + 1, 100):
        out.append(f'<line x1="{X(v):.1f}" y1="{top - 4}" x2="{X(v):.1f}" y2="{h - bot}" class="grid"/>')
        out.append(text(X(v), h - bot + 20, str(v), "tick", "middle"))
    for i, row in enumerate(order.itertuples()):
        y = top + step * i
        lead = (row.poor, row.rich) == LEAD
        if lead:
            out.append(f'<rect x="6" y="{y + 1:.1f}" width="{w - 10}" height="{step - 2:.1f}" rx="6" class="lead-row"/>')
        for j, (v, cls) in enumerate(((row.d_poor, "b-low"), (row.d_rich, "b-high"))):
            by = y + step / 2 - bh - 1 + j * (bh + 2)
            out.append(f'<rect x="{X(0):.1f}" y="{by:.1f}" width="{X(v) - X(0):.1f}" height="{bh:.1f}" class="{cls}"/>')
            out.append(text(X(v) + 6, by + bh - 3, f"{v:.0f}", "gval " + cls))
        out.append(f'<text x="{l - 12}" y="{y + step / 2 - 3:.1f}" class="glab-n c-low{" lead" if lead else ""}" text-anchor="end">{esc(row.poor)}</text>')
        out.append(f'<text x="{l - 12}" y="{y + step / 2 + 15:.1f}" class="glab-n c-high{" lead" if lead else ""}" text-anchor="end">{esc(row.rich)}</text>')
    out.append(f'<line x1="{X(0):.1f}" y1="{top - 4}" x2="{X(0):.1f}" y2="{h - bot}" class="zero"/>')
    ky = h - 10
    out.append(f'<rect x="{w / 2 - 190}" y="{ky - 13}" width="16" height="16" rx="3" class="b-low"/>')
    out.append(text(w / 2 - 166, ky, "Lower-income county", "dn-key"))
    out.append(f'<rect x="{w / 2 + 20}" y="{ky - 13}" width="16" height="16" rx="3" class="b-high"/>')
    out.append(text(w / 2 + 44, ky, "Higher-income county", "dn-key"))
    return svg(w, h, "".join(out), "Deaths per 100k in each of the 10 matched county pairs")


# ---------------------------------------------------------------- slides
INCOME_KEY = (f'<div class="key"><span><i class="k-low"></i><b>Lower income:</b> '
              f'{money(tested.inc_poor.min())} to {money(tested.inc_poor.max())}</span>'
              f'<span><i class="k-high"></i><b>Higher income:</b> '
              f'{money(tested.inc_rich.min())} to {money(tested.inc_rich.max())}</span></div>')
def brief(question, answer, action, stage, notes, stage_cls=""):
    """One slide: DHHS panel on the left (their question, our answer, their next step), evidence on the right.
    answer = (short lead or "", [bullets])."""
    lead, points = answer
    lead_html = f'<p class="lead">{lead}</p>' if lead else ""
    bullets = "".join(f"<li>{b}</li>" for b in points)
    return f"""
<section class="slide brief">
  <div class="panel">
    <h2 class="q">{question}</h2>
    <div class="ans">{lead_html}<ul>{bullets}</ul></div>
  </div>
  <div class="stage {stage_cls}">{stage}</div>
  <aside class="notes">{notes} <b>What DHHS can do:</b> {action}</aside>
</section>"""


slides = [f"""
<section class="slide cover">
  <div class="cover-top">
    <h1>Where should help go first in the next pandemic?</h1>
    <p class="who cover-who">A briefing for the NC DHHS Office of Health Equity</p>
  </div>
  <div class="cover-map">{nc_map()}</div>
  <aside class="notes"><b>~1:00.</b> Open with the audience and their problem. "We're briefing the NC DHHS Office of
    Health Equity. When the next pandemic hits, they decide which counties get testing, vaccines and outreach first.
    Our question is what they should base that on." Point at the map: "{LEAD[0]} County, in the Sandhills on the South Carolina border,
    and {LEAD[1]} County, in the northeast around Elizabeth City. Both are rural and about the same size. {LEAD[0]}'s median household
    income is {money(L.income)}; {LEAD[1]}'s is {money(H.income)}."</aside>
</section>"""]

def logo(name, alt):
    """Embed a logo from presentation/logos/ (from Wikimedia Commons) as a data URI; the deck can't load outside images."""
    import base64
    data = base64.b64encode(Path(f"presentation/logos/{name}.svg").read_bytes()).decode()
    return f'<img class="logo logo-{name}" src="data:image/svg+xml;base64,{data}" alt="{alt}">'


SOURCES = [  # logo, fields we took from that source (name, what it measures), years
    (logo("nyt", "The New York Times"), [("Cases", "running total"), ("Deaths", "running total")], "Every day, 2020 to 2023"),
    (logo("census", "U.S. Census Bureau"), [("Population", "people"), ("Age 65 and older", "percent"),
                                             ("Median income", "dollars"), ("Poverty", "percent"),
                                             ("Land area", "square miles")], "Year 2020"),
]


def data_sources():
    # two source cards listing each field and its unit, merging into one county table
    cards = "".join(
        f'<div class="srccol"><div class="spacer"></div><div class="src"><div class="src-logo">{lg}</div><div class="fields">'
        + "".join(f'<div class="field"><b>{n}</b><span>{u}</span></div>' for n, u in fields)
        + f'</div><p class="src-yrs">{y}</p></div><div class="stub"></div></div>'
        for lg, fields, y in SOURCES)
    merge = '<div class="merge" aria-hidden="true"></div>'
    days = (nyt.date.max() - nyt.date.min()).days + 1
    years = int(days // 365.25)  # rounded down, shown as "3+"
    records = int(len(nyt) // 100000 * 100000)  # rounded down, shown as "100,000+"
    stats = [(t.deaths100k.notna().sum(), "counties"), (f"{records:,}+", "daily records"), (f"{years}+", "years")]
    flow = "".join(f'<div class="fstep"><b>{v}</b><span>{lab}</span></div>' for v, lab in stats)
    return f'<div class="pipe"><div class="srcs">{cards}</div>{merge}<div class="flow">{flow}</div></div>'


slides.append(brief(
    "Our data",
    ("", ["All 100 North Carolina counties", "Counted per 100,000 residents",
          "Every day from March 2020 to March 2023",
          "Two free, public sources: the New York Times and the Census Bureau"]),
    "Every source is free and public, so DHHS can rerun this before the next outbreak.",
    data_sources(),
    f"""<b>~0:45.</b> Keep this quick. Three kinds of data, all public. COVID cases and deaths come from the New York
    Times' county dataset, which collects daily counts from state and local health departments; we used every NC county
    from March 2020 until the Times stopped updating in March 2023. Population, age and race come from the Census Bureau's
    2020 county estimates. Income and poverty come from the Census Bureau's Small Area Income and Poverty Estimates
    (SAIPE), the same numbers FRED publishes. We used county land area to measure how rural each county is. Every rate
    in the deck is per 100,000 residents, so big and small counties can be compared fairly.
    Citations: The New York Times, Coronavirus (Covid-19) Data in the United States, github.com/nytimes/covid-19-data.
    U.S. Census Bureau, County Population by Characteristics 2020 to 2023 (cc-est2023-alldata-37).
    U.S. Census Bureau, SAIPE 2020 state and county estimates (est20-nc). County boundaries: Plotly datasets,
    geojson-counties-fips.json. Logos: Wikimedia Commons.""",
    "center"))

slides.append(brief(
    "A fair comparison",
    ("", ["Comparing look-alike counties lets us isolate the effect of income",
          f"{LEAD[0]} and {LEAD[1]} are alike in size, age, race and rural setting",
          f"{LEAD[0]} households earn about {round(100 * (1 - L.income / H.income))}% less, and more live in poverty"]),
    "Income is known before an outbreak, so it can guide plans early.",
    profile(),
    f"""<b>~1:30.</b> Why matched counties: poorer counties also tend to be older, more rural, or have a different
    racial makeup, and all of those affect COVID deaths. Comparing a poor county with a rich one at random mixes all
    of that together. So we searched every pair of NC counties (4,950 pairs) for ones that are alike in population,
    share over 65, share over 75, race mix and how rural they are. {LEAD[0]} and {LEAD[1]} were the closest match with
    a large income gap: {LEAD[0]} ranks {inc_rank(LEAD[0])} of 100 counties in income and {LEAD[1]} ranks {inc_rank(LEAD[1])} (1 = lowest). Both are
    rural ({L.density:.0f} and {H.density:.0f} people per square mile; the NC Rural Center counts any county under 250 as rural). Say out loud that the racial makeup is similar too (not shown on the slide): {LEAD[0]} is {100 - L.x_white:.0f}% residents of color, {LEAD[1]} {100 - H.x_white:.0f}%. {LEAD[0]} is {L.x_black:.0f}% Black and {L.x_hisp:.0f}% Hispanic; {LEAD[1]} is {H.x_black:.0f}% Black and {H.x_hisp:.0f}% Hispanic. Credit: the matching idea started in Graham's notebook.""",
    "center"))

slides.append(brief(
    "Deaths over time",
    ("", ["Nearly even until vaccines opened to all adults (dashed)",
                                f"July to November 2021 (shaded): {LEAD[0]} lost {times(del_l / del_h)} as many",
                                f"The gap grew in {n_widened} of {len(tested)} matched county pairs"]),
    "Send vaccine outreach to low-income counties first, as soon as doses arrive.",
    timeline(),
    f"""<b>~1:45.</b> Two lines, cumulative deaths per 100k. Before vaccines the two were nearly even
    (+{pre_l:.0f} vs +{pre_h:.0f} per 100k). Vaccines opened to all adults on April 7, 2021. From July to November 2021 (shaded; this was the Delta variant wave),
    {LEAD[0]} added {del_l:.0f} deaths per 100k and {LEAD[1]} added {del_h:.0f}. This isn't just one pair: the gap
    grew during Delta in {n_widened} of our {len(tested)} matched pairs. We don't have county vaccination data in our
    dataset, so we can show the timing but not prove vaccination is the cause. It's consistent with low-income counties
    getting vaccinated later, which DHHS can act on."""))

slides.append(brief(
    "The pattern holds statewide",
    ("", [f"In {n_clear} of {len(tested)} matched county pairs, the lower-income county lost clearly more people",
             "None went the other way"]),
    "Score each county's risk using income and age together.",
    tally(),
    f"""<b>~1:30.</b> Each block is one matched county pair, sorted into three bars by which county had more COVID deaths per 100k.
    "More" means at least 25% higher; anything closer counts as about even. Eight pairs: the lower-income county had more deaths.
    Two (Wilkes vs Stokes, Johnston vs Union) were about even. Zero went the other way. Our main pair is outlined. In {n_clear} of {len(tested)} pairs the poorer county lost clearly more people;
    the richer county never did. Two pairs are nearly tied ({", ".join(f"{p} vs {r}" for p, r in zip(tested[tested.death_ratio < 1.25].poor, tested[tested.death_ratio < 1.25].rich))}).
    Be upfront about the limits: we picked the matching rules ourselves; a pair just below our income cutoff (Alleghany vs
    Mitchell, two very small counties) went the other way; and income travels with things we couldn't measure, like
    baseline health and hospital access. So this shows income is a reliable warning sign, not that income alone causes
    the deaths. For comparison, Robeson vs Orange shows a {ro.death_ratio:.1f}× gap, but those counties differ a lot in
    race and rurality, so we didn't use them as a fair match."""))

slides.append(brief(
    "Cases vs deaths",
    ("", [f"Bars average all {len(tested)} matched county pairs",
          "Similar case rates, but far more deaths in lower-income counties",
          "The gap opens after infection, pointing to differences in access to care and underlying health"]),
    "Plan by expected deaths, not by reported cases.",
    bars() + INCOME_KEY,
    f"""<b>~1:30.</b> Each bar is an average over our {len(tested)} matched pairs: orange is the poorer county in each
    pair, blue the richer one. Left: the poorer counties had only {tested.c_poor.mean() / tested.c_rich.mean():.1f}× the cases.
    Right: {tested.d_poor.mean() / tested.d_rich.mean():.1f}× the deaths. Pair by pair, the death gap beat the case gap in
    {n_death_bigger} of {len(tested)}. The typical (median) pair: {med_case:.1f}× the cases but {med_death:.1f}×
    the deaths. So if DHHS had ranked counties by cases, the poorer counties would have looked only slightly worse off.
    If asked about our main pair: there the two gaps are about equal, {case_ratio:.2f}× cases to {death_ratio:.2f}× deaths: Richmond had more cases
    and more deaths. The starkest is {steep.poor} vs {steep.rich}: almost the same case rate ({steep.case_ratio:.2f}×) but
    {steep.death_ratio:.2f}× the deaths. The one exception, {flat_names}, is even on both. Framing: case rates were similar, deaths were not, so the gap opens after infection. Likely reasons are access to
    care and underlying health; our data can't separate them. If asked, lower testing in poorer counties could also undercount cases."""))

slides.append(f"""
<section class="slide brief ask">
  <div class="panel">
    <p class="who">Our recommendation to NC DHHS</p>
    <h2>Use income to decide where help goes first</h2>
  </div>
  <div class="stage steps">
    <div class="step"><span class="n">1</span><div><h3>Rank every county by income and age before the next outbreak starts</h3></div>
      <div class="proof"><b>{n_clear} of {len(tested)}</b><span>pairs where the lower-income county lost more</span></div></div>
    <div class="step"><span class="n">2</span><div><h3>Send vaccines and outreach to low-income counties first</h3></div>
      <div class="proof"><b>{del_l / del_h:.0f}x</b><span>{LEAD[0]} deaths after vaccines arrived</span></div></div>
    <div class="step"><span class="n">3</span><div><h3>Track deaths per case in each county, not just case counts</h3></div>
      <div class="proof"><b>{tested.d_poor.mean() / tested.d_rich.mean():.1f}x</b><span>deaths, but only {tested.c_poor.mean() / tested.c_rich.mean():.1f}x cases</span></div></div>
  </div>
  <aside class="notes"><b>~1:30.</b> {L.deaths:.0f} {LEAD[0]} residents died. At {LEAD[1]}'s rate it would have been
    about {L.deaths - excess:.0f}, roughly {excess:,.0f} fewer people in a county of {k(L['pop'])}. That's an estimate
    from one pair, not a forecast. Walk the three steps; each comes from one of our findings. Step 1: in {n_clear} of {len(tested)} matched county pairs
    the lower-income county lost clearly more people. Step 2: {LEAD[0]} and {LEAD[1]} were nearly even before vaccines, then
    {LEAD[0]} lost {times(del_l / del_h)} as many from July to November 2021. Step 3: the lower-income county had more deaths per
    case in {n_death_bigger} of {len(tested)} pairs. Close: "In {n_clear} of {len(tested)} matched
    pairs, the poorer county lost clearly more people, and none went the other way. Income told us where the danger was before the case counts did."
    Then questions.</aside>
</section>""")

# ---------------------------------------------------------------- page
CSS = """
/* Layout: 1280x720 canvas scaled to fit. Content slides = dark DHHS panel (left) + evidence stage (right). */
:root{
  --navy:#0e2638; --navy-2:#173a54; --on-navy:#eef3f7; --on-navy-2:#9db4c7;
  --paper:#f6f4ef; --ink:#14212c; --muted:#5f6e7a; --rule:#dcd8cf;
  --low:#d0611b; --low-lite:#f39a52; --high:#1f62a0; --high-lite:#7dbfee; --other:#b9c1c8;
  --display:"Outfit","Arial Narrow",system-ui,sans-serif; --body:"Public Sans",system-ui,-apple-system,"Segoe UI",sans-serif;
  --road:"Outfit","Arial Narrow",system-ui,sans-serif; --mono:"IBM Plex Mono",ui-monospace,Menlo,monospace; color-scheme:light;
}
html,body{height:100%}
body{background:#081520;color:var(--ink);font-family:var(--body);overflow:hidden;
  padding-left:max(0px,env(safe-area-inset-left,0px));padding-right:max(0px,env(safe-area-inset-right,0px))}
#stage{position:fixed;inset:0;display:grid;place-items:center}
#deck{width:1280px;height:720px;position:relative;transform-origin:center center;flex:none}
.slide{position:absolute;inset:0;display:none;overflow:hidden;background:var(--paper)}
.slide.on{display:grid}
p{margin:0}
h1,h2,h3{margin:0;font-family:var(--display);text-wrap:balance}
.c-low{color:var(--low);fill:var(--low)} .c-high{color:var(--high);fill:var(--high)}
.who{font:700 15px/1.2 var(--body);color:var(--low-lite)}
.notes{display:none}
body.show-notes .notes{display:block;position:absolute;left:0;right:0;bottom:0;background:#081520;color:#e8eef3;
  font:15px/1.45 var(--body);padding:14px 56px 18px;max-height:46%;overflow:auto;border-top:3px solid var(--low);z-index:5}
body.show-notes .notes b{color:var(--low-lite)}

/* cover */
.cover{background:var(--navy);color:var(--on-navy);grid-template-columns:1fr;grid-template-rows:auto 1fr auto;row-gap:8px;padding:56px 64px 36px 64px}
.cover-top{display:flex;flex-direction:column;gap:18px;align-self:start;padding-top:10px}
.cover-who{font-size:20px}
.hook{font:700 28px/1.2 var(--display);color:var(--on-navy-2);margin-top:-4px}
.cover h1{font-family:var(--road);font-weight:900;font-size:62px;line-height:1.04;font-weight:800;letter-spacing:-.01em;max-width:none}
.cover .sub{font-size:22px;color:var(--on-navy-2)}
.cover-map{display:flex;align-items:center;justify-content:center;min-width:0;min-height:0}
.cover-map .chart{width:auto;height:100%;max-width:100%}
.byline{grid-column:1/-1}
.byline{font-size:16px;color:var(--on-navy-2)}
.m-out{fill:#2c4c66} .m-in{fill:#36556f} .m-low{fill:var(--low-lite)} .m-high{fill:var(--high-lite)}
.cover-map path{stroke:#4f6f8a;stroke-width:.9}
.cover-map path.m-low,.cover-map path.m-high{stroke:var(--navy);stroke-width:1.2}
.map-lab{font:800 25px var(--road);letter-spacing:.01em;paint-order:stroke;stroke:var(--navy);stroke-width:3px}
.map-lab.low{fill:var(--low-lite)} .map-lab.high{fill:var(--high-lite)}
.map-sub{font:500 15px var(--body);fill:var(--on-navy);paint-order:stroke;stroke:var(--navy);stroke-width:4px}

/* brief layout */
.brief{grid-template-columns:450px 1fr}
.panel{background:var(--navy);color:var(--on-navy);padding:48px 40px 40px 48px;display:flex;flex-direction:column;gap:14px}
.panel .q{font:800 44px/1.08 var(--display);color:var(--on-navy);margin-top:4px}
.ans{display:flex;flex-direction:column;gap:16px;margin-top:22px}
.ans .lead{font:700 30px/1.2 var(--display);color:var(--low-lite)}
.ans ul{list-style:none;display:flex;flex-direction:column;gap:16px;padding:0;margin:0}
.ans li{position:relative;padding-left:24px;font:500 23px/1.35 var(--body);color:var(--on-navy)}
.ans li::before{content:"";position:absolute;left:0;top:.5em;width:10px;height:10px;border-radius:2px;background:var(--low-lite)}
.ask .panel h2{font-size:38px;line-height:1.1;font-weight:800;margin-top:6px}
.act{margin-top:auto;background:var(--navy-2);border-radius:6px;padding:18px 20px;display:flex;flex-direction:column;gap:6px}
.act p:not(.who){font:600 19px/1.35 var(--body)}
.stage{padding:36px 44px 24px;display:flex;flex-direction:column;justify-content:center;gap:10px;min-width:0;min-height:0}
.stage .chart{width:100%;height:auto;max-height:600px;display:block}
.foot{font:12px/1.4 var(--mono);color:var(--muted)}
.pipe{display:flex;flex-direction:column}
.srcs{display:grid;grid-template-columns:1fr 1fr;gap:16px}
.src{background:#fff;border-radius:8px;padding:20px 22px;display:flex;flex-direction:column;gap:14px}
.src-logo{height:56px;display:flex;align-items:center;justify-content:center}
.logo{max-height:52px;max-width:170px;display:block} .logo-nyt{height:48px}
.srccol{display:flex;flex-direction:column;align-items:center;min-width:0}
.srccol .src{width:100%;box-sizing:border-box}
.spacer{flex:1 1 0}
.stub{flex:1 1 20px;border-left:2.5px solid var(--muted);transform:translateX(1.25px)}
.fields{display:flex;flex-direction:column;justify-content:center}
.field{display:flex;justify-content:space-between;align-items:baseline;gap:12px;padding:8px 0;border-bottom:1.5px solid var(--rule)}
.field:last-child{border-bottom:none}
.field b{font:800 22px var(--display);color:var(--ink)}
.field span{font:600 14px var(--body);color:var(--muted);white-space:nowrap}
.src-yrs{font:700 18px var(--display);color:var(--high);text-align:center}
.merge{position:relative;height:22px;margin:0 calc(25% - 4px);border-top:2.5px solid var(--muted)}
.merge::after{content:"";position:absolute;left:50%;top:0;bottom:0;border-left:2.5px solid var(--muted);transform:translateX(-50%)}
.flow{display:grid;grid-template-columns:repeat(3,1fr);background:var(--navy-2);border-radius:8px;padding:22px 0}
.fstep{color:var(--on-navy);display:flex;flex-direction:column;align-items:center}
.fstep+.fstep{border-left:2px solid rgba(255,255,255,.18)}
.fstep b{font:700 42px/1 "Fraunces",Georgia,serif;letter-spacing:0}
.fstep small{font:600 20px "Fraunces",Georgia,serif;letter-spacing:0;color:var(--on-navy-2)}
.fstep span{font:600 15px var(--body);margin-top:6px;color:var(--on-navy-2)}
.ctitle{font:700 24px var(--display);fill:var(--ink)}
.tnum{font:800 44px var(--display)} text.tnum.b-low{fill:var(--low)} text.tnum.b-even{fill:var(--muted)} text.tnum.b-high{fill:var(--high)}
.seg{stroke:var(--paper);stroke-width:2} .seg.lead{stroke:var(--ink);stroke-width:3}
.seg-lab{font:600 14px var(--body);fill:#fff} .seg-lab.lead{font-weight:800}
rect.b-even.seg + .seg-lab{fill:var(--ink)}
.dn-lab{font:600 15px var(--body)} .dn-lab.lead{font-weight:800}
.dn-big{font:800 46px var(--display);fill:var(--low)} .dn-sub{font:600 15px var(--body);fill:var(--muted)}
.dn-key{font:600 16px var(--body);fill:var(--ink)}
.mcard{fill:#fff} .mcard.lead{stroke:var(--ink);stroke-width:2.5}
.mname{font:700 15px var(--display)} .mval{font:700 13px var(--mono)} text.mval.b-low{fill:var(--low)} text.mval.b-high{fill:var(--high)}
.lead-row{fill:#fff;stroke:var(--ink);stroke-width:1.5}
.glab-n{font:700 15px var(--display)} .glab-n.lead{font-weight:800}
.gval{font:700 12px var(--mono)} text.gval.b-low{fill:var(--low)} text.gval.b-high{fill:var(--high)}
.tnote-b{font:500 16px var(--body);fill:var(--ink)}
.tnote{fill:#fff;stroke:var(--ink);stroke-width:1.5} .tnote-t{font:700 17px var(--display);fill:var(--ink)} .tnote-s{font:600 15px var(--body);fill:var(--low)}
.bcap{font:500 17px var(--body);color:var(--ink);text-align:center;margin-top:-4px}
.bmult{font:800 30px var(--display);fill:#fff}
.tlab{font:600 17px var(--body);fill:var(--ink)}
.other-zone{fill:#e9eef2} .zone-lab{font:600 13px var(--body);fill:var(--muted)} .zone-none{font:800 20px var(--display);fill:var(--high)}
line.zero{stroke:var(--ink);stroke-width:1.5}
rect.b-even,path.b-even{fill:var(--other)}
.scoreboard{display:flex;flex-direction:column;gap:22px}
.sgroup .shead{display:flex;justify-content:space-between;align-items:baseline;border-bottom:2px solid var(--rule);padding-bottom:6px;margin-bottom:10px}
.sgroup .shead span{font:700 20px var(--display);color:var(--ink)}
.sgroup .shead b{font:800 34px/1 var(--display)}
.g-low .shead b{color:var(--low)} .g-even .shead b{color:var(--muted)} .g-high .shead b{color:var(--high)}
.tiles{display:grid;grid-template-columns:repeat(4,1fr);gap:10px}
.tile{background:#fff;border-radius:6px;padding:10px 14px;display:flex;flex-direction:column;border-left:6px solid var(--low)}
.g-even .tile{border-left-color:var(--other)}
.tile b{font:700 17px/1.2 var(--display)} .tile span{font:500 12px var(--body);color:var(--muted)}
.tile.lead{outline:2.5px solid var(--ink);outline-offset:-2.5px}
.tile.none{border:2px dashed var(--rule);background:none;color:var(--muted);font:600 16px var(--body);align-items:center;justify-content:center;padding:18px}
.key{display:flex;justify-content:center;gap:40px;font:500 18px var(--body);color:var(--ink)}
.key span{display:inline-flex;align-items:center;gap:8px}
.key i{width:16px;height:16px;border-radius:3px;display:inline-block} .k-low{background:var(--low)} .k-high{background:var(--high)}

/* profile (slide 2) */
.profile{display:flex;flex-direction:column}
.prow{display:grid;grid-template-columns:1fr 175px 175px 90px;align-items:center;gap:12px;padding:15px 16px;border-bottom:1px solid var(--rule)}
.prow b{font:800 46px/1 var(--display);font-variant-numeric:tabular-nums;text-align:right}
.plabel{font:600 19px/1.25 var(--body)}
.pverdict{font:700 14px var(--body);text-align:right;color:var(--muted)}
.prow.diff{background:#fff;border-radius:6px;border-bottom-color:transparent;margin-top:6px}
.prow.diff .pverdict{color:var(--low)}
.prow.same b{opacity:.75}
.prow b[data-word]{font-size:46px}
.phead{padding-top:0;border-bottom:2px solid var(--ink)} .phead b{font-size:24px;opacity:1}

/* charts */
.grid{stroke:#e3dfd6;stroke-width:1} .base{stroke:var(--ink);stroke-width:2}
.tick{font:15px var(--mono);fill:var(--muted)} .axlab{font:600 15px var(--body);fill:var(--muted)}
.b-high{fill:var(--high)} .b-low{fill:var(--low)}
.bval{font:700 22px var(--mono)} .bval.b-low{fill:var(--low)} .bval.b-high{fill:var(--high)}
.bname{font:700 19px var(--body)}
.glab{font:700 22px var(--display);fill:var(--ink)}
.gratio{font:800 48px var(--display);fill:var(--muted)} .gratio.hot{fill:var(--low)}
.band{fill:var(--low);opacity:.12}
.vax{stroke:var(--ink);stroke-width:1.5;stroke-dasharray:5 4}
.vlab{font:600 15px var(--body);fill:var(--ink)}
.dlab{font:800 18px var(--display);fill:var(--low)}
.dnum{font:800 34px var(--display)} .dnum2{font:700 20px var(--display)}
.ln-low,.ln-high{fill:none;stroke-width:4.5;stroke-linejoin:round} .ln-low{stroke:var(--low)} .ln-high{stroke:var(--high)}
.end-lab{font:800 20px var(--display)}
.trend{stroke:var(--muted);stroke-width:2;stroke-dasharray:6 5}
.pt-other{fill:var(--other)} .pt-low{fill:var(--low)} .pt-high{fill:var(--high)}
circle{stroke:var(--paper);stroke-width:2}
.plab-other{font:500 13px var(--body);fill:var(--muted)}
.plab-low{font:800 20px var(--display);fill:var(--low)} .plab-high{font:800 20px var(--display);fill:var(--high)}
.rnote{font:700 18px var(--mono);fill:var(--ink)}

.gratio2{font:800 34px var(--display);fill:var(--muted)} .gratio2.hot{fill:var(--low)}
.divider{stroke:var(--rule);stroke-width:1.5}
.colhead{font:700 14px var(--body);fill:var(--muted)}
.db-line{stroke:var(--ink);stroke-width:2;opacity:.35}
.db-lab{font:600 16px var(--body);fill:var(--ink)} .db-lab.lead{font-weight:800;font-size:17px}
.db-lab tspan.c-low{fill:var(--low)} .db-lab tspan.c-high{fill:var(--high)}
.db-ratio{font:700 18px var(--mono);fill:var(--muted)} .db-ratio.hot{fill:var(--low)}

.even{stroke:var(--ink);stroke-width:1.5;stroke-dasharray:4 4} .axis-v{stroke:var(--ink);stroke-width:2}
.sl-up{stroke:var(--low);stroke-width:3;opacity:.55} .sl-up-pt{fill:var(--low);opacity:.6}
.sl-flat{stroke:var(--other);stroke-width:2.5} .sl-flat-pt{fill:var(--other)}
.sl-lead{stroke:var(--ink);stroke-width:4} .sl-lead-pt{fill:var(--ink)}
.sl-lab{font:700 16px var(--body);fill:var(--ink)}
.med{font:800 22px var(--display);fill:var(--muted)} .med.hot{fill:var(--low)}
.med-pt{fill:var(--muted);stroke:var(--paper);stroke-width:3} .med-pt.hot{fill:var(--low)}

/* recommendation */
.ask .panel h2{font-size:42px}
.big{margin-top:auto}
.big b{display:block;font:800 104px/0.9 var(--display);color:var(--low-lite)}
.big span{display:block;font-size:19px;line-height:1.35;color:var(--on-navy);margin-top:10px;max-width:22ch}
.steps{gap:16px;justify-content:stretch;padding:40px 44px}
.steps .step{flex:1}
.step{display:grid;grid-template-columns:64px 1fr 190px;gap:18px;align-items:center;background:#fff;border-radius:8px;padding:26px 28px}
.step .n{font:800 52px/1 var(--display);color:var(--low)}
.step h3{font-size:28px;line-height:1.2;font-weight:700}
.step p{font:500 17px/1.3 var(--mono);color:var(--muted);margin-top:8px}
.proof{display:flex;flex-direction:column;align-items:center;text-align:center;border-left:2px solid var(--rule);padding-left:18px}
.proof b{font:800 44px/1 var(--display);color:var(--low)}
.proof span{font:600 14px/1.3 var(--body);color:var(--ink);margin-top:6px}

@media (prefers-reduced-motion:no-preference){.slide.on .stage{animation:in .35s ease-out}@keyframes in{from{opacity:.3;transform:translateX(12px)}to{opacity:1;transform:none}}}
"""

JS = """
const slides=[...document.querySelectorAll('.slide')];const deck=document.getElementById('deck');
let i=Math.max(0,Math.min(slides.length-1,(parseInt((location.hash.match(/^#s(\\d+)$/)||[])[1])||1)-1));
function fit(){const s=Math.min(innerWidth/1280,innerHeight/720);deck.style.transform=`scale(${s})`}
function show(n){i=Math.max(0,Math.min(slides.length-1,n));slides.forEach((s,k)=>s.classList.toggle('on',k===i));history.replaceState(null,'','#s'+(i+1))}
addEventListener('keydown',e=>{if(['ArrowRight','PageDown',' '].includes(e.key)){e.preventDefault();show(i+1)}
  else if(['ArrowLeft','PageUp'].includes(e.key)){e.preventDefault();show(i-1)}
  else if(e.key==='n'||e.key==='N')document.body.classList.toggle('show-notes');
  else if(e.key==='f'||e.key==='F'){document.fullscreenElement?document.exitFullscreen():document.documentElement.requestFullscreen?.().catch(()=>{})}});
deck.addEventListener('click',e=>{if(!e.target.closest('.notes'))show(i+1)});
addEventListener('resize',fit);fit();show(i);
"""

html = f"""<title>Twin Counties</title>
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Outfit:wght@600;700;800&family=Fraunces:opsz,wght@9..144,600;9..144,700&family=IBM+Plex+Mono:wght@400;500;600;700&family=Public+Sans:wght@400;500;600;700&display=swap">
<style>{CSS}</style>
<div id="stage"><div id="deck">{''.join(slides)}</div></div>
<script>{JS}</script>
"""
(OUT / "index.html").write_text('<!doctype html>\n<html lang="en"><head><meta charset="utf-8">\n' + html + "</html>\n")
print("wrote", OUT / "index.html")
