"""Figures on income, race and COVID-19 across the 15 selected NC counties.

  1. figures/death_vs_income_map.png      - NC map: median household income vs COVID deaths per 100k, 2020-2022
  2. figures/cases_vs_race_scatter.png    - COVID cases per 100k vs % Black population, per county
  3. figures/race_vs_income_scatter.png   - % Black population vs median household income, per county
  4. figures/deaths_over_time_by_income.png - cumulative COVID deaths per 100k over time, lines colored by income group

Usage:  python3 scripts/figures_income_deaths_race.py     (run from the repo root)

Needs data/census/cc-est2023-alldata-37.csv and data/geo/nc_counties.geojson.
Only the 15 selected counties have COVID/income data; the other 85 are drawn gray.
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.collections import PatchCollection
from matplotlib.ticker import FuncFormatter
from matplotlib.patches import Polygon

OUT = Path("figures")
OUT.mkdir(exist_ok=True)

INK, MUTED, GRID, NODATA = "#1f2933", "#616e7c", "#e4e7eb", "#d9dde2"
ACCENT = "#2f6f9f"
YEARS = [2020, 2021, 2022]
CENSUS_YEAR = {2020: 2, 2021: 3, 2022: 4}  # Census file YEAR code -> July 1 estimate

plt.rcParams.update({
    "font.family": "sans-serif", "text.color": INK, "axes.labelcolor": MUTED,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": GRID,
    "axes.spines.top": False, "axes.spines.right": False,
})

# ---------- load ----------
covid = pd.read_csv("data/nyt/nc_selected_counties_covid.csv", parse_dates=["date"])
income = pd.read_csv("data/fred/nc_selected_counties_median_hh_income.csv")
geo = json.load(open("data/geo/nc_counties.geojson"))

cen = pd.read_csv("data/census/cc-est2023-alldata-37.csv")
cen = cen[cen.AGEGRP == 0].copy()
cen["fips"] = 37000 + cen.COUNTY
cen["black"] = cen.BAC_MALE + cen.BAC_FEMALE  # Black alone or in combination
cen["pct_black"] = 100 * cen.black / cen.TOT_POP
pop = cen.pivot(index="fips", columns="YEAR", values="TOT_POP")
race = cen[cen.YEAR == CENSUS_YEAR[2020]].set_index("fips")["pct_black"]


def cumulative_on(date):
    """Cumulative cases/deaths per county on the last reported day <= date."""
    d = covid[covid.date <= date].sort_values("date").groupby("fips").tail(1)
    return d.set_index("fips")[["cases", "deaths"]]


# per-county, per-year table for the map
rows = []
for y in YEARS:
    c = cumulative_on(f"{y}-12-31")
    inc = income[income.year == y].set_index("fips").median_household_income
    t = c.join(inc, how="left")
    t["deaths_per_100k"] = 1e5 * t.deaths / pop.loc[t.index, CENSUS_YEAR[y]]
    t["year"] = y
    rows.append(t.reset_index())
yearly = pd.concat(rows)
names = covid.drop_duplicates("fips").set_index("fips").county


# ---------- 1. map ----------
def polys(feature):
    g = feature["geometry"]
    rings = [g["coordinates"]] if g["type"] == "Polygon" else g["coordinates"]
    return [Polygon(np.array(p[0]), closed=True) for p in rings]


def draw_map(ax, values, cmap, vmin, vmax, labels=None):
    for f in geo["features"]:
        fips = int(f["id"])
        v = values.get(fips, np.nan)
        color = NODATA if np.isnan(v) else cmap((v - vmin) / (vmax - vmin))
        pc = PatchCollection(polys(f), facecolor=color, edgecolor="white", linewidth=0.5)
        ax.add_collection(pc)
    ax.set_xlim(-84.4, -75.4)
    ax.set_ylim(33.7, 36.65)
    ax.set_aspect(1.22, adjustable="datalim")
    ax.axis("off")


inc_cmap = plt.get_cmap("Blues")
death_cmap = plt.get_cmap("Reds")
inc_lo, inc_hi = income[income.year.isin(YEARS)].median_household_income.agg(["min", "max"])
d_hi = yearly.deaths_per_100k.max()

fig, axes = plt.subplots(2, 3, figsize=(13, 5.6))
for j, y in enumerate(YEARS):
    s = yearly[yearly.year == y].set_index("fips")
    draw_map(axes[0, j], s.median_household_income.to_dict(), inc_cmap, inc_lo * 0.8, inc_hi)
    draw_map(axes[1, j], s.deaths_per_100k.to_dict(), death_cmap, 0, d_hi)
    axes[0, j].set_title(str(y), fontsize=14, fontweight="bold", color=INK, pad=6)
axes[0, 0].text(-0.02, 0.5, "Median household\nincome", transform=axes[0, 0].transAxes,
                rotation=90, ha="right", va="center", fontsize=11, color=MUTED)
axes[1, 0].text(-0.02, 0.5, "COVID deaths\nper 100k (cumulative)", transform=axes[1, 0].transAxes,
                rotation=90, ha="right", va="center", fontsize=11, color=MUTED)

for row, (cmap, lo, hi, label, fmt) in enumerate([
    (inc_cmap, inc_lo * 0.8, inc_hi, "Median household income", "${x:,.0f}"),
    (death_cmap, 0, d_hi, "Cumulative deaths per 100k, end of year", "{x:,.0f}"),
]):
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(lo, hi))
    cax = fig.add_axes([0.93, 0.52 - row * 0.43, 0.012, 0.3])
    cb = fig.colorbar(sm, cax=cax)
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=9, length=0)
    cb.ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _, f=fmt: f.format(x=v)))

fig.suptitle("Did poorer counties lose more people to COVID? Income vs. deaths across NC, 2020-2022",
             fontsize=15, fontweight="bold", x=0.03, ha="left", y=0.97)
fig.text(0.03, 0.885, "Gray = county not in our 15-county sample. Deaths are cumulative through Dec 31 of each year "
         "(NYT), per 100k residents (Census estimate).", fontsize=10, color=MUTED)
fig.subplots_adjust(left=0.07, right=0.91, top=0.80, bottom=0.02, wspace=0.02, hspace=0.04)
fig.savefig(OUT / "death_vs_income_map.png", dpi=200)
plt.close(fig)

# ---------- 2 & 3. scatters ----------
final = cumulative_on("2023-03-23")
sc = final.join(race.rename("pct_black")).join(pop[CENSUS_YEAR[2020]].rename("pop"))
sc["cases_per_100k"] = 1e5 * sc.cases / sc["pop"]
sc["income_2020"] = income[income.year == 2020].set_index("fips").median_household_income
sc["name"] = names


def scatter(x, y, xlabel, ylabel, title, subtitle, fname, xfmt=None, yfmt=None, offsets=None):
    fig, ax = plt.subplots(figsize=(9, 6.2))
    ax.scatter(sc[x], sc[y], s=sc["pop"] / 1500 + 30, color=ACCENT, alpha=0.85,
               edgecolor="white", linewidth=1.5, zorder=3)
    m, b = np.polyfit(sc[x], sc[y], 1)
    xs = np.linspace(sc[x].min(), sc[x].max(), 50)
    ax.plot(xs, m * xs + b, color=MUTED, lw=1.5, ls="--", zorder=2)
    r = np.corrcoef(sc[x], sc[y])[0, 1]
    for fips, r_ in sc.iterrows():
        dx, dy = (offsets or {}).get(r_["name"], (7, 6))
        ax.annotate(r_["name"], (r_[x], r_[y]), xytext=(dx, dy), textcoords="offset points",
                    fontsize=9, color=INK)
    ax.set_xlabel(xlabel, fontsize=11)
    ax.set_ylabel(ylabel, fontsize=11)
    ax.grid(color=GRID, lw=0.8, zorder=0)
    ax.set_axisbelow(True)
    if xfmt:
        ax.xaxis.set_major_formatter(xfmt)
    if yfmt:
        ax.yaxis.set_major_formatter(yfmt)
    ax.text(0.98, 0.04, f"r = {r:.2f}   (n = {len(sc)} counties)", transform=ax.transAxes,
            ha="right", fontsize=10, color=MUTED)
    fig.suptitle(title, fontsize=14, fontweight="bold", x=0.06, ha="left", y=0.97)
    fig.text(0.06, 0.905, subtitle, fontsize=10, color=MUTED)
    fig.subplots_adjust(top=0.85, left=0.1, right=0.96, bottom=0.11)
    fig.savefig(OUT / fname, dpi=200)
    plt.close(fig)
    return r


r1 = scatter("pct_black", "cases_per_100k", "Black population (% of county, 2020)",
             "Cumulative COVID cases per 100k (through Mar 2023)",
             "COVID cases vs. racial makeup of NC counties",
             "Each dot is one county; dot size = population.",
             "cases_vs_race_scatter.png",
             offsets={"Wake": (24, 6), "Mecklenburg": (24, 6), "Forsyth": (-50, 10)},
             xfmt=FuncFormatter(lambda v, _: f"{v:.0f}%"),
             yfmt=FuncFormatter(lambda v, _: f"{v:,.0f}"))
r2 = scatter("pct_black", "income_2020", "Black population (% of county, 2020)",
             "Median household income, 2020",
             "Racial makeup vs. income across NC counties",
             "Each dot is one county; dot size = population.",
             "race_vs_income_scatter.png",
             offsets={"Wake": (26, 6), "Mecklenburg": (26, 6), "Tyrrell": (-42, -14), "Bladen": (7, 8)},
             xfmt=FuncFormatter(lambda v, _: f"{v:.0f}%"),
             yfmt=FuncFormatter(lambda v, _: f"${v:,.0f}"))

# ---------- 4. deaths over time by income group ----------
GROUP_COLORS = {"Top 5 income": "#2f6f9f", "Middle 5 income": "#8a94a0", "Bottom 5 income": "#d9822b"}
inc20 = income[income.year == 2020].set_index("fips").median_household_income.sort_values()
groups = {f: g for fs, g in zip([inc20.index[:5], inc20.index[5:10], inc20.index[10:]],
                                ["Bottom 5 income", "Middle 5 income", "Top 5 income"]) for f in fs}

days = pd.date_range(covid.date.min(), covid.date.max())
deaths = covid.pivot(index="date", columns="fips", values="deaths").reindex(days).ffill().fillna(0)
census_year = pd.Series(np.clip(days.year - 2018, 2, 5), index=days)  # 2020->2 ... 2023->5
per100k = deaths.copy()
for f in deaths.columns:
    per100k[f] = 1e5 * deaths[f] / pop.loc[f, census_year.values].values

fig, ax = plt.subplots(figsize=(10, 6))
for f in per100k.columns:
    ax.plot(per100k.index, per100k[f], color=GROUP_COLORS[groups[f]], lw=1.8, alpha=0.95, zorder=3)
# end-of-line county labels, nudged apart so they don't overlap
ends = per100k.iloc[-1].sort_values()
ypos, gap = [], 21
for v in ends:
    ypos.append(max(v, ypos[-1] + gap) if ypos else v)
for (f, v), y in zip(ends.items(), ypos):
    ax.annotate(names[f], (per100k.index[-1], v), xytext=(per100k.index[-1] + pd.Timedelta(days=14), y),
                fontsize=8.5, color=INK, va="center",
                arrowprops=dict(arrowstyle="-", color=GRID, lw=0.8))
ax.set_xlim(per100k.index[0], per100k.index[-1] + pd.Timedelta(days=150))
ax.set_ylabel("Cumulative COVID deaths per 100k residents", fontsize=11)
ax.grid(axis="y", color=GRID, lw=0.8)
ax.set_axisbelow(True)
ax.xaxis.set_major_formatter(plt.matplotlib.dates.DateFormatter("%b %Y"))
handles = [plt.Line2D([], [], color=c, lw=3, label=k) for k, c in reversed(list(GROUP_COLORS.items()))]
ax.legend(handles=handles, loc="upper left", frameon=False, fontsize=10, title="Counties grouped by 2020 median household income",
          title_fontsize=9)
fig.suptitle("Cumulative COVID-19 Deaths per 100k Over Time, by Income Group",
             fontsize=14, fontweight="bold", x=0.06, ha="left", y=0.97)
fig.text(0.06, 0.905, "Each line is one county (15 in our sample). Deaths from NYT; population from Census estimates.",
         fontsize=10, color=MUTED)
fig.subplots_adjust(top=0.85, left=0.1, right=0.96, bottom=0.09)
fig.savefig(OUT / "deaths_over_time_by_income.png", dpi=200)
plt.close(fig)
grp_final = per100k.iloc[-1].groupby(pd.Series(groups)).mean().round(0)
print(grp_final)

print(sc[["name", "pct_black", "cases_per_100k", "income_2020"]].round(1).sort_values("pct_black").to_string())
print(f"cases~race r={r1:.2f}; race~income r={r2:.2f}")
print(yearly.assign(name=yearly.fips.map(names)).pivot(index="name", columns="year", values="deaths_per_100k").round(0))
