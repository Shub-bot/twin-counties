"""Figures on income and COVID-19 cases and fatality across the 15 selected NC counties.

  1. figures/income_vs_cases_scatter.png - median household income vs. cumulative COVID
     cases per 100k, per county. Dot color = case fatality rate (deaths / cases),
     dot size = population.
  2. figures/weekly_cases_heatmap.png    - county x week heatmap of new COVID cases per 100k,
     for 5 counties spread across the income range (lowest to highest).

Usage:  python3 scripts/figures_income_vs_cases.py     (run from the repo root)

Data: NYT COVID counts, FRED median household income, Census population estimates.
"""
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, PowerNorm
from matplotlib.ticker import FuncFormatter

OUT = Path("figures")
OUT.mkdir(exist_ok=True)

INK, MUTED, GRID = "#1f2933", "#616e7c", "#e4e7eb"
CENSUS_2020 = 2  # Census file YEAR code for the July 1, 2020 estimate

plt.rcParams.update({
    "font.family": "sans-serif", "text.color": INK, "axes.labelcolor": MUTED,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": GRID,
    "axes.spines.top": False, "axes.spines.right": False,
})

# Single-hue sequential ramp (light -> dark blue) used by both charts. Built around the
# team's blue (#2f6f9f in Sean's charts, #005b96 in Graham's) so the figures match.
RAMP = LinearSegmentedColormap.from_list(
    "team_blue", ["#f3f7fb", "#cfe0ee", "#93bad8", "#2f6f9f", "#005b96", "#0b2f4f"])

# ---------- load ----------
covid = pd.read_csv("data/nyt/nc_selected_counties_covid.csv", parse_dates=["date"])
income = pd.read_csv("data/fred/nc_selected_counties_median_hh_income.csv")
cen = pd.read_csv("data/census/cc-est2023-alldata-37.csv")
cen = cen[(cen.AGEGRP == 0) & (cen.YEAR == CENSUS_2020)].copy()
cen["fips"] = 37000 + cen.COUNTY
pop = cen.set_index("fips").TOT_POP

names = covid.drop_duplicates("fips").set_index("fips").county
inc20 = income[income.year == 2020].set_index("fips").median_household_income

# ---------- 1. scatter: income vs. cases, colored by fatality rate ----------
final = covid.sort_values("date").groupby("fips").tail(1).set_index("fips")
sc = final[["cases", "deaths"]].copy()
sc["name"] = names
sc["pop"] = pop
sc["income"] = inc20
sc["cases_per_100k"] = 1e5 * sc.cases / sc["pop"]
sc["cfr"] = 100 * sc.deaths / sc.cases  # % of reported cases that ended in death

fig, ax = plt.subplots(figsize=(10, 6.4))
cfr_norm = plt.Normalize(0.3, 1.3)
pts = ax.scatter(sc.income, sc.cases_per_100k, c=sc.cfr, cmap=RAMP, norm=cfr_norm,
                 s=np.sqrt(sc["pop"]) / 2.2 + 40, edgecolor="white", linewidth=1.5, zorder=3)

m, b = np.polyfit(sc.income, sc.cases_per_100k, 1)
xs = np.linspace(sc.income.min(), sc.income.max(), 50)
ax.plot(xs, m * xs + b, color=MUTED, lw=1.3, ls="--", zorder=2)
r = np.corrcoef(sc.income, sc.cases_per_100k)[0, 1]

offsets = {"Wake": (-12, 18), "Mecklenburg": (18, 0), "Orange": (-8, -16), "Durham": (10, 8),
           "Buncombe": (10, -12), "Guilford": (-30, -22), "Forsyth": (-6, 14),
           "Duplin": (10, 4), "Robeson": (10, 6), "Halifax": (10, -2), "Bladen": (10, 2),
           "Tyrrell": (-44, 4), "Hyde": (8, -12), "Graham": (-48, -8), "Swain": (8, -10)}
for _, row in sc.iterrows():
    dx, dy = offsets.get(row["name"], (8, 6))
    ax.annotate(row["name"], (row.income, row.cases_per_100k), xytext=(dx, dy),
                textcoords="offset points", fontsize=9, color=INK)

ax.set_xlabel("Median household income, 2020", fontsize=11)
ax.set_ylabel("Total COVID cases per 100k residents (Mar 2020 - Mar 2023)", fontsize=11)
ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"${v / 1000:.0f}k"))
ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
ax.grid(color=GRID, lw=0.8, zorder=0)
ax.set_axisbelow(True)
ax.text(0.98, 0.96, f"Income vs. cases: r = {r:.2f}  (n = {len(sc)} counties)",
        transform=ax.transAxes, ha="right", va="top", fontsize=10, color=MUTED)

cb = fig.colorbar(pts, ax=ax, fraction=0.035, pad=0.02)
cb.outline.set_visible(False)
cb.ax.tick_params(labelsize=9, length=0)
cb.ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.1f}%"))
cb.set_label("Case fatality rate (deaths / cases)", fontsize=10, color=MUTED)

fig.suptitle("Median Income vs. Total COVID Cases of NC Counties",
             fontsize=14, fontweight="bold", x=0.06, ha="left", y=0.97)
fig.text(0.06, 0.905, "Each dot is one county. Darker = higher share of cases that ended in death. "
         "Dot size = population.", fontsize=10, color=MUTED)
fig.subplots_adjust(top=0.85, left=0.1, right=0.9, bottom=0.1)
fig.savefig(OUT / "income_vs_cases_scatter.png", dpi=200)
plt.close(fig)

# ---------- 2. heatmap: weekly new cases per 100k, counties sorted by income ----------
days = pd.date_range(covid.date.min(), covid.date.max())
cum = covid.pivot(index="date", columns="fips", values="cases").reindex(days).ffill().fillna(0)
weekly = cum.resample("W-SUN").last().diff().clip(lower=0)  # negative = data corrections
weekly.iloc[0] = cum.resample("W-SUN").last().iloc[0]
weekly = weekly.iloc[:-1]  # drop the final partial week
per100k = weekly.div(pop[weekly.columns], axis=1) * 1e5

# 5 counties spread evenly across the income range (lowest income on top):
# lowest, ~25th percentile, middle, ~75th percentile, highest
ranked = inc20.sort_values().index
order = ranked[[0, 4, 7, 10, 14]]  # Robeson, Bladen, Duplin, Durham, Wake
grid = per100k[order].T

fig, ax = plt.subplots(figsize=(13, 4.6))
x0, x1 = mdates.date2num(grid.columns[0] - pd.Timedelta(days=7)), mdates.date2num(grid.columns[-1])
vmax = np.nanpercentile(grid.values, 99.5)
im = ax.imshow(grid.values, aspect="auto", cmap=RAMP, norm=PowerNorm(0.5, vmin=0, vmax=vmax),
               extent=[x0, x1, len(order), 0], interpolation="nearest")
# white gaps between county rows
for i in range(1, len(order)):
    ax.axhline(i, color="white", lw=1.5)

ax.set_yticks(np.arange(len(order)) + 0.5)
ax.set_yticklabels([f"{names[f]}  ${inc20[f] / 1000:.0f}k" for f in order], fontsize=11, color=INK)
ax.tick_params(axis="y", length=0)
ax.xaxis_date()
ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 4, 7, 10]))
ax.xaxis.set_major_formatter(mdates.DateFormatter("%b\n%Y"))
ax.tick_params(axis="x", labelsize=9)
for s in ax.spines.values():
    s.set_visible(False)

# label the big waves along the top
waves = [("Winter 2020-21", "2021-01-10"), ("Delta", "2021-09-05"), ("Omicron", "2022-01-16")]
for label, d in waves:
    ax.annotate(label, (mdates.date2num(pd.Timestamp(d)), 0), xytext=(0, 6),
                textcoords="offset points", ha="center", va="bottom", fontsize=9.5,
                color=INK, fontweight="bold", annotation_clip=False)

ax.text(-0.01, 1.05, "Lowest income", transform=ax.transAxes, ha="right", fontsize=9, color=MUTED)
ax.text(-0.01, -0.09, "Highest income", transform=ax.transAxes, ha="right", va="top",
        fontsize=9, color=MUTED)

cb = fig.colorbar(im, ax=ax, fraction=0.02, pad=0.015)
cb.outline.set_visible(False)
cb.ax.tick_params(labelsize=9, length=0)
cb.ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
cb.set_label("New cases per 100k residents, per week", fontsize=10, color=MUTED)

fig.suptitle("Weekly New COVID Cases of NC Counties by Median Income",
             fontsize=14, fontweight="bold", x=0.03, ha="left", y=0.97)
fig.text(0.03, 0.875, "5 counties from lowest to highest 2020 median household income. "
         "Each column is one week. Darker = more new cases per 100k.", fontsize=10, color=MUTED)
fig.subplots_adjust(top=0.74, left=0.13, right=0.95, bottom=0.14)
fig.savefig(OUT / "weekly_cases_heatmap.png", dpi=200)
plt.close(fig)

# ---------- numbers for the write-up ----------
print(sc[["name", "income", "cases_per_100k", "cfr"]].sort_values("income").round(2).to_string())
print(f"income ~ cases r = {r:.2f}; income ~ CFR r = {np.corrcoef(sc.income, sc.cfr)[0, 1]:.2f}")

waves_tbl = pd.DataFrame({label: per100k.loc[a:b_, order].sum() for label, a, b_ in [
    ("Winter 2020-21", "2020-11-01", "2021-02-28"), ("Delta", "2021-07-15", "2021-10-31"),
    ("Omicron", "2021-12-15", "2022-02-28")]}).rename(index=names)
print("cases per 100k during each wave, heatmap counties:\n", waves_tbl.round(0).to_string())
