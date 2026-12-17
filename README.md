# Twin Counties: Income and COVID-19 Deaths in North Carolina

DATA 150 final project by Team Biomedical.

When the next pandemic hits, health officials have to decide which counties get testing, vaccines and outreach first. We asked what they should base that on. We compared **matched pairs of North Carolina counties** that are alike in size, age, race mix and rurality but differ in income, and looked at how COVID-19 played out in each.

The result is a briefing aimed at the NC DHHS Office of Health Equity. Open [`presentation/index.html`](presentation/index.html) in a browser to see it (arrow keys to move, `N` for speaker notes, `F` for fullscreen), or read the slides as a PDF: [`presentation/Twin_Counties.pdf`](presentation/Twin_Counties.pdf).

## What we found

- **Main pair:** Richmond County (median household income about $42k) and Pasquotank County (about $57k) are both rural, with about 43k and 41k residents and the same share of residents aged 65+. Their deaths per 100k were nearly even until vaccines opened to all adults. From July to November 2021 Richmond added about twice as many deaths per 100k as Pasquotank.
- **Across 10 matched pairs:** the lower-income county had clearly more COVID deaths per 100k in 8 pairs, about the same in 2, and the higher-income county never had more.
- **Cases vs. deaths:** averaged over the 10 pairs, lower-income counties had about 1.1x the cases but about 1.5x the deaths, so the gap opens after infection. This points to differences in access to care and underlying health, but our data cannot separate them.
- **Recommendation:** use income and age to decide where help goes first, send vaccines and outreach to low-income counties first, and track deaths per case rather than only case counts.

These are associations. We chose the matching rules ourselves, and income travels with factors we could not measure, such as baseline health and hospital access. A matched pair just below our income cutoff (Alleghany vs. Mitchell, two very small counties) went the other way.

## How the matching works

We search all 4,950 pairs of the 100 NC counties and keep pairs where:

| Rule | Threshold |
|---|---|
| Population | larger county at most 1.5x the smaller |
| Share aged 65+ | within 2.0 percentage points |
| Share aged 75+ | within 1.2 percentage points |
| Race and ethnicity mix | at most 12% of residents would need to be in a different group for the two mixes to match |
| Population density | within 2x |
| Income | richer county earns at least 25% more |

The thresholds are constants at the top of [`scripts/make_presentation.py`](scripts/make_presentation.py).

## Repository layout

```
.
├── presentation/               Final deck (self-contained HTML, plus a PDF copy) and logos
├── scripts/
│   ├── download_data.py            Downloads and cleans the NYT, FRED and Census SAIPE data
│   ├── make_presentation.py        Matched-pair analysis; builds presentation/index.html
│   ├── figures_income_deaths_race.py   Maps and scatterplots for 15 selected counties
│   ├── figures_income_vs_cases.py      Income vs. cases scatterplot and weekly-cases heatmap
│   ├── county_pairs_delta_wave.ipynb   Early exploration: comparing county pairs in the Delta wave
│   └── build_report_nikhil_binoy.py    Builds one of the individual write-ups in reports/
├── figures/                    Static charts produced by the scripts
├── reports/                    Individual visualization write-ups from earlier in the semester
└── data/                       All input data (see below)
```

## Running it

Run everything from the repository root.

```bash
pip install -r requirements.txt

python3 scripts/download_data.py            # 15 selected counties: NYT COVID counts + FRED economic series
python3 scripts/download_data.py --all-nc   # all 100 counties: NYT COVID counts + Census SAIPE income and poverty
python3 scripts/make_presentation.py        # rebuilds presentation/index.html
python3 scripts/figures_income_deaths_race.py
python3 scripts/figures_income_vs_cases.py
```

The data files are already committed, so the scripts also run without downloading anything. The report builder `scripts/build_report_nikhil_binoy.py` needs `reportlab` and the figures from `figures_income_vs_cases.py`. The LaTeX write-up in `reports/` builds with `xelatex`.

## Data

| Data | Source | Location |
|---|---|---|
| Daily cumulative COVID cases and deaths by county, March 2020 to March 2023 | The New York Times, [Coronavirus (Covid-19) Data in the United States](https://github.com/nytimes/covid-19-data) | `data/nyt/` |
| Monthly unemployment, annual median household income and poverty (15 counties) | U.S. Census Bureau via [FRED](https://fred.stlouisfed.org/), Federal Reserve Bank of St. Louis | `data/fred/` |
| Median household income and poverty, all 100 counties, 2020 | U.S. Census Bureau, [SAIPE 2020 state and county estimates](https://www.census.gov/programs-surveys/saipe.html) (`est20-nc`) | `data/saipe/` |
| County population by age, sex and race, 2020 to 2023 | U.S. Census Bureau, [County Population by Characteristics: 2020-2023](https://www2.census.gov/programs-surveys/popest/datasets/2020-2023/counties/asrh/) (`cc-est2023-alldata-37`) | `data/census/` |
| County boundaries and land area | Plotly datasets, [`geojson-counties-fips.json`](https://github.com/plotly/datasets), limited to NC | `data/geo/` |

Every rate is per 100,000 residents so large and small counties can be compared. The NYT data is released for non-commercial use under its own license, so check that repository's terms before reusing it.

## Team

| Member | Contributions |
|---|---|
| Harrison Cohen | Matched-county analysis and the final presentation, extension of the data download to all 100 counties |
| Graham Dickey | Early county-pair exploration (the matching idea started here) |
| Nikhil Binoy | Income vs. cases scatterplot and weekly cases heatmap |
| Sean Helaili | Data download pipeline, income and deaths maps and charts |

The write-ups in `reports/` are each member's individual submission for the course's data-visualization assignment, kept here for the record.

## License

The code and our own write-ups are released under the [MIT License](LICENSE). The data belongs to its original sources (see above) and is not covered by this license.
