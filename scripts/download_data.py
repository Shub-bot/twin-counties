"""Download and clean the COVID (NYT) and economic (FRED) data for selected NC counties.

Usage:  python3 scripts/download_data.py [output_dir]      (default: ./data)

Writes:
  <out>/nyt/nc_selected_counties_covid.csv
  <out>/fred/nc_selected_counties_unemployment_monthly.csv
  <out>/fred/nc_selected_counties_median_hh_income.csv
  <out>/fred/nc_selected_counties_poverty_pct.csv
  <out>/fred/raw/<series>.csv            (untouched FRED downloads)

Note: FRED rejects requests with custom user-agents / date params from some
networks, so plain requests are used.
"""
import csv
import io
import sys
import urllib.request
from pathlib import Path

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "data")

# fips -> (county, FRED monthly unemployment series id)
COUNTIES = {
    "37119": ("Mecklenburg", "NCMECK9URN"),
    "37183": ("Wake", "NCWAKE3URN"),
    "37063": ("Durham", "NCDURH8URN"),
    "37081": ("Guilford", "NCGUIL1URN"),
    "37067": ("Forsyth", "NCFORS5URN"),
    "37021": ("Buncombe", "NCBUNC1URN"),
    "37135": ("Orange", "NCORAN2URN"),
    "37155": ("Robeson", "NCROBE7URN"),
    "37083": ("Halifax", "NCHALI0URN"),
    "37061": ("Duplin", "NCDUPL1URN"),
    "37095": ("Hyde", "NCHYDE5URN"),
    "37075": ("Graham", "NCGRAH5URN"),
    "37177": ("Tyrrell", "NCTYRR7URN"),
    "37173": ("Swain", "NCSWAI3URN"),
    "37017": ("Bladen", "NCBLAD7URN"),
}

NYT_URL = "https://raw.githubusercontent.com/nytimes/covid-19-data/master/us-counties-{year}.csv"
NYT_YEARS = (2020, 2021, 2022, 2023)
FRED_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={id}"


def fetch(url):
    with urllib.request.urlopen(url, timeout=180) as r:
        return r.read().decode("utf-8")


def write_csv(path, header, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    print(f"{path}: {len(rows)} rows")


def nyt():
    rows = []
    for year in NYT_YEARS:
        for r in csv.DictReader(io.StringIO(fetch(NYT_URL.format(year=year)))):
            if r["fips"] in COUNTIES:
                rows.append([r["date"], r["county"], r["state"], r["fips"], r["cases"], r["deaths"]])
    write_csv(OUT / "nyt" / "nc_selected_counties_covid.csv",
              ["date", "county", "state", "fips", "cases", "deaths"], rows)


def fred_series(series_id):
    text = fetch(FRED_URL.format(id=series_id))
    raw = OUT / "fred" / "raw" / f"{series_id}.csv"
    raw.parent.mkdir(parents=True, exist_ok=True)
    raw.write_text(text)
    return list(csv.reader(io.StringIO(text)))[1:]  # drop header; blank values kept


def fred():
    # monthly unemployment rate, 2015 onward
    rows = []
    for fips, (county, sid) in COUNTIES.items():
        for date, val in fred_series(sid):
            if val != "" and date >= "2015":
                rows.append([date, county, fips, val])
    write_csv(OUT / "fred" / "nc_selected_counties_unemployment_monthly.csv",
              ["date", "county", "fips", "unemployment_rate"], rows)

    # annual series, 2010 onward: (series id template, output file, value column)
    annual = [
        ("MHINC{f}A052NCEN", "nc_selected_counties_median_hh_income.csv", "median_household_income"),
        ("PPAANC{f}A156NCEN", "nc_selected_counties_poverty_pct.csv", "poverty_pct_all_ages"),
    ]
    for template, fname, col in annual:
        rows = []
        for fips, (county, _) in COUNTIES.items():
            for date, val in fred_series(template.format(f=fips)):
                if val != "" and date >= "2010":
                    rows.append([date[:4], county, fips, val])
        write_csv(OUT / "fred" / fname, ["year", "county", "fips", col], rows)


if __name__ == "__main__":
    nyt()
    fred()
