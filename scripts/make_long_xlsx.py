"""
Make data_long/exoplanet_summary.xlsx from data_long/exoplanets.csv
(the NASA Exoplanet Archive table, downloaded by scripts/get_long_docs.py).

Real long spreadsheets with an open license are rare, so this one is MADE
from public data. It holds summaries, not a copy of the rows, so a question
about it has one right source:
  - "Discoveries by year": one row per year, one column per discovery method
  - "By method": count, first year, median radius / mass / distance
  - "Nearest 150 planets": the planets closest to the Sun, nearest first
  - "Busiest systems": host stars with 4 or more known planets

Usage:  python scripts/make_long_xlsx.py
"""

import csv
import statistics
from collections import Counter, defaultdict
from pathlib import Path

from openpyxl import Workbook

SOURCE = Path("data_long/exoplanets.csv")
TARGET = Path("data_long/exoplanet_summary.xlsx")


def number(value):
    return float(value) if value not in ("", None) else None


def median(values):
    values = [v for v in values if v is not None]
    return round(statistics.median(values), 2) if values else None


def main():
    rows = list(csv.DictReader(SOURCE.open(encoding="utf-8")))
    methods = sorted({r["discoverymethod"] for r in rows})
    book = Workbook()

    sheet = book.active
    sheet.title = "Discoveries by year"
    counts = Counter((int(r["disc_year"]), r["discoverymethod"]) for r in rows)
    sheet.append(["Year", *methods, "Total"])
    for year in sorted({y for y, _ in counts}):
        per_method = [counts[(year, m)] for m in methods]
        sheet.append([year, *per_method, sum(per_method)])

    sheet = book.create_sheet("By method")
    sheet.append(["Discovery method", "Planets", "First year", "Median radius (Earth radii)",
                  "Median mass (Earth masses)", "Median distance (parsecs)"])
    groups = defaultdict(list)
    for r in rows:
        groups[r["discoverymethod"]].append(r)
    for method in sorted(groups, key=lambda m: -len(groups[m])):
        g = groups[method]
        sheet.append([method, len(g), min(int(r["disc_year"]) for r in g),
                      median(number(r["pl_rade"]) for r in g), median(number(r["pl_bmasse"]) for r in g),
                      median(number(r["sy_dist"]) for r in g)])

    sheet = book.create_sheet("Nearest 150 planets")
    sheet.append(["Planet", "Host star", "Distance (parsecs)", "Discovery method", "Year",
                  "Orbital period (days)"])
    near = sorted((r for r in rows if number(r["sy_dist"]) is not None), key=lambda r: (number(r["sy_dist"]), r["pl_name"]))
    for r in near[:150]:
        period = number(r["pl_orbper"])
        sheet.append([r["pl_name"], r["hostname"], round(number(r["sy_dist"]), 3), r["discoverymethod"],
                      int(r["disc_year"]), round(period, 3) if period is not None else None])

    sheet = book.create_sheet("Busiest systems")
    sheet.append(["Host star", "Known planets", "Distance (parsecs)", "First discovery", "Last discovery"])
    hosts = defaultdict(list)
    for r in rows:
        hosts[r["hostname"]].append(r)
    for host in sorted(hosts, key=lambda h: (-len(hosts[h]), h)):
        g = hosts[host]
        if len(g) < 4:
            break
        distance = number(g[0]["sy_dist"])
        sheet.append([host, len(g), round(distance, 3) if distance is not None else None,
                      min(int(r["disc_year"]) for r in g), max(int(r["disc_year"]) for r in g)])

    book.save(TARGET)
    print(f"Saved {TARGET}: " + ", ".join(f"{s.title} ({s.max_row - 1} rows)" for s in book.worksheets))


if __name__ == "__main__":
    main()
