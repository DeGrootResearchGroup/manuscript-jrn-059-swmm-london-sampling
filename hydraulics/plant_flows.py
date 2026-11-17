"""Greenway daily flows from the City's Monthly Plant Summary workbooks (data/plant/mps/, not distributed).

Each workbook has a GRWY sheet with one row per day: the day of the month, rainfall at the plant
(mm), and the plant flow as the maximum rate, minimum rate, WIB and daily total (10^3 m3/d). The
columns are found from the header row that holds MAX., MIN., WIB and TOTAL, and the day rows from
the integers 1..31 in the day column. The month and year come from the file name (MPS MMYY).
.xlsm workbooks are read with scenarios/read_xlsx.py and .xls workbooks with xlrd.

Dry days use the same rule as the monitoring data (DRY_RULE of scenarios/common.py, defined in
scenarios/dry_weather_flow.py): precipitation at LONDON CS below 1 mm on the day and on each of the 3 days
before, and no snow on the ground (data/weather/).

Days with no total are dropped. The daily maximum rate has spikes of more than twice the mean on
some dry days, probably meter or pumping artifacts, so the peaking ratios are summarized by medians and
quartiles.

Output: data/plant/greenway_daily_mps.csv (date, rain_mm at the plant, max, min, WIB, total,
max/total, min/total, dry), and a printed summary of the peaking ratios on dry days by month. The
workbooks are not distributed, so the output is included; this script documents how it was made.

Run: python hydraulics/plant_flows.py   (about a minute)
"""

import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scenarios.common import DRY_RULE  # noqa: E402
from scenarios.dry_weather_flow import RULES, load_weather  # noqa: E402
from scenarios.read_xlsx import read_xlsx  # noqa: E402

MPS = ROOT / "data" / "plant" / "mps"
OUT = ROOT / "data" / "plant" / "greenway_daily_mps.csv"


def grwy_sheet(path: Path) -> pd.DataFrame:
    if path.suffix == ".xls":
        import xlrd  # needed only for the older .xls workbooks
        sh = xlrd.open_workbook(str(path)).sheet_by_name("GRWY")
        return pd.DataFrame([sh.row_values(i) for i in range(sh.nrows)])
    return read_xlsx(path, sheets=["GRWY"])["GRWY"]


def num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def parse(path: Path) -> pd.DataFrame:
    m = re.search(r"(\d{2})(\d{2})", path.stem)
    month, year = int(m[1]), 2000 + int(m[2])
    g = grwy_sheet(path)
    cols = {}
    for i in range(min(40, len(g))):
        cells = {str(v).strip().upper(): j for j, v in enumerate(g.iloc[i, :15]) if v not in (None, "")}
        if {"MAX.", "MIN.", "WIB", "TOTAL"} <= set(cells):
            cols = {k: cells[k] for k in ("MAX.", "MIN.", "WIB", "TOTAL")}
            break
    if not cols:
        raise ValueError(f"{path.name}: no MAX./MIN./WIB/TOTAL header")
    rows, day_col = [], 1
    for i in range(len(g)):
        d = num(g.iloc[i, day_col])
        tot = num(g.iloc[i, cols["TOTAL"]])
        if d is None or d != int(d) or not 1 <= d <= 31 or tot is None or tot <= 0:
            continue
        # The row of column numbers under the header (1, 2, 3, ...) is not a day.
        if all(num(g.iloc[i, j]) == j for j in range(1, 10)):
            continue
        try:
            date = pd.Timestamp(year, month, int(d))
        except ValueError:
            continue
        rows.append({"date": date, "rain_mm": num(g.iloc[i, 2]) or 0.0, "max": num(g.iloc[i, cols["MAX."]]),
                     "min": num(g.iloc[i, cols["MIN."]]), "wib": num(g.iloc[i, cols["WIB"]]), "total": tot})
    if not rows:
        print(f"{path.name}: no daily totals")
        return pd.DataFrame(columns=["date", "rain_mm", "max", "min", "wib", "total"])
    df = pd.DataFrame(rows).drop_duplicates("date")
    return df[df["date"].dt.month == month]


def main() -> None:
    d = pd.concat([parse(p) for p in sorted(MPS.glob("MPS *.xls*"))]).sort_values("date").set_index("date")
    d.index = pd.to_datetime(d.index)
    d = d.astype(float)
    d["max_over_total"] = d["max"] / d["total"]
    d["min_over_total"] = d["min"] / d["total"]
    w = load_weather()
    n, thr, op = RULES[DRY_RULE]
    wmax = w["precip_mm"].rolling(n, min_periods=n).max()
    dry = (wmax <= thr) if op == "<=" else (wmax < thr)
    d["dry"] = dry.reindex(d.index).fillna(False).astype(bool) & ~(w["snow_cm"].reindex(d.index).fillna(0) > 0)
    d.to_csv(OUT, float_format="%.4f")
    print(f"{len(d)} days, {d.index.min().date()} to {d.index.max().date()}; dry ({DRY_RULE}): {d['dry'].sum()}")
    dd = d[d["dry"]]
    print(dd[["total", "max_over_total", "min_over_total"]].quantile([0.25, 0.5, 0.75]).round(3).to_string())
    print(dd.groupby(dd.index.month)[["total", "max_over_total", "min_over_total"]].median().round(2).to_string())


if __name__ == "__main__":
    main()
