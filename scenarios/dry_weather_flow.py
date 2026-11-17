"""Dry-weather flow at Greenway from the monitoring data and daily rainfall.

Flow: daily mean Greenway flow on the sampling days, from the ODM template
data/odm/OntarioDataTemplate_ODM1.xlsx (not distributed; sheet 8 - SiteMeasure, site GRWY, type wwFlow,
588 days, January 2020 to June 2024).
Rainfall and snow: Environment and Climate Change Canada daily data for LONDON CS (station 10999, climate
ID 6144478, at the airport), data/weather/londoncs_daily_YYYY.csv. LONDON A and LONDON INT'L
AIRPORT report no precipitation for these years. Days with no precipitation value are unknown,
so a window that holds one never counts as dry.

A sampling day is dry under a rule if the precipitation on that day and on each of the days before it
in the rule's window is within the rule's threshold, and there is no snow on the ground on the sampling
day, which excludes snowmelt (a day with no snow-on-ground value counts as having no snow). The rules
compared (RULES):
- iwem_14d_0.25mm: at most 0.25 mm on each of 14 days. It stands in for the IWEM (1993) definition, as
  quoted by Butler et al. (2025, Sec. 9.3.2), of seven days without rain after seven days with no more
  than 0.25 mm on any day, with a day of at most 0.25 mm taken as a day without rain;
- 7d_0.25mm: at most 0.25 mm on each of 7 days;
- 4d_1mm: less than 1 mm on each of 4 days (the rule used, DRY_RULE of scenarios/common.py);
- 2d_1mm: less than 1 mm on each of 2 days.

Outputs: scenarios/odm/dry_weather_days.csv (each sampling day, its flow, precipitation and the
rule flags) and scenarios/odm/dry_weather_summary.csv (count, median and quartiles by rule, all
seasons and by month).

Run: python scenarios/dry_weather_flow.py   (a few seconds)
"""

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scenarios.common import DRY_RULE  # noqa: E402
from scenarios.read_xlsx import read_xlsx  # noqa: E402

OUT = ROOT / "scenarios" / "odm"
RULES = {  # name: (window in days including the sampling day, threshold in mm, strict "<=" or "<")
    "iwem_14d_0.25mm": (14, 0.25, "<="),
    "7d_0.25mm": (7, 0.25, "<="),
    "4d_1mm": (4, 1.0, "<"),
    "2d_1mm": (2, 1.0, "<"),
}


def load_flow() -> pd.Series:
    t = read_xlsx(ROOT / "data" / "odm" / "OntarioDataTemplate_ODM1.xlsx", sheets=["8 - SiteMeasure"])["8 - SiteMeasure"]
    g = t[(t.siteID == "GRWY") & (t.type == "wwFlow")].copy()
    g["date"] = (pd.to_datetime("1899-12-30") + pd.to_timedelta(g.dateTime.astype(float), unit="D")).dt.normalize()
    # One flow per day; the two samples of a day carry the same value.
    return (g.drop_duplicates("date").set_index("date")["value"].astype(float) / 1000).rename("flow_1e3m3d")


def load_weather() -> pd.DataFrame:
    w = pd.concat([pd.read_csv(f, encoding="utf-8-sig") for f in sorted((ROOT / "data" / "weather").glob("londoncs_daily_*.csv"))])
    w["date"] = pd.to_datetime(w["Date/Time"])
    return w.set_index("date")[["Total Precip (mm)", "Snow on Grnd (cm)"]].rename(
        columns={"Total Precip (mm)": "precip_mm", "Snow on Grnd (cm)": "snow_cm"})


def main() -> None:
    q = load_flow()
    w = load_weather()
    days = pd.DataFrame({"flow_1e3m3d": q})
    days["precip_mm"] = w["precip_mm"].reindex(q.index)
    days["snow_on_ground"] = w["snow_cm"].reindex(q.index).fillna(0) > 0
    for name, (n, thr, op) in RULES.items():
        wmax = w["precip_mm"].rolling(n, min_periods=n).max()  # NaN if any day in the window is missing
        dry = (wmax <= thr) if op == "<=" else (wmax < thr)
        days[name] = dry.reindex(q.index).fillna(False).astype(bool) & ~days["snow_on_ground"]
    days.to_csv(OUT / "dry_weather_days.csv", float_format="%.3f")

    rows = []
    for name in RULES:
        d = days.loc[days[name], "flow_1e3m3d"]
        rows.append({"rule": name, "season": "all", "days": len(d), "median": d.median(),
                     "q25": d.quantile(0.25), "q75": d.quantile(0.75)})
        for m, dm in d.groupby(d.index.month):
            rows.append({"rule": name, "season": f"month {m:02d}", "days": len(dm), "median": dm.median(),
                         "q25": dm.quantile(0.25), "q75": dm.quantile(0.75)})
    s = pd.DataFrame(rows)
    s.to_csv(OUT / "dry_weather_summary.csv", index=False, float_format="%.2f")
    print(s[s.season == "all"].to_string(index=False, float_format=lambda x: f"{x:.1f}"))
    d = s[(s.rule == DRY_RULE) & (s.season != "all")]
    print(f"\n{DRY_RULE} by month:\n" + d.to_string(index=False, float_format=lambda x: f"{x:.1f}"))


if __name__ == "__main__":
    main()
