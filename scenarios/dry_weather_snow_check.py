"""How much the calibration targets depend on the treatment of missing snow records.

The dry-day rule (scenarios/dry_weather_flow.py, hydraulics/plant_flows.py) excludes days with snow on
the ground, but LONDON CS has no snow-on-ground value on many days, and a missing value counts as no
snow. Days from November to April with no snow record may therefore include snowmelt. This check
recomputes both calibration targets without those days:
- the reference dry-weather flow, the median flow on the dry sampling days (DRY_RULE of scenarios/common.py), and
- the plant's minimum rate over its daily mean, the median over the plant's dry days.
It then gives the infiltration G that each pair of targets implies through the calibration equation of
hydraulics/calibrate_loading.py (solve_totals), with the residual fraction a of the run analyzed and
the run's inflow over outflow, for comparison with the run-to-run noise of about 2 L/s.

Dropping those days also removes most winter and spring days, and the flow is seasonal, so a second
comparison holds the season fixed: within each month from November to April, the dry days with no
snow record against those whose record shows no snow.

Outputs: scenarios/odm/dry_weather_snow_check.csv (one row per treatment: days, the two targets, and
the implied G and N in L/s) and dry_weather_snow_check_months.csv (by winter month and record status,
the number of dry sampling days and their median flow, and the plant's dry days and their median
minimum over mean).
Reads: data/weather/, scenarios/odm/dry_weather_days.csv, data/plant/greenway_daily_mps.csv,
hydraulics/greenway/run_summary.json, calibration.json, and node_loading.csv.

Run: python scenarios/dry_weather_snow_check.py   (a few seconds)
"""

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scenarios.common import DRY_RULE  # noqa: E402
from scenarios.dry_weather_flow import load_weather  # noqa: E402
from hydraulics.build_greenway import calibrated_totals  # noqa: E402
from hydraulics.calibrate_loading import solve_totals  # noqa: E402

WINTER = (11, 12, 1, 2, 3, 4)


def main() -> None:
    w = load_weather()
    snow_missing = w["snow_cm"].isna()
    days = pd.read_csv(ROOT / "scenarios" / "odm" / "dry_weather_days.csv", index_col=0, parse_dates=True)
    plant = pd.read_csv(ROOT / "data" / "plant" / "greenway_daily_mps.csv", index_col=0, parse_dates=True)
    rs = json.loads((ROOT / "hydraulics" / "greenway" / "run_summary.json").read_text())
    G0, N0 = calibrated_totals()
    R = pd.read_csv(ROOT / "hydraulics" / "greenway" / "node_loading.csv")["sanitary_L_s"].sum()
    q_mean = rs["day3_mean_1e3m3d"] * 1000 / 86.4
    a = (rs["day3_min_over_mean"] * q_mean - G0) / (q_mean - G0)
    ratio = (G0 + R + N0) / q_mean

    def winter_unknown(idx):
        return pd.Series(idx.month.isin(WINTER), index=idx) & snow_missing.reindex(idx).fillna(True)

    rows = []
    for name, drop in (("missing snow record counts as no snow (as used)", False),
                       ("winter days with no snow record excluded", True)):
        d = days[days[DRY_RULE]]
        p = plant[plant["dry"].astype(bool)]
        if drop:
            d = d[~winter_unknown(d.index)]
            p = p[~winter_unknown(p.index)]
        Q = d["flow_1e3m3d"].median() * 1000 / 86.4
        m = p["min_over_total"].median()
        G, N = solve_totals(Q, m, a, R, ratio)
        rows.append(dict(treatment=name, sampling_days=len(d), flow_1e3m3d=d["flow_1e3m3d"].median(),
                         plant_days=len(p), min_over_mean=m, implied_G_L_s=G, implied_N_L_s=N))
    out = pd.DataFrame(rows)
    out.to_csv(ROOT / "scenarios" / "odm" / "dry_weather_snow_check.csv", index=False, float_format="%.4f")
    print(out.to_string(index=False))

    status = lambda idx: snow_missing.reindex(idx).fillna(True).map({True: "no record", False: "recorded no snow"})  # noqa: E731
    d = days[days[DRY_RULE]]
    d = d[d.index.month.isin(WINTER)]
    p = plant[plant["dry"].astype(bool)]
    p = p[p.index.month.isin(WINTER)]
    a_ = d.groupby([d.index.month.rename("month"), status(d.index).values])["flow_1e3m3d"].agg(sampling_days="count", flow_1e3m3d="median")
    b_ = p.groupby([p.index.month.rename("month"), status(p.index).values])["min_over_total"].agg(plant_days="count", min_over_mean="median")
    m = a_.join(b_, how="outer").rename_axis(["month", "snow_record"]).reset_index()
    m.to_csv(ROOT / "scenarios" / "odm" / "dry_weather_snow_check_months.csv", index=False, float_format="%.4f")
    print(m.to_string(index=False))


if __name__ == "__main__":
    main()
