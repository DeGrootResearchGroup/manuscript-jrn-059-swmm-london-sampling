"""Summarize a Greenway SWMM run into hydraulics/greenway/run_summary.json, so the figures and the
paper can quote it without the 1.3 GB binary output.

Day-3 outflow at WT6011 (the dummy conduit to the outfall), its diurnal max/min ratios, the
agreement of days 2 and 3 (the largest difference at the same time of day, and the difference of the
daily means, both over the day-3 mean, against hydraulics.day_agreement_tol of params.yaml), the
routing continuity and flooding from the report, and the plant's dry-day flow and diurnal range
from the July 2024 plant summary (1-9 July, data/plant/greenway_daily_2024-07.csv), the only
source of daily maximum and minimum rates. The plant's dry-weather reference flow is the all-season median of the dry sampling days from scenarios/dry_weather_flow.py,
and the paper takes it from there.

Run: python hydraulics/run_summary.py RUN_DIR   (with greenway.out/.rpt)
"""

import json
import re
import sys
from pathlib import Path

import numpy as np
import yaml
import pandas as pd
from pyswmm import Output
from swmm.toolkit.shared_enum import LinkAttribute

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "hydraulics" / "greenway" / "run_summary.json"


def main(run_dir: str) -> None:
    run = Path(run_dir)
    with Output(str(run / "greenway.out")) as o:
        s = o.link_series("WT6011_DUMMY", LinkAttribute.FLOW_RATE)  # L/s
    t = np.array(list(s.keys()))
    q = np.array(list(s.values()))
    day3 = q[t >= t[0] + (t[-1] - t[0]) / 2]
    day2 = q[t < t[0] + (t[-1] - t[0]) / 2]
    n = min(len(day2), len(day3))
    d2, d3 = day2[-n:], day3[:n]  # the reported period is days 2-3; align the two days by time of day
    tol = yaml.safe_load((ROOT / "config" / "params.yaml").read_text())["hydraulics"]["day_agreement_tol"]
    # Day-3 outlet flow by time of day, for the paper's hydraulics figure.
    t3 = t[t >= t[0] + (t[-1] - t[0]) / 2]
    hours = np.array([(x - t3[0]).total_seconds() / 3600 for x in t3])
    pd.DataFrame({"hour": hours, "flow_L_s": day3}).to_csv(OUT.parent / "outlet_flow_day3.csv", index=False,
                                                           float_format="%.4f")
    rpt = (run / "greenway.rpt").read_text()
    sec = rpt[rpt.index("Flow Routing Continuity"):]
    def val(label, col=1):
        m = re.search(re.escape(label) + r"\s*\.+\s+([-\d.]+)\s+([-\d.]+)", sec)
        return float(m.group(col + 1)) if m else None
    inflow = val("Dry Weather Inflow", 1) + val("External Inflow", 1)
    plant = pd.read_csv(ROOT / "data" / "plant" / "greenway_daily_2024-07.csv", parse_dates=["date"])
    dry = plant[(plant["date"] <= "2024-07-09") & (plant["dry_weather"] == 1)]
    summary = {
        "run_dir": run.name,  # the directory name only; the run directory is not kept
        "day3_mean_1e3m3d": float(day3.mean() * 86.4 / 1000),
        "day3_max_over_mean": float(day3.max() / day3.mean()),
        "day3_min_over_mean": float(day3.min() / day3.mean()),
        "day2_day3_max_diff_over_mean": float(np.abs(d3 - d2).max() / day3.mean()),
        "day2_day3_mean_diff_over_mean": float(abs(day3.mean() - day2.mean()) / day3.mean()),
        "day2_day3_minutes_over_tol": int((np.abs(d3 - d2) / day3.mean() > tol).sum()),
        "day2_day3_max_hourly_diff_over_mean": float(np.abs(d3[:n - n % 60].reshape(-1, 60).mean(1)
                                                            - d2[:n - n % 60].reshape(-1, 60).mean(1)).max() / day3.mean()),
        "day_agreement_tol": tol,
        "inflow_ML": inflow,
        "flooding_ML": val("Flooding Loss", 1),
        "flooding_pct_of_inflow": 100 * val("Flooding Loss", 1) / inflow,
        "continuity_error_pct": float(re.search(r"Continuity Error \(%\) \.+\s+([-\d.]+)", sec).group(1)),
        "plant_jul2024_dry_mean_1e3m3d": float(dry["flow_total_1e3m3d"].mean()),
        "plant_jul2024_dry_max_over_mean": float((dry["flow_max_rate_1e3m3d"] / dry["flow_total_1e3m3d"]).mean()),
        "plant_jul2024_dry_min_over_mean": float((dry["flow_min_rate_1e3m3d"] / dry["flow_total_1e3m3d"]).mean()),
    }
    summary["model_over_jul2024"] = summary["day3_mean_1e3m3d"] / summary["plant_jul2024_dry_mean_1e3m3d"]
    OUT.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main(sys.argv[1])
