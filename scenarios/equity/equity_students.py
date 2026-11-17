"""Student-dominated DAs in the Greenway catchment, flagged but not excluded.

Students can score as marginalized on census measures (low income, renting, living alone, and
moving often) for reasons that are temporary and are not the deprivation ON-Marg is meant to
capture. These DAs are flagged in the paper rather than excluded: excluding them
would change little, and keeping them avoids an arbitrary rule. A DA is flagged when at least
THRESHOLD of its residents are aged 15-24 (2021 Census, CensusMapper vectors v_CA21_71 and v_CA21_89 over v_CA21_8). Only DAs that put
people on Greenway pipes are counted (da_zone_population.csv from equity_explore.py).

Reads: the CensusMapper API (key from scenarios.common.census_api_key; responses cached in
scenarios/equity/cache/), scenarios/equity/da_zone_population.csv, and the ON-Marg file
scenarios/equity/indices/on_marg_2021/index-on-marg.xlsx (not distributed; see data/README.md).
Writes: scenarios/equity/students.csv (per Greenway DA: share aged 15-24, flag, people in the
catchment, main zone, and ON-Marg material resources score; read by paper/make_paper_values.py for the
equity section of the Supplementary Information) and a printed summary.
Run: python scenarios/equity/equity_students.py (under a minute), after equity_explore.py.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pycancensus as pc

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scenarios" / "equity"))
from equity_zoning import da_values  # noqa: E402
from scenarios.common import census_api_key  # noqa: E402

EQ = ROOT / "scenarios" / "equity"
THRESHOLD = 0.35


def main() -> None:
    pc.set_cache_path(str(EQ / "cache"))
    d = pc.get_census(dataset="CA21", regions={"CD": ["3539"]}, vectors=["v_CA21_8", "v_CA21_71", "v_CA21_89"],
                      level="DA", api_key=census_api_key(), quiet=True)
    d = d.rename(columns={c: c.split(":")[0] for c in d.columns}).rename(columns={"GeoUID": "id"})
    d["id"] = d["id"].astype(str)
    d = d.set_index("id")
    young = (d["v_CA21_71"] + d["v_CA21_89"]) / d["v_CA21_8"].replace(0, np.nan)
    dz = pd.read_csv(EQ / "da_zone_population.csv", index_col="da")
    dz.index = dz.index.astype(str)
    zc = [c for c in dz.columns if c.startswith("Z") or c == "rest"]
    people = dz[zc].sum(axis=1)
    g = pd.DataFrame({"share_15_24": young.reindex(people.index), "people": people,
                      "zone": dz[zc].idxmax(axis=1), "onm_material": da_values("onm_material").reindex(people.index)})
    g = g[g.people > 0]
    g["student"] = g.share_15_24 >= THRESHOLD
    g.to_csv(EQ / "students.csv", float_format="%.4f")
    s = g[g.student]
    w = lambda x: np.average(x.onm_material.dropna(), weights=x.loc[x.onm_material.notna(), "people"])
    print(f"Greenway DAs: {len(g)}; median share aged 15-24 {g.share_15_24.median():.3f}")
    print(f"flagged (>= {THRESHOLD:.0%}): {len(s)} DAs, {s.people.sum():,.0f} people in the catchment")
    print("by zone:", (s.groupby("zone").people.sum() / g.groupby("zone").people.sum()).dropna().round(3).to_dict())
    print(f"ON-Marg material, population-weighted: flagged {w(s):.3f}, others {w(g[~g.student]):.3f}")


if __name__ == "__main__":
    main()
