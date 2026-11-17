"""Join the two published 2021 area-deprivation indices to the Greenway DAs and zones; reads
da_zone_population.csv from equity_explore.py. ON-Marg material resources (onm_material in
zone_indices.csv) is the main equity axis of the design scripts in scenarios/equity/.

- ON-Marg 2021 (Public Health Ontario / St. Michael's Hospital), sheet DA_2021 of
  indices/on_marg_2021/index-on-marg.xlsx: four factor scores and Ontario-wide DA quintiles.
- CIMD 2021 (Statistics Canada 45-20-0001), Ontario file
  indices/cimd_2021/unz/on_scores_quintiles_EN.csv: four factor scores and Ontario-wide quintiles.

Zone score = population-weighted mean of DA scores (the ON-Marg user guide's method for larger
areas); also the share of each zone's people living in Ontario quintile 5 (most marginalized).

Reads: scenarios/equity/da_zone_population.csv, the two index files above (not distributed; see
data/README.md), and scenarios/greenway/zone_sd.csv and sensitivities.npz (for the printed summary).
Writes (scenarios/equity/): zone_indices.csv and zone_spread_indices.csv, both read by
paper/make_paper_values.py (zone_indices.csv also by fig_equity.pdf and the design scripts of
scenarios/equity/), and a printed summary.
Run: python scenarios/equity/equity_indices.py (a few seconds), after equity_explore.py.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scenarios.common import OWN_SHARE  # noqa: E402

COMPOSITE = yaml.safe_load((ROOT / "config" / "params.yaml").read_text())["design"]["composite"]  # 24 h composite type
OUT = ROOT / "scenarios" / "equity"
IDX = OUT / "indices"

ONMARG = {"households_dwellings_DA21": "onm_households", "material_resources_DA21": "onm_material",
          "age_labourforce_DA21": "onm_age_labour", "racialized_NC_pop_DA21": "onm_racialized"}
CIMD = {"Residential instability Scores": "cimd_resid_instab",
        "Economic dependency Scores": "cimd_econ_dep",
        "Ethno-cultural composition Scores": "cimd_ethnocult",
        "Situational vulnerability Scores": "cimd_situational"}


def load_indices() -> tuple[pd.DataFrame, pd.DataFrame]:
    """DA scores and quintiles, indexed by DA id as a string."""
    om = pd.read_excel(IDX / "on_marg_2021" / "index-on-marg.xlsx", sheet_name="DA_2021")
    om["DAUID"] = om["DAUID"].astype(str)
    om = om.set_index("DAUID")
    cm = pd.read_csv(IDX / "cimd_2021" / "unz" / "on_scores_quintiles_EN.csv", encoding="latin-1")
    cm["Dissemination Area (DA)"] = cm["Dissemination Area (DA)"].astype(str)
    cm = cm.set_index("Dissemination Area (DA)")
    scores = om[list(ONMARG)].rename(columns=ONMARG).join(cm[list(CIMD)].rename(columns=CIMD), how="outer")
    quint = pd.concat([om[[c.replace("_DA21", "_q_DA21") for c in ONMARG]].set_axis(list(ONMARG.values()), axis=1),
                       cm[[c.replace("Scores", "Quintiles") for c in CIMD]].set_axis(list(CIMD.values()), axis=1)],
                      axis=1)
    return scores.apply(pd.to_numeric, errors="coerce"), quint.apply(pd.to_numeric, errors="coerce")


def main() -> None:
    t = pd.read_csv(OUT / "da_zone_population.csv", index_col=0)
    t.index = t.index.astype(str)
    # The trunk zones; "rest" (the pipes between the arriving sewers and the plant) holds no people.
    zcols = [c for c in t.columns if c != "da_pop" and t[c].sum() > 0]
    scores, quint = load_indices()
    s, q = scores.reindex(t.index), quint.reindex(t.index)
    people = t[zcols].sum(axis=1)
    print(f"Greenway DAs: {len(t)}; people without a score: "
          + ", ".join(f"{c} {people[s[c].isna()].sum():,.0f}" for c in s.columns))

    rows, spread = {}, []
    for z in zcols:
        w = t[z]
        row = {}
        for c in s.columns:
            ok = s[c].notna() & (w > 0)
            row[c] = np.average(s.loc[ok, c], weights=w[ok])
            row[f"{c}_q5"] = w[ok & (q[c] == 5)].sum() / w[ok].sum()
        rows[z] = row
    zi = pd.DataFrame(rows).T
    zi.to_csv(OUT / "zone_indices.csv", float_format="%.4f")
    print("\nZone scores (population-weighted mean of DA scores; higher = more marginalized):")
    print(zi[list(s.columns)].round(2).to_string())
    print("\nShare of each zone's people in Ontario quintile 5 (most marginalized):")
    print(zi[[f"{c}_q5" for c in s.columns]].round(2).to_string())

    for c in s.columns:
        within = []
        for z in zcols:
            ok = s[c].notna() & (t[z] > 0)
            m = np.average(s.loc[ok, c], weights=t.loc[ok, z])
            within.append(np.sqrt(np.average((s.loc[ok, c] - m) ** 2, weights=t.loc[ok, z])))
        spread.append({"index": c, "between_zone_sd": zi[c].std(ddof=0),
                       "median_within_zone_sd": np.median(within)})
    sp = pd.DataFrame(spread).set_index("index")
    sp.to_csv(OUT / "zone_spread_indices.csv", float_format="%.4f")
    print("\nBetween-zone vs median within-zone SD of DA scores:")
    print(sp.round(2).to_string())

    sd = pd.read_csv(ROOT / "scenarios" / "greenway" / "zone_sd.csv", index_col="zone").iloc[:, -1]
    print(f"\nSpearman, zone SD ({sd.name}) vs zone score (n = {len(sd)}):")
    for c in s.columns:
        r = spearmanr(sd, zi.loc[sd.index, c])
        print(f"  {c}: rho {r.statistic:+.2f}, p {r.pvalue:.3f}")
    g = np.load(ROOT / "scenarios" / "greenway" / "sensitivities.npz")
    W = pd.DataFrame(g[f"W_{COMPOSITE}"], index=g["sites"], columns=g["zones"]).dropna()
    own = [z for z in sd.index if (W[z] > OWN_SHARE).any()]  # zones with a site of their own
    diff = [z for z in sd.index if z not in own]
    print("\nMean zone score, zones with their own site vs zones resolved by differencing:")
    for c in ["onm_material", "onm_households", "cimd_econ_dep", "cimd_situational"]:
        print(f"  {c}: {zi.loc[own, c].mean():+.2f} vs {zi.loc[diff, c].mean():+.2f}")


if __name__ == "__main__":
    main()
