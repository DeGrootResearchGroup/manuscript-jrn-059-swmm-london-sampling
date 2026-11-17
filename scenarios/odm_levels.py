"""Observed N1 composite levels against the laboratory's sample limits, for the analysis of detection limits.

For each sampling date at the Greenway plant (GRWY) and the Victoria Hospital sewershed (VICT), after the
extraction-method switch (the start of the post-switch era of scenarios/odm_batch_time.eras,
3 April 2023), the composite value is the mean of its quantified N1 wells (all wells of
both replicates); a date whose wells are all non-detects is a non-detect. Each date is classed against
params.yaml detection (sLOD, sLOQ from the ODM AssayMethod sheet). Quantiles are of the date values.

Reads: data/odm/OntarioDataTemplate_ODM1.xlsx (not distributed; see data/odm/README.md) and
config/params.yaml (detection).
Writes: scenarios/odm/n1_levels.csv (one row per site), used by fig_si_limits.pdf and the values of the
Supplementary Section on detection limits.
Run: python scenarios/odm_levels.py (under a minute).
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import scenarios.greenway_design as gd  # noqa: E402
from scenarios.odm_batch_time import eras  # noqa: E402
from scenarios.odm_noise import load  # noqa: E402


def main() -> None:
    det = gd.PARAMS["detection"]
    w = load()
    switch = eras(w)["post-switch"][0]
    w = w[(w.type == "covN1") & w.siteID.isin(["GRWY", "VICT"]) & (w.date >= switch)]
    rows = []
    for site, x in w.groupby("siteID"):
        q = x[~x.nd].groupby("date").value.mean()
        dates = x.date.unique()
        v = pd.Series(np.nan, index=pd.Index(sorted(dates))).fillna(q)
        nd = v.isna()
        vq = v.dropna()
        rows.append(dict(site=site, dates=len(v), share_nd=nd.mean(),
                         share_dnq=((vq >= det["slod_gc_L"]) & (vq < det["sloq_gc_L"])).sum() / len(v),
                         share_below_lod_reported=(vq < det["slod_gc_L"]).sum() / len(v),
                         share_quantified=(vq >= det["sloq_gc_L"]).sum() / len(v),
                         **{f"q{int(p * 100):02d}": vq.quantile(p) for p in (0.05, 0.10, 0.25, 0.5, 0.75, 0.9)}))
    d = pd.DataFrame(rows)
    d.to_csv(ROOT / "scenarios" / "odm" / "n1_levels.csv", index=False, float_format="%.4g")
    print(d.to_string(index=False))


if __name__ == "__main__":
    main()
