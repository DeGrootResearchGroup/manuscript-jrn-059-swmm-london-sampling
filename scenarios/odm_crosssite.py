"""Cross-site checks on the authors' monitoring program (ODM data in data/odm/): (1) are
composite errors shared between sites, e.g. through lab batches? (2) how much does the Victoria
Hospital signal show in the Greenway influent?

Daily residuals are built exactly as in scenarios/odm_noise.py: ln of positive qPCR values
(samples with any non-detect dropped), averaged over triplicates and then over the biological
replicates of a date, minus the leave-one-out running median (the median of the four neighbouring
sampling dates, excluding the date itself).

(1) For each site pair and target, the correlation of the daily residuals on dates sampled at
both sites. GRWY-VICT pairs are split by whether the two composites were analyzed on the same
date (same lab batch). The other London plants (ADEL, OXFO, POTT, VXHL; same lab) are a
reference. PMMoV carries no epidemic signal, so shared PMMoV residuals point to lab batches or
to weather (dilution); GRWY daily flow residuals are used to tell those apart.

(2) On dates sampled at both sites, the hospital's share of the plant's N1 load is
w = (Q_h / Q_p) (C_h / C_p). C_h, C_p and Q_p (GRWY daily flow) are data; the hospital flow Q_h
is not known, so w is given for assumed values Q_H_ASSUMED (assumptions, not data). A hospital
excursion x (its ln residual) moves the plant by ln(1 + w (e^x - 1)). The regression slope of the
GRWY N1 residual on the VICT N1 residual is the empirical counterpart (about w for small x); its
upper confidence bound gives an upper bound on Q_h.

Random numbers: the bootstrap of each correlation draws from generator(STREAM_ODM, 1, ...) with the
indices of its site pair, target, and set of dates (scenarios/common.py).

Reads: data/odm/OntarioDataTemplate_ODM1.xlsx (not distributed; see data/odm/README.md).
Writes: scenarios/odm/crosssite_correlation.csv and hospital_dilution.csv, used by the values of the
paper on shared laboratory error and on the hospital signal at the plant.
Run: python -W ignore scenarios/odm_crosssite.py (under a minute).
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scenarios.common import STREAM_ODM, generator  # noqa: E402
from scenarios.odm_noise import _date, load, loo_trend  # noqa: E402
from scenarios.read_xlsx import read_xlsx  # noqa: E402

OUT = ROOT / "scenarios" / "odm"
LONDON = ["GRWY", "VICT", "ADEL", "OXFO", "POTT", "VXHL"]
Q_H_ASSUMED = [250.0, 500.0, 1000.0]  # m3/d; assumed values, as no hospital flow is measured
N_BOOT = 2000
TARGETS = ("covN1", "covN2", "nPMMoV")


def daily(w: pd.DataFrame, site: str, target: str) -> pd.DataFrame:
    """Daily mean ln concentration, its residual from the trend, and the analysis date."""
    d = w[(w["siteID"] == site) & (w["type"] == target)]
    d = d[~d.groupby("sampleID")["nd"].transform("any")].copy()
    d["y"] = np.log(d["value"])
    rep = d.groupby(["date", "sampleID"]).agg(y=("y", "mean"), adate=("adate", "first")).reset_index()
    day = rep.groupby("date").agg(y=("y", "mean"), adate=("adate", "first")).sort_index()
    day["resid"] = day["y"] - loo_trend(day["y"])  # leave-one-out trend, as in odm_noise.py
    return day


def corr_ci(x: np.ndarray, y: np.ndarray, *ids: int) -> tuple[float, float, float, float]:
    """Pearson r, Spearman rho, and the percentile bootstrap 95 % interval of rho (resampling dates);
    ids identify the case for its random generator."""
    r = stats.pearsonr(x, y)[0]
    rho = stats.spearmanr(x, y)[0]
    idx = generator(STREAM_ODM, *ids).integers(0, len(x), size=(N_BOOT, len(x)))
    boot = [stats.spearmanr(x[i], y[i])[0] for i in idx]
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return r, rho, lo, hi


def plant_flow() -> pd.Series:
    st = read_xlsx(ROOT / "data" / "odm" / "OntarioDataTemplate_ODM1.xlsx", sheets=["8 - SiteMeasure"])["8 - SiteMeasure"]
    st = st[(st["siteID"] == "GRWY") & (st["type"] == "wwFlow")].copy()
    st["date"] = st["dateTime"].map(_date).dt.normalize()
    return pd.to_numeric(st["value"], errors="coerce").groupby(st["date"]).mean()  # m3/d


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    w = load()
    w["adate"] = w["analysisDate"].map(_date).dt.normalize()
    D = {(s, t): daily(w, s, t) for s in LONDON for t in TARGETS}

    # (1) Cross-site residual correlation.
    rows = []
    pairs = [("GRWY", s) for s in LONDON[1:]] + [("VICT", "ADEL"), ("VICT", "VXHL")]
    for kp, (a, b) in enumerate(pairs):
        for kt, t in enumerate(TARGETS):
            j = D[(a, t)].join(D[(b, t)], lsuffix="_a", rsuffix="_b", how="inner").dropna(subset=["resid_a", "resid_b"])
            groups = {"all": j}
            if {a, b} == {"GRWY", "VICT"}:
                same = j["adate_a"] == j["adate_b"]
                groups |= {"same batch": j[same], "different batch": j[~same]}
            for kg, (label, g) in enumerate(groups.items()):
                if len(g) < 10:
                    rows.append(dict(site_a=a, site_b=b, target=t, dates=label, n=len(g)))
                    continue
                r, rho, lo, hi = corr_ci(g["resid_a"].to_numpy(), g["resid_b"].to_numpy(), 1, kp, kt, kg)
                rows.append(dict(site_a=a, site_b=b, target=t, dates=label, n=len(g), pearson=r, spearman=rho,
                                 spearman_lo=lo, spearman_hi=hi))
    # Weather check: GRWY flow residual vs PMMoV residuals.
    q = plant_flow()
    qd = pd.DataFrame({"lq": np.log(q)}).sort_index()
    qd["resid"] = qd["lq"] - qd["lq"].rolling(7, center=True, min_periods=3).median()
    for ks, s in enumerate(("GRWY", "VICT", "ADEL", "VXHL")):
        j = D[(s, "nPMMoV")][["resid"]].join(qd[["resid"]], rsuffix="_flow", how="inner").dropna()
        r, rho, lo, hi = corr_ci(j["resid"].to_numpy(), j["resid_flow"].to_numpy(), 2, ks)
        rows.append(dict(site_a=s, site_b="GRWY flow", target="nPMMoV", dates="all", n=len(j), pearson=r,
                         spearman=rho, spearman_lo=lo, spearman_hi=hi))
    corr = pd.DataFrame(rows)
    corr.to_csv(OUT / "crosssite_correlation.csv", index=False, float_format="%.3f")
    print(corr.to_string(index=False, float_format=lambda x: f"{x:.2f}"))

    # (2) Hospital dilution at the plant (N1).
    h, p = D[("VICT", "covN1")], D[("GRWY", "covN1")]
    j = h[["y", "resid"]].join(p[["y", "resid"]], lsuffix="_h", rsuffix="_p", how="inner").join(q.rename("Qp"), how="inner")
    j = j.dropna()
    j["ratio"] = np.exp(j["y_h"] - j["y_p"])  # C_h / C_p
    out = [dict(quantity="paired dates", value=len(j)),
               dict(quantity="C_h/C_p median", value=j["ratio"].median()),
               dict(quantity="C_h/C_p 10th pct", value=j["ratio"].quantile(0.1)),
               dict(quantity="C_h/C_p 90th pct", value=j["ratio"].quantile(0.9)),
               dict(quantity="Q_p median (m3/d)", value=j["Qp"].median()),
               dict(quantity="VICT residual 95th pct", value=j["resid_h"].quantile(0.95)),
               dict(quantity="VICT residual max", value=j["resid_h"].max())]
    for qh in Q_H_ASSUMED:
        wshare = qh / j["Qp"] * j["ratio"]
        x95, xmax = j["resid_h"].quantile(0.95), j["resid_h"].max()
        wm = wshare.median()
        out += [dict(quantity=f"w median, Q_h={qh:g} (ASSUMED)", value=wm),
                dict(quantity=f"w 90th pct, Q_h={qh:g} (ASSUMED)", value=wshare.quantile(0.9)),
                dict(quantity=f"plant shift for VICT 95th-pct excursion, Q_h={qh:g}", value=np.log1p(wm * np.expm1(x95))),
                dict(quantity=f"plant shift for VICT max excursion, Q_h={qh:g}", value=np.log1p(wm * np.expm1(xmax)))]
    res = stats.linregress(j["resid_h"], j["resid_p"])
    hi = res.slope + 1.96 * res.stderr
    out += [dict(quantity="slope GRWY resid on VICT resid", value=res.slope),
            dict(quantity="slope 95% upper", value=hi),
            dict(quantity="slope 95% lower", value=res.slope - 1.96 * res.stderr),
            dict(quantity="implied Q_h upper bound (m3/d) = slope_hi * Q_p / ratio (medians)",
                 value=max(hi, 0) * j["Qp"].median() / j["ratio"].median())]
    dil = pd.DataFrame(out)
    dil.to_csv(OUT / "hospital_dilution.csv", index=False, float_format="%.4g")
    print(dil.to_string(index=False))


if __name__ == "__main__":
    main()
