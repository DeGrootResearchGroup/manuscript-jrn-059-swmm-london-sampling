"""Noise components of 24 h composites from the authors' monitoring program (ODM data in
data/odm/), for the noise sigmas in config/params.yaml (sigma_ln_plant, sigma_ln_upstream). The two
samples per date are biological replicates of the same composite; each sample has qPCR triplicates.

Model, natural log of a positive qPCR value for day d, biological replicate b, qPCR replicate q:
    y_dbq = mu(t_d) + e_d + e_db + e_dbq
with mu a smooth trend (leave-one-out running median: the median of the WINDOW - 1 sampling dates
around each date, excluding the date itself; by count, since VICT is sampled about twice a week
and GRWY about three times), e_d the
day-to-day deviation of the composite from the trend (shedding, flow and in-sewer variation), e_db
the biological-replicate (concentration/extraction) error and e_dbq the qPCR error. Moment
estimates:
    s_q^2  = pooled variance of the triplicates within a sample,
    s_b^2  = var(rep-mean difference)/2 - s_q^2/n_q,
    s_d^2  = robust var(daily mean - trend) / (1 + C_LOO) - s_b^2/n_b - s_q^2/(n_b n_q)   (lag-1 differences
             of the daily means, between dates <= 4 days apart, as a check without a trend; they
             include up to 4 days of real drift).
The trend excludes the date itself. A centred median that includes it returns the date's own
value about a fifth of the time, which shrinks the robust s_d to about 0.73 of the true value for
independent errors (see also scenarios/noise_scaling.py). With the date
left out, the residual also carries the noise of the median of its four neighbours, which adds
C_LOO = 0.298 of the variance for Gaussian errors (by simulation), so the residual variance is
divided by 1 + C_LOO. Only dates with all four neighbours are used.
Each variance is estimated two ways: "robust" (median/MAD based; the median of a triplicate's
variance is ln 2 times sigma^2 for normal errors) and "classical" (means of squares). The data
are heavy-tailed, so classical > robust; robust describes typical samples, classical includes
the outliers.
The composite sigma for design is then sqrt(s_d^2 + s_b^2 + s_q^2/3) for one replicate with
triplicate qPCR, or sqrt(s_d^2 + (s_b^2 + s_q^2/3)/2) for the mean of two replicates.

Non-detects: samples with any non-detect replicate are dropped (positives only), which biases
the estimates at low concentration; the 'high' rows use only days above HIGH x the median.

Reads: data/odm/odm_measurements.csv, the extract of the monitoring workbook (scenarios/odm_extract.py).
Writes: scenarios/odm/noise_components.csv (one row per site, target, method, and subset), used by
fig_noise.pdf and the measurement-noise values of the paper.
Run: python scenarios/odm_noise.py (under a minute). load, load_flows, loo_trend, and components are also
imported by the other odm_*.py scripts.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scenarios.odm_extract import FLOWS, MEASUREMENTS  # noqa: E402

OUT = ROOT / "scenarios" / "odm"
WINDOW = 5  # sampling dates
C_LOO = 0.298  # var(median of WINDOW - 1 iid normals) / sigma^2, by simulation
MAX_LAG_DAYS = 4  # the check without a trend pairs dates at most this many days apart


def loo_trend(day: pd.Series) -> pd.Series:
    """Median of the WINDOW - 1 sampling dates around each date, excluding the date itself; NaN
    unless all WINDOW - 1 neighbours exist."""
    h = WINDOW // 2
    v = day.to_numpy()
    out = np.full(len(v), np.nan)
    for i in range(h, len(v) - h):
        nb = np.r_[v[i - h:i], v[i + 1:i + h + 1]]
        if np.isfinite(nb).all():
            out[i] = np.median(nb)
    return pd.Series(out, index=day.index)


HIGH = 1.0  # 'high' subset: days with daily mean above HIGH x the site's median


def _date(v):
    try:
        return pd.to_datetime(float(v), unit="D", origin="1899-12-30")
    except (TypeError, ValueError):
        return pd.to_datetime(v, errors="coerce")


def load() -> pd.DataFrame:
    """The 24 h composites in gene copies per litre (data/odm/odm_measurements.csv), with nd marking a
    non-detect or a value that is not positive."""
    w = pd.read_csv(MEASUREMENTS, dtype={"siteID": str, "assayMethodID": str, "type": str, "qualityFlag": str},
                    keep_default_na=False, na_values={"value": [""], "qualityFlag": [""]}, parse_dates=["date"])
    w["date"] = w["date"].astype("datetime64[ns]")
    w["value"] = pd.to_numeric(w["value"], errors="coerce")
    w["nd"] = w["qualityFlag"].eq("ND") | ~(w["value"] > 0)
    return w


def load_flows() -> pd.DataFrame:
    """The daily flow recorded with the samples (data/odm/odm_flows.csv): siteID, date, value (m3/d), one row
    per record as in the workbook."""
    f = pd.read_csv(FLOWS, dtype={"siteID": str}, parse_dates=["date"])
    f["date"] = f["date"].astype("datetime64[ns]")
    f["value"] = pd.to_numeric(f["value"], errors="coerce")
    return f


def _var(x, robust: bool) -> float:
    x = pd.Series(x).dropna()
    if robust:
        return float((1.4826 * np.median(np.abs(x - np.median(x)))) ** 2)
    return float(x.var(ddof=1))


def components(w: pd.DataFrame, site: str, target: str, normalize: bool = False) -> list[dict]:
    d = w[(w["siteID"] == site) & (w["type"] == target)]
    bad = d.groupby("sampleID")["nd"].transform("any")
    d = d[~bad].copy()
    d["y"] = np.log(d["value"])
    if normalize:  # divide by the same sample's PMMoV (mean of its log triplicates)
        p = w[(w["siteID"] == site) & (w["type"] == "nPMMoV") & ~w["nd"]]
        pm = p.groupby("sampleID")["value"].apply(lambda v: np.log(v).mean())
        d["y"] = d["y"] - d["sampleID"].map(pm)
        d = d.dropna(subset=["y"])
    trip_var = d.groupby("sampleID")["y"].var(ddof=1).dropna()
    n_q = float(d.groupby("sampleID")["y"].size().median())
    rep = d.groupby(["date", "sampleID"])["y"].mean().reset_index()
    pairs = rep.groupby("date").filter(lambda g: len(g) == 2)
    diff = pairs.groupby("date")["y"].agg(lambda v: v.iloc[0] - v.iloc[1])
    day = rep.groupby("date")["y"].mean().sort_index()
    n_b = float(rep.groupby("date").size().median())
    trend = loo_trend(day)
    high = day > np.log(HIGH) + day.median()
    out = []
    for method in ("robust", "classical"):
        rb = method == "robust"
        s_q2 = float(trip_var.median() / np.log(2)) if rb else float(trip_var.mean())
        s_b2 = max(_var(diff, rb) / 2 - s_q2 / n_q, 0.0)
        meas = s_b2 / n_b + s_q2 / (n_b * n_q)
        for label, keep in (("all", day.index), ("high", day.index[high])):
            r = (day - trend).loc[keep].dropna()
            s_d2 = max(_var(r, rb) / (1 + C_LOO) - meas, 0.0)
            # Check without a trend: differences of the daily means of dates at most MAX_LAG_DAYS apart
            # (they include up to that much real drift, so a mild upper bound).
            dd = day.loc[keep]
            lag = dd.diff()[dd.index.to_series().diff().dt.days.le(MAX_LAG_DAYS)]
            s_d2_lag = max(_var(lag, rb) / 2 - meas, 0.0) if len(lag) > 10 else np.nan
            out.append(dict(site=site, target=target + ("/PMMoV" if normalize else ""), method=method,
                            subset=label, days=int(r.notna().sum()), pairs=len(diff),
                            sd_qpcr=np.sqrt(s_q2), sd_biorep=np.sqrt(s_b2), sd_day=np.sqrt(s_d2),
                            sd_day_lag=np.sqrt(s_d2_lag) if np.isfinite(s_d2_lag) else np.nan,
                            sigma_one_rep=np.sqrt(s_d2 + s_b2 + s_q2 / 3),
                            sigma_mean_two_reps=np.sqrt(s_d2 + (s_b2 + s_q2 / 3) / 2)))
    return out


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    w = load()
    rows = []
    for site in ("GRWY", "VICT"):
        for target in ("covN1", "covN2", "nPMMoV"):
            rows += components(w, site, target)
        for target in ("covN1", "covN2"):
            rows += components(w, site, target, normalize=True)
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "noise_components.csv", index=False, float_format="%.3f")
    print(table.to_string(index=False, float_format=lambda x: f"{x:.2f}"))


if __name__ == "__main__":
    main()
