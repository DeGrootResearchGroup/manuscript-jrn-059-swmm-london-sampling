"""Is the shared lab-batch error between sites persistent or confined to a period? The monitoring
program had a period of PMMoV assay problems that was later resolved, so the question is whether
the shared error belongs to that period.

Daily residuals are those of scenarios/odm_crosssite.py (imported): ln of positive qPCR values
(samples with any non-detect dropped), averaged over triplicates and then over the biological
replicates of a date, minus the leave-one-out running median of scenarios/odm_noise.py (the
median of the four neighbouring sampling dates, excluding the date itself). N1/PMMoV uses the
per-sample normalization of scenarios/odm_noise.py (ln N1 minus the mean ln of the same sample's
positive PMMoV triplicates) before the same averaging and trend.

(1) Rolling windows of WINDOW_MONTHS calendar months, stepped one month: for GRWY against VICT
and the other London plants, Spearman's rho of the daily residuals on dates sampled at both
sites, split by same / different lab batch (analysisDate), with bootstrap CIs over dates.
(2) Over the same windows, each site's robust SD of the PMMoV daily residual and of the PMMoV
biological-replicate difference (/sqrt 2), the share of RNeasy extractions and the share of
measurements whose analysisDate equals the sample date.
(3) The period: the windows show the shared error and the PMMoV noise changing at the extraction
method change recorded in assayMethodID (RNeasy to PowerMicrobiome / PowerFecal Pro, spring
2023). Eras are taken from assayMethodID (eras()), not set by hand. Correlations and PMMoV SDs
for the whole record and per era; "post-switch" is the record with the RNeasy era excluded.
(4) analysisDate up to November 2022 was filled in afterwards with a default and cannot be
trusted (before 2023 it equals the sample date, so "same batch" there only means "same sample
date"), and the noise numbers come from the final period, when the assay method was fixed. PowerMicrobiome and PowerFecal Pro (its supplier-recommended substitute) count
as one method, so the noise components of odm_noise.components() are recomputed for the
post-switch period.

Random numbers: the bootstrap of each correlation draws from generator(STREAM_ODM, 3, ...) for a
rolling window (window length, start month, site pair, target, batch) and generator(STREAM_ODM, 4, ...)
for an era (era, site pair, target, batch) (scenarios/common.py).

Reads: data/odm/odm_measurements.csv, the extract of the monitoring workbook (scenarios/odm_extract.py).
Writes (scenarios/odm/): batch_time.csv and batch_time_sd.csv (rolling windows), batch_time_eras.csv and
batch_time_era_sd.csv (per era; used by the values of the paper on shared laboratory error),
noise_components_postswitch.csv (used by fig_noise.pdf and the measurement-noise values), and
batch_time.png (a diagnostic plot, not in the paper).
Run: python -W ignore scenarios/odm_batch_time.py (about a minute).
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scenarios.common import STREAM_ODM, generator  # noqa: E402
from scenarios.odm_crosssite import LONDON, daily  # noqa: E402
from scenarios.odm_noise import C_LOO, _date, components, load, loo_trend  # noqa: E402

OUT = ROOT / "scenarios" / "odm"
TARGETS = ("nPMMoV", "covN1", "covN1/PMMoV")
WINDOW_MONTHS = (4, 3)  # first is the main analysis and the figure; second a sensitivity case
MIN_N = 10  # fewest paired dates for a correlation (as in odm_crosssite.py)
N_BOOT = 2000
BATCHES = ("same", "different")


def eras(w: pd.DataFrame) -> dict[str, tuple[pd.Timestamp, pd.Timestamp]]:
    """Inclusive date ranges by extraction method (assayMethodID of the London sites)."""
    d = w[w["siteID"].isin(LONDON)]
    rn = d.loc[d["assayMethodID"].str.startswith("RNeasy"), "date"]
    pf = d.loc[d["assayMethodID"].str.startswith("PowerFecal"), "date"]
    first, last = d["date"].min(), d["date"].max()
    post = d.loc[d["date"] > rn.max(), "date"].min()
    return {"all": (first, last), "RNeasy": (first, rn.max()), "post-switch": (post, last),
            "PowerFecal Pro": (pf.min(), last)}


def daily_ratio(w: pd.DataFrame, site: str) -> pd.DataFrame:
    """As odm_crosssite.daily for covN1, with each value divided by its sample's PMMoV."""
    d = w[(w["siteID"] == site) & (w["type"] == "covN1")]
    d = d[~d.groupby("sampleID")["nd"].transform("any")].copy()
    p = w[(w["siteID"] == site) & (w["type"] == "nPMMoV") & ~w["nd"]]
    pm = p.groupby("sampleID")["value"].apply(lambda v: np.log(v).mean())
    d["y"] = np.log(d["value"]) - d["sampleID"].map(pm)
    d = d.dropna(subset=["y"])
    rep = d.groupby(["date", "sampleID"]).agg(y=("y", "mean"), adate=("adate", "first")).reset_index()
    day = rep.groupby("date").agg(y=("y", "mean"), adate=("adate", "first")).sort_index()
    day["resid"] = day["y"] - loo_trend(day["y"])  # leave-one-out trend, as in odm_noise.py
    return day


def rep_diff(w: pd.DataFrame, site: str) -> pd.Series:
    """PMMoV biological-replicate difference (ln sample means) on dates with exactly two samples."""
    d = w[(w["siteID"] == site) & (w["type"] == "nPMMoV")]
    d = d[~d.groupby("sampleID")["nd"].transform("any")].copy()
    d["y"] = np.log(d["value"])
    rep = d.groupby(["date", "sampleID"])["y"].mean().reset_index()
    pairs = rep.groupby("date").filter(lambda g: len(g) == 2)
    return pairs.groupby("date")["y"].agg(lambda v: v.iloc[0] - v.iloc[1])


def spearman_ci(x: np.ndarray, y: np.ndarray, ids: tuple) -> tuple[float, float, float]:
    """Spearman rho and percentile bootstrap 95 % CI (resampling dates), vectorized; ids identify the
    case for its random generator."""
    rho = stats.spearmanr(x, y)[0]
    idx = generator(STREAM_ODM, *ids).integers(0, len(x), size=(N_BOOT, len(x)))
    rx, ry = stats.rankdata(x[idx], axis=1), stats.rankdata(y[idx], axis=1)
    rx -= rx.mean(1, keepdims=True)
    ry -= ry.mean(1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        boot = (rx * ry).sum(1) / np.sqrt((rx**2).sum(1) * (ry**2).sum(1))
    lo, hi = np.nanpercentile(boot, [2.5, 97.5])
    return rho, lo, hi


def robust_sd(x) -> float:
    x = pd.Series(x).dropna()
    return float(1.4826 * np.median(np.abs(x - np.median(x)))) if len(x) else np.nan


def windows(start: pd.Timestamp, end: pd.Timestamp, months: int):
    """(lo, hi, centre) for windows [lo, hi) of `months` calendar months, starts stepped monthly."""
    lo = start.to_period("M").to_timestamp()
    while lo + pd.DateOffset(months=months) <= end + pd.DateOffset(months=1):
        hi = lo + pd.DateOffset(months=months)
        yield lo, hi, lo + (hi - lo) / 2
        lo += pd.DateOffset(months=1)


def paired(D: dict, a: str, b: str, t: str) -> pd.DataFrame:
    j = D[(a, t)].join(D[(b, t)], lsuffix="_a", rsuffix="_b", how="inner").dropna(subset=["resid_a", "resid_b"])
    j["batch"] = np.where(j["adate_a"] == j["adate_b"], "same", "different")
    return j


def corr_row(g: pd.DataFrame, ids: tuple, **keys) -> dict:
    row = dict(**keys, n=len(g))
    if len(g) >= MIN_N:
        rho, lo, hi = spearman_ci(g["resid_a"].to_numpy(), g["resid_b"].to_numpy(), ids)
        row |= dict(spearman=rho, spearman_lo=lo, spearman_hi=hi)
    return row


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    w = load()
    w["adate"] = w["analysisDate"].map(_date).dt.normalize()
    D = {(s, t): daily(w, s, t) for s in LONDON for t in ("covN1", "nPMMoV")}
    D |= {(s, "covN1/PMMoV"): daily_ratio(w, s) for s in LONDON}
    pairs = [("GRWY", s) for s in LONDON[1:]]
    J = {(a, b, t): paired(D, a, b, t) for a, b in pairs for t in TARGETS}
    case = {(a, b, t): (pairs.index((a, b)), TARGETS.index(t)) for a, b, t in J}  # indices for the generators
    start = min(d.index.min() for d in D.values())
    end = max(d.index.max() for d in D.values())

    # (1) Rolling same- / different-batch correlation.
    rows = []
    for months in WINDOW_MONTHS:
        for lo, hi, mid in windows(start, end, months):
            for (a, b, t), j in J.items():
                jw = j[(j.index >= lo) & (j.index < hi)]
                for kb, batch in enumerate(BATCHES):
                    ids = (3, months, 12 * lo.year + lo.month, *case[(a, b, t)], kb)
                    rows.append(corr_row(jw[jw["batch"] == batch], ids, window_months=months, start=lo.date(),
                                         end=(hi - pd.Timedelta(days=1)).date(), centre=mid.date(),
                                         site_a=a, site_b=b, target=t, batch=batch))
    corr = pd.DataFrame(rows)
    corr.to_csv(OUT / "batch_time.csv", index=False, float_format="%.3f")

    # (2) Rolling PMMoV noise per site.
    R = {s: rep_diff(w, s) for s in LONDON}
    m = w[w["type"] == "nPMMoV"]

    def noise(s: str, lo: pd.Timestamp, hi: pd.Timestamp) -> dict:  # hi exclusive
        r = D[(s, "nPMMoV")]["resid"]
        r = r[(r.index >= lo) & (r.index < hi)].dropna()
        dd = R[s][(R[s].index >= lo) & (R[s].index < hi)]
        mm = m[(m["siteID"] == s) & (m["date"] >= lo) & (m["date"] < hi)]
        return dict(site=s, n_days=len(r), sd_resid=robust_sd(r) / np.sqrt(1 + C_LOO) if len(r) >= MIN_N else np.nan,
                    n_pairs=len(dd), sd_biorep=robust_sd(dd) / np.sqrt(2) if len(dd) >= MIN_N else np.nan,
                    frac_rneasy=mm["assayMethodID"].str.startswith("RNeasy").mean() if len(mm) else np.nan,
                    frac_adate_is_date=(mm["adate"] == mm["date"]).mean() if len(mm) else np.nan)

    rows = []
    for months in WINDOW_MONTHS:
        for lo, hi, mid in windows(start, end, months):
            for s in LONDON:
                rows.append(dict(window_months=months, start=lo.date(), end=(hi - pd.Timedelta(days=1)).date(),
                                 centre=mid.date()) | noise(s, lo, hi))
    sd = pd.DataFrame(rows)
    sd.to_csv(OUT / "batch_time_sd.csv", index=False, float_format="%.3f")

    # (3) Whole record and per extraction-method era.
    E = eras(w)
    rows, srows = [], []
    for ke, (era, (lo, hi)) in enumerate(E.items()):
        for (a, b, t), j in J.items():
            je = j[(j.index >= lo) & (j.index <= hi)]
            for kb, batch in enumerate(BATCHES):
                rows.append(corr_row(je[je["batch"] == batch], (4, ke, *case[(a, b, t)], kb), era=era, start=lo.date(), end=hi.date(),
                                     site_a=a, site_b=b, target=t, batch=batch))
        for s in LONDON:
            srows.append(dict(era=era, start=lo.date(), end=hi.date()) | noise(s, lo, hi + pd.Timedelta(days=1)))
    exc = pd.DataFrame(rows)
    exc.to_csv(OUT / "batch_time_eras.csv", index=False, float_format="%.3f")
    esd = pd.DataFrame(srows)
    esd.to_csv(OUT / "batch_time_era_sd.csv", index=False, float_format="%.3f")
    print(exc.to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    print(esd.to_string(index=False, float_format=lambda x: f"{x:.2f}"))

    # (4) Noise components (odm_noise.components, unchanged) for the post-switch period: PowerMicrobiome
    # and its supplier-recommended substitute PowerFecal Pro are treated as one method.
    pf = w[w["date"] >= E["post-switch"][0]]
    rows = []
    for site in ("GRWY", "VICT"):
        for target in ("covN1", "covN2", "nPMMoV"):
            rows += components(pf, site, target)
        for target in ("covN1", "covN2"):
            rows += components(pf, site, target, normalize=True)
    nc = pd.DataFrame(rows)
    nc.insert(0, "period", f"post-switch ({E['post-switch'][0].date()} to {E['post-switch'][1].date()})")
    nc.to_csv(OUT / "noise_components_postswitch.csv", index=False, float_format="%.3f")
    print(nc.to_string(index=False, float_format=lambda x: f"{x:.2f}"))

    figure(corr[corr["window_months"] == WINDOW_MONTHS[0]], sd[sd["window_months"] == WINDOW_MONTHS[0]], E, w)


def figure(corr: pd.DataFrame, sd: pd.DataFrame, E: dict, w: pd.DataFrame) -> None:
    colours = dict(zip(LONDON, ["#222222", "#d55e00", "#0072b2", "#009e73", "#cc79a7", "#e69f00"]))
    fig, ax = plt.subplots(4, 1, figsize=(10, 13), sharex=True)
    for k, t in enumerate(TARGETS):
        a = ax[k]
        for b in LONDON[1:]:
            for batch, ls in zip(BATCHES, ("-", ":")):
                g = corr[(corr["site_b"] == b) & (corr["target"] == t) & (corr["batch"] == batch)]
                x = pd.to_datetime(g["centre"])
                if batch == "different" and b != "VICT":
                    # Other plants: almost no different-batch dates (before 2023 analysisDate equals
                    # the sample date, and ADEL, OXFO, and POTT end in April 2023).
                    continue
                lw = 2.0 if b == "VICT" else 1.0
                a.plot(x, g["spearman"], ls, color=colours[b], lw=lw, label=f"GRWY–{b}, {batch} batch")
                if b == "VICT":
                    a.fill_between(x, g["spearman_lo"], g["spearman_hi"], color=colours[b],
                                   alpha=0.18 if batch == "same" else 0.08, lw=0)
        g = corr[(corr["site_b"] == "VICT") & (corr["target"] == t) & (corr["batch"] == "same")]
        for x, n in zip(pd.to_datetime(g["centre"]), g["n"]):
            a.annotate(str(n), (x, -0.98), fontsize=6, ha="center", color=colours["VICT"])
        a.axhline(0, color="grey", lw=0.6)
        a.set_ylim(-1, 1)
        a.set_ylabel(f"{t.replace('cov', '')}\nSpearman ρ of residuals")
        a.set_title(f"{t.replace('cov', '')}: cross-site correlation, {WINDOW_MONTHS[0]}-month windows "
                    "(band: GRWY–VICT 95 % CI; numbers: GRWY–VICT same-batch n)", fontsize=9)
    ax[0].legend(fontsize=7, ncol=3, loc="upper left")
    a = ax[3]
    for s in LONDON:
        g = sd[sd["site"] == s]
        x = pd.to_datetime(g["centre"])
        a.plot(x, g["sd_resid"], "-", color=colours[s], lw=2.0 if s in ("GRWY", "VICT") else 1.0,
               label=f"{s} day residual")
        if s in ("GRWY", "VICT"):
            a.plot(x, g["sd_biorep"], "--", color=colours[s], lw=1.2, label=f"{s} bio-replicate")
    a.set_ylabel("PMMoV robust SD (ln)")
    a.set_title("PMMoV noise per site over the same windows", fontsize=9)
    a.legend(fontsize=7, ncol=4, loc="upper left")
    # Shade the RNeasy era; dashed line: first month in which most analysisDates differ from the sample date.
    d = w[w["siteID"].isin(LONDON)]
    eq = (d["adate"] == d["date"]).groupby(d["date"].dt.to_period("M")).mean()
    real = eq[eq < 0.5].index.min().to_timestamp()
    for a in ax:
        a.axvspan(*E["RNeasy"], color="#f0e442", alpha=0.25, lw=0)
        a.axvline(real, color="grey", ls="--", lw=0.8)
    ax[3].set_ylim(0, 1.65)
    ax[3].text(E["RNeasy"][1], 0.03, "RNeasy extraction ", fontsize=8, ha="right")
    ax[3].text(E["post-switch"][0], 0.03, " PowerMicrobiome, then PowerFecal Pro", fontsize=8)
    ax[0].text(real, -0.75, " analysisDate ≠ sample date from here", fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "batch_time.png", dpi=150)


if __name__ == "__main__":
    main()
