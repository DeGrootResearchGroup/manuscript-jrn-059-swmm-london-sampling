"""Composite noise sigma against sewershed size across every ODM site, and heavy-tail (Student-t) fits.

Two questions: does the composite sigma depend on the size of the sewershed (so that the plant's
sigma can stand in for zone-sized upstream sites), and how heavy are the tails of the errors (which
decides whether the robust sigma is the right design quantity; see obs_tlik.py)?

1. odm_noise.components() is used UNCHANGED, on date-filtered data, for every cpTP24h site:
   covN1 and covN1/PMMoV, robust and classical, subset 'all', for the whole record and for the
   post-switch period (2023-04-03 to 2024-08-20, after the extraction-method change; see
   scenarios/odm_batch_time.py).
   UNHO (Moore swabs) has no cpTP24h rows, so load() already excludes it.
2. Sewershed size. The ODM '1 - Site' sheet has no population. Size is a population equivalent
   PE = median plant flow (ODM '8 - SiteMeasure', wwFlow) x GRWY population / GRWY median flow, i.e.
   flow scaled by GRWY's population (the 2021 block allocation, the sum of population in
   hydraulics/greenway/node_loading.csv) for the same period.
   HAGR, CALE, and POED have no flow in the file; for them, and as a sensitivity for the other
   non-London plants, approximate 2021-census community populations are used (APPROX_POP below;
   general knowledge, not from the data file, roughly +-30 %). VICT has no flow: its PE range comes
   from the assumed hospital flows 250-1000 m3/d of scenarios/odm/hospital_dilution.csv. VICT is
   plotted but not fitted.
3. Fit: OLS of ln(sigma) on ln(PE), per method/target/period.
4. Student-t fit of GRWY and VICT daily N1 residuals (mean of the date's replicates), post-switch.
   A centred 5-date running median that includes the day itself would make 1 in 5 residuals exactly 0
   and shrink the residual scale (running_median_bias() measures this; noise_tails.csv reports the
   share of zeros); the t-fit therefore uses a leave-one-out trend (median of the two sampling dates
   either side, as components() does) and is calibrated by simulation (indirect inference) on iid t
   series of the same length, which also removes the trend-estimation noise from the scale.
   Efficiency of a t model relative to Gaussian: (nu+1)/(nu+3).
Random numbers: each calibration (by series length), each site and statistic of the bootstrap, each
site of the reference simulation, and each nu of the running-median check draws from its own
generator of stream STREAM_NOISE_TAILS (scenarios/common.py) with analysis id NOISE_ID.

Reads: the ODM workbook data/odm/OntarioDataTemplate_ODM1.xlsx (through scenarios/odm_noise.load and
read_xlsx) and hydraulics/greenway/node_loading.csv.
Writes (scenarios/robustness/): noise_scaling.csv (sigma and size by site, period, target, and method),
noise_scaling.png, noise_tails.csv (one row per site and statistic: the raw and calibrated nu, a 90 %
parametric-bootstrap interval on nu, and the scale), noise_tails_residuals.csv (the observed
residuals), and noise_tails_reference.csv (the residual density and tail share each fitted model
predicts).
Feeds fig_noise_tails.pdf (figures/paper_figures.py), the noise-tail and noise-scaling values of the
SI (make_paper_values.py, NoiseTail* and NoiseScale*), and obs_tlik.py.
Run: python -W ignore scenarios/noise_scaling.py (about four minutes).
"""

import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from matplotlib.lines import Line2D  # noqa: E402

from scenarios.common import STREAM_NOISE_TAILS, generator  # noqa: E402
from scenarios.odm_noise import _date, components, load  # noqa: E402
from scenarios.read_xlsx import read_xlsx  # noqa: E402

OUT = ROOT / "scenarios" / "odm"
POST = (pd.Timestamp("2023-04-03"), pd.Timestamp("2024-08-20"))
LONDON = ["GRWY", "ADEL", "OXFO", "POTT", "VXHL"]
GRWY_POP = float(pd.read_csv(ROOT / "hydraulics" / "greenway" / "node_loading.csv")["population"].sum())  # Greenway sewershed
# Approximate 2021-census community populations (NOT from the ODM file; +-30 %).
APPROX_POP = {"WDSTK": 46_000, "SARN": 70_000, "SIMC": 15_000, "CALE": 11_000, "HAGR": 3_000, "POED": 2_000}
VICT_Q = (250.0, 1000.0)  # assumed hospital flow range, m3/d (hospital_dilution.csv)
NOISE_ID = 4  # this analysis in stream STREAM_NOISE_TAILS (the obs_* analyses use 1-3, obs_common.OBS_ID)
SITE_ID = {"GRWY": 0, "VICT": 1}  # the sites of the tail fits
N_BOOT = 200  # parametric-bootstrap replicates for the interval on nu
# Worker processes for the t-fits of the calibration and the bootstrap. The draws are made in the parent, in
# the same order as before, and each fit is a pure function of its series, so the results do not depend on it.
WORKERS = int(os.environ.get("NOISE_WORKERS", max(1, (os.cpu_count() or 2) // 2)))


def flows() -> pd.DataFrame:
    f = read_xlsx(ROOT / "data" / "odm" / "OntarioDataTemplate_ODM1.xlsx", sheets=["8 - SiteMeasure"])["8 - SiteMeasure"]
    f = f[f["type"] == "wwFlow"].copy()
    f["value"] = pd.to_numeric(f["value"], errors="coerce")
    f["date"] = f["dateTime"].map(_date).dt.normalize()
    return f[["siteID", "date", "value"]].dropna()


def sigma_table(w: pd.DataFrame) -> pd.DataFrame:
    rows = []
    sites = sorted(w["siteID"].unique())
    for period, sub in (("whole", w), ("post", w[(w["date"] >= POST[0]) & (w["date"] <= POST[1])])):
        for site in sites:
            s = sub[sub["siteID"] == site]
            if s["date"].nunique() < 30:
                continue
            for target, norm in (("covN1", False), ("covN1", True)):
                for r in components(sub, site, target, norm):
                    if r["subset"] != "all":
                        continue
                    r.update(period=period, first=s["date"].min().date(), last=s["date"].max().date())
                    r.update(diff_sigma(daily_mean(sub, site, target, norm), r["method"] == "robust"))
                    rows.append(r)
    t = pd.DataFrame(rows)
    t["sd_meas_two_reps"] = np.sqrt((t["sd_biorep"] ** 2 + t["sd_qpcr"] ** 2 / 3) / 2)
    return t


def sizes(f: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for period, sub in (("whole", f), ("post", f[(f["date"] >= POST[0]) & (f["date"] <= POST[1])])):
        q = sub.groupby("siteID")["value"].median()
        per_cap = q["GRWY"] / GRWY_POP  # m3/d per person (includes I/I and non-residential flow)
        for site in sorted(set(q.index) | set(APPROX_POP) | set(LONDON) | {"VICT"}):
            pe_flow = q[site] / per_cap if site in q.index else np.nan
            lo = hi = np.nan
            if site == "VICT":
                lo, hi = VICT_Q[0] / per_cap, VICT_Q[1] / per_cap
            rows.append(dict(period=period, site=site, flow_m3d=q.get(site, np.nan), pe_flow=pe_flow,
                             pop_approx=APPROX_POP.get(site, np.nan), pe_lo=lo, pe_hi=hi))
    s = pd.DataFrame(rows)
    # Size used in the main fit: London -> flow PE; others -> flow PE if available.
    s["size_flow"] = s["pe_flow"]
    # Sensitivity: London -> flow PE; other plants -> approximate census population.
    s["size_census"] = np.where(s["site"].isin(LONDON), s["pe_flow"], s["pop_approx"])
    s.loc[s["site"] == "VICT", ["size_flow", "size_census"]] = np.sqrt(s["pe_lo"] * s["pe_hi"])
    return s


def loglog_fit(x, y):
    x, y = np.log(np.asarray(x, float)), np.log(np.asarray(y, float))
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if len(x) < 4:
        return dict(n=len(x), slope=np.nan, se=np.nan, intercept=np.nan, p=np.nan, r2=np.nan)
    res = stats.linregress(x, y)
    return dict(n=len(x), slope=res.slope, se=res.stderr, intercept=res.intercept, p=res.pvalue, r2=res.rvalue ** 2)


# ---------------------------------------------------------------- heavy tails
def daily_mean(w: pd.DataFrame, site: str, target="covN1", normalize=False) -> pd.Series:
    """Same daily series as components(): ln positives, ND samples dropped, mean over triplicates then samples."""
    d = w[(w["siteID"] == site) & (w["type"] == target)]
    d = d[~d.groupby("sampleID")["nd"].transform("any")].copy()
    d["y"] = np.log(d["value"])
    if normalize:  # as components() with PMMoV normalization
        p = w[(w["siteID"] == site) & (w["type"] == "nPMMoV") & ~w["nd"]]
        pm = p.groupby("sampleID")["value"].apply(lambda v: np.log(v).mean())
        d["y"] = d["y"] - d["sampleID"].map(pm)
        d = d.dropna(subset=["y"])
    rep = d.groupby(["date", "sampleID"])["y"].mean().reset_index()
    return rep.groupby("date")["y"].mean().sort_index()


def diff_sigma(y: pd.Series, robust: bool, max_gap=4) -> dict:
    """Trend-free check: sigma of the daily mean from differences of dates <= max_gap days apart,
    sigma = scale(dy)/sqrt(2). Includes a little real drift; excludes nothing of the noise."""
    gap = y.index.to_series().diff().dt.days
    dy = y.diff()[gap <= max_gap].dropna()
    if len(dy) < 20:
        return dict(n_diff=len(dy), sigma_diff=np.nan)
    s = 1.4826 * np.median(np.abs(dy - np.median(dy))) if robust else dy.std()
    return dict(n_diff=len(dy), sigma_diff=s / np.sqrt(2))


def resid_self(y: pd.Series) -> pd.Series:  # centred 5-date running median, the day itself included
    return (y - y.rolling(5, center=True, min_periods=3).median()).dropna()


def resid_loo(y: pd.Series) -> pd.Series:  # median of the 2 dates either side, excluding the day itself
    nb = pd.concat([y.shift(k) for k in (-2, -1, 1, 2)], axis=1)
    return (y - nb.median(axis=1, skipna=True).where(nb.notna().sum(axis=1) >= 3)).dropna()


def tfit(r) -> tuple[float, float, float]:
    nu, loc, s = stats.t.fit(np.asarray(r))
    return nu, loc, s


def short_diffs(y: pd.Series, max_gap=4) -> pd.Series:
    gap = y.index.to_series().diff().dt.days
    return y.diff()[gap <= max_gap].dropna()


SERIES = {  # how the observed statistic is formed, and its iid analogue for calibration
    "loo": (resid_loo, resid_loo),
    "diff": (short_diffs, lambda x: x.diff().dropna()),
}


def _fit_draw(task) -> tuple[float, float]:
    """t-fit (nu, scale) of the statistic ``stat`` of SERIES formed from the iid draws ``x``, first ``n`` values."""
    stat, x, n = task
    a, _, s = tfit(SERIES[stat][1](pd.Series(x, index=pd.date_range("2000-01-01", periods=len(x)))).iloc[:n])
    return a, s


def _fit_all(tasks, ex) -> list[tuple[float, float]]:
    if ex is None:
        return [_fit_draw(t) for t in tasks]
    return list(ex.map(_fit_draw, tasks, chunksize=max(1, len(tasks) // (8 * WORKERS))))


CAL_NUS = (1.5, 2, 2.5, 3, 4, 5, 7, 10, 20, 50)  # the grid of nu over which the calibration simulates
CAL_REPS = 600  # simulated series per nu in the calibration


def calibrate(n: int, stat: str, nus=CAL_NUS, reps=CAL_REPS, ex=None) -> pd.DataFrame:
    """Map true nu (scale 1) to the mean fitted (ln nu_hat, ln s_hat) on the statistic ``stat`` (a key of
    SERIES) of n iid t draws. The draws depend on n only, so every calibration of the same length uses the
    same iid series. All draws are made first, in the original order; the fits run on ``ex`` (here if None)."""
    rng = generator(STREAM_NOISE_TAILS, NOISE_ID, 1, n)
    tasks = [(stat, stats.t.rvs(nu, size=n + 4, random_state=rng), n) for nu in nus for _ in range(reps)]
    fits = _fit_all(tasks, ex)
    rows = []
    for i, nu in enumerate(nus):
        part = fits[i * reps:(i + 1) * reps]
        fn = [np.log(min(a, 1e3)) for a, _ in part]
        fs = [np.log(s) for _, s in part]
        rows.append(dict(nu=nu, lnu_hat=np.mean(fn), ls_hat=np.mean(fs)))
    return pd.DataFrame(rows)


def invert(cal: pd.DataFrame, nu_hat: float, s_hat: float) -> tuple[float, float]:
    ln = np.log(min(nu_hat, 1e3))
    c = cal.sort_values("lnu_hat")
    lnu = np.interp(ln, c["lnu_hat"], np.log(c["nu"]))
    ls_ratio = np.interp(ln, c["lnu_hat"], c["ls_hat"])  # fitted ln s for true s = 1
    return float(np.exp(lnu)), float(s_hat / np.exp(ls_ratio))


def heavy_tails(w: pd.DataFrame) -> pd.DataFrame:
    post = w[(w["date"] >= POST[0]) & (w["date"] <= POST[1])]
    mad = lambda v: 1.4826 * np.median(np.abs(v - np.median(v)))  # noqa: E731
    rows = []
    ex = ProcessPoolExecutor(max_workers=WORKERS) if WORKERS > 1 else None
    for site in SITE_ID:
        y = daily_mean(post, site)
        r0 = resid_self(y)
        for i_stat, (stat, (obs, sim)) in enumerate(SERIES.items()):
            rng = generator(STREAM_NOISE_TAILS, NOISE_ID, 2, SITE_ID[site], i_stat)
            r1 = obs(y)
            nu_raw, loc, s_raw = tfit(r1)
            cal = calibrate(len(r1), stat, ex=ex)
            nu, s = invert(cal, nu_raw, s_raw)
            # parametric bootstrap from the calibrated t, for a 90 % interval on nu (all draws in order, then the fits)
            tasks = [(stat, s * stats.t.rvs(nu, size=len(r1) + 4, random_state=rng), len(r1)) for _ in range(N_BOOT)]
            boots = [invert(cal, a, b)[0] for a, b in _fit_all(tasks, ex)]
            lo, hi = np.percentile(boots, [5, 95])
            eff = (nu + 1) / (nu + 3)
            rows.append(dict(site=site, statistic=stat, n=len(r1), zero_frac_self_median=float((r0 == 0).mean()),
                             mad_resid_self=mad(r0), mad_stat=mad(r1), sd_stat=r1.std(),
                             nu_raw=nu_raw, scale_raw=s_raw, nu=nu, nu_lo90=lo, nu_hi90=hi, scale=s,
                             eff_t_vs_gauss=eff, sigma_eff_t=s / np.sqrt(eff),
                             sigma_mad_implied=1.4826 * s * stats.t.ppf(0.75, nu),
                             sigma_sd_implied=s * np.sqrt(nu / (nu - 2)) if nu > 2 else np.inf))
    if ex is not None:
        ex.shutdown()
    return pd.DataFrame(rows)


def tail_reference(w: pd.DataFrame, ht: pd.DataFrame, n_sim=400_000) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The observed post-switch residuals about the leave-one-out trend, and what the fitted models predict
    for them. Each model is simulated as a long daily series, passed through the same trend removal, and
    summarized: the calibrated Student-t (nu and scale of the "loo" row of ht), and a normal with the same
    median absolute deviation. Returns the residuals (site, date, residual) and, on a grid x, each model's
    density of the residual and its share of residuals beyond +-x."""
    post = w[(w["date"] >= POST[0]) & (w["date"] <= POST[1])]
    xd = np.arange(-4.0, 4.0001, 0.1)
    xe = np.arange(0.0, 4.0001, 0.02)
    res, ref = [], []
    for site in SITE_ID:
        rng = generator(STREAM_NOISE_TAILS, NOISE_ID, 3, SITE_ID[site])
        r = resid_loo(daily_mean(post, site))
        res.append(pd.DataFrame(dict(site=site, date=r.index, residual=r.values)))
        h = ht[(ht.site == site) & (ht.statistic == "loo")].iloc[0]
        sd_normal = h.scale * stats.t.ppf(0.75, h.nu) / stats.norm.ppf(0.75)
        idx = pd.date_range("2000-01-01", periods=n_sim)
        sims = dict(t=h.scale * stats.t.rvs(h.nu, size=n_sim, random_state=rng),
                    normal=sd_normal * rng.standard_normal(n_sim))
        cols = dict(site=site)
        for name, x in sims.items():
            rr = resid_loo(pd.Series(x, index=idx)).values
            dens, _ = np.histogram(rr, bins=np.r_[xd - 0.05, xd[-1] + 0.05], density=True)
            a = np.sort(np.abs(rr))
            cols[name] = (dens, 1 - np.searchsorted(a, xe, side="right") / len(a))
        ref.append(pd.concat([
            pd.DataFrame(dict(site=site, kind="density", x=xd, t=cols["t"][0], normal=cols["normal"][0])),
            pd.DataFrame(dict(site=site, kind="exceedance", x=xe, t=cols["t"][1], normal=cols["normal"][1]))]))
    return pd.concat(res), pd.concat(ref)


def running_median_bias(n=200_000) -> pd.DataFrame:
    """Ratio of the residual scale from the 5-point self-including running median to the true scale (iid noise)."""
    mad = lambda v: 1.4826 * np.median(np.abs(v - np.median(v)))  # noqa: E731
    rows = []
    for i_nu, nu in enumerate((3, 5, np.inf)):
        rng = generator(STREAM_NOISE_TAILS, NOISE_ID, 4, i_nu)
        x = pd.Series(rng.standard_normal(n) if np.isinf(nu) else stats.t.rvs(nu, size=n, random_state=rng))
        r = resid_self(x)
        rows.append(dict(nu=nu, robust_ratio=mad(r) / mad(x), classical_ratio=r.std() / x.std()))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- figure
COL = {"London plant": "#2a78d6", "Other plant": "#eb6834", "Hospital": "#1baf7a"}


def kind(site):
    return "Hospital" if site == "VICT" else ("London plant" if site in LONDON else "Other plant")


def figure(tab: pd.DataFrame, fits: pd.DataFrame, path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11, 8.5), sharex=True, sharey=True)
    xs = np.logspace(2.6, 5.45, 50)
    rows = (("sigma_mean_two_reps", "", "components() σ, mean of two replicates"),
            ("sigma_diff", ", sigma_diff", "short-gap difference σ (no trend)"))
    for i, (col, fsuffix, rlabel) in enumerate(rows):
        for j, period in enumerate(("whole", "post")):
            ax = axes[i, j]
            d = tab[(tab["period"] == period) & (tab["target"] == "covN1")]
            for method, mk in (("robust", "o"), ("classical", "s")):
                for _, r in d[d["method"] == method].iterrows():
                    approx = np.isnan(r["size_flow"]) and r["site"] != "VICT"
                    x = r["size_census"] if approx else r["size_flow"]
                    c = COL[kind(r["site"])]
                    filled = method == "robust" and not approx
                    ax.plot(x, r[col], mk, ms=7.5, mfc=c if filled else "white", mec=c, mew=1.6, zorder=3)
                    if r["site"] == "VICT":
                        ax.plot([r["pe_lo"], r["pe_hi"]], [r[col]] * 2, "-", color=c, lw=2, zorder=2)
                    if method == "robust":
                        ax.annotate(r["site"], (x, r[col]), xytext=(5, -10), textcoords="offset points",
                                    fontsize=7.5, color="#52514e")
                for size, ls, lw in (("flow", "-" if method == "robust" else "--", 1.4),
                                     ("census", ":", 1.0)):
                    fr = fits[(fits["period"] == period) & (fits["target"] == "covN1") & (fits["method"] == method)
                              & (fits["size"] == size + fsuffix)]
                    if len(fr) and np.isfinite(fr["slope"].iloc[0]):
                        f = fr.iloc[0]
                        lab = (f"{method}, {size}: b = {f['slope']:.2f} ± {f['se']:.2f} (n={int(f['n'])})")
                        ax.plot(xs, np.exp(f["intercept"]) * xs ** f["slope"], ls, color="#52514e", lw=lw, label=lab)
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_ylim(0.25, 1.6)
            ax.set_yticks([0.3, 0.4, 0.5, 0.7, 1.0, 1.4])
            ax.set_yticklabels(["0.3", "0.4", "0.5", "0.7", "1.0", "1.4"])
            ax.minorticks_off()
            ax.axvspan(9_000, 23_000, color="#efeee8", zorder=0)
            ax.grid(True, which="major", color="#e4e3dc", lw=0.6)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
            per = "whole record" if period == "whole" else "post-switch (2023-04 to 2024-08)"
            ax.set_title(f"N1: {rlabel}; {per}", fontsize=9.5, loc="left")
            ax.legend(fontsize=7, frameon=False, loc="upper right")
            if i == 1:
                ax.set_xlabel("population equivalent served (plant flow scaled to GRWY = 193 k)")
            if j == 0:
                ax.set_ylabel("σ (ln units)")
    h = [Line2D([], [], marker="o", ls="", color=c, ms=7, label=k) for k, c in COL.items()]
    h += [Line2D([], [], marker="o", ls="", color="#52514e", label="robust"),
          Line2D([], [], marker="s", ls="", mfc="white", mec="#52514e", label="classical"),
          Line2D([], [], marker="o", ls="", mfc="white", mec="#eb6834", label="no flow: approx. census pop."),
          Line2D([], [], ls=":", color="#52514e", label="fit incl. census pops")]
    fig.legend(handles=h, loc="lower center", ncol=7, fontsize=8, frameon=False)
    fig.suptitle("Composite noise σ against sewershed size, all ODM cpTP24h sites. Fits: plants only (VICT plotted, "
                 "not fitted); shaded band: design zones 9–23 k", fontsize=10.5, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.04, 1, 0.96))
    fig.savefig(path, dpi=160)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    w = load()
    tab = sigma_table(w)
    sz = sizes(flows())
    # Size for a row: same-period flow; if a site has no post-switch flow fall back to whole-record flow.
    whole_sz = sz[sz["period"] == "whole"].set_index("site")
    tab = tab.merge(sz, on=["period", "site"], how="left")
    for c in ("flow_m3d", "pe_flow", "size_flow", "size_census", "pe_lo", "pe_hi", "pop_approx"):
        tab[c] = tab[c].fillna(tab["site"].map(whole_sz[c]))
    tab["kind"] = tab["site"].map(kind)
    tab["ends_before_switch"] = pd.to_datetime(tab["last"]) < POST[0]
    flags = [(tab["site"] == "VICT", "hospital: PE from assumed flow 250-1000 m3/d, not fitted"),
             (tab["ends_before_switch"], "ends before switch: whole record only (RNeasy era)"),
             (tab["size_flow"].isna(), "no flow in ODM: approx census population, census fit only")]
    tab["flag"] = ["; ".join(m for c, m in flags if c.iloc[k]) for k in range(len(tab))]

    fits = []
    for (period, target, method), d in tab.groupby(["period", "target", "method"]):
        plants = d[d["site"] != "VICT"]
        for size, col in (("flow", "size_flow"), ("census", "size_census")):
            fits.append(dict(period=period, target=target, method=method, size=size,
                             **loglog_fit(plants[col], plants["sigma_mean_two_reps"])))
        fits.append(dict(period=period, target=target, method=method, size="flow, sigma_diff",
                         **loglog_fit(plants["size_flow"], plants["sigma_diff"])))
        fits.append(dict(period=period, target=target, method=method, size="census, sigma_diff",
                         **loglog_fit(plants["size_census"], plants["sigma_diff"])))
        # process term alone
        fits.append(dict(period=period, target=target, method=method, size="flow, sd_day",
                         **loglog_fit(plants["size_flow"], plants["sd_day"].where(plants["sd_day"] > 0))))
    fits = pd.DataFrame(fits)
    for zone in (9_000, 23_000):
        fits[f"pred_{zone // 1000}k"] = np.exp(fits["intercept"]) * zone ** fits["slope"]

    cols = ["period", "site", "kind", "target", "method", "first", "last", "days", "pairs", "flow_m3d", "size_flow",
            "size_census", "pe_lo", "pe_hi", "sd_qpcr", "sd_biorep", "sd_day", "sd_day_lag", "sd_meas_two_reps",
            "sigma_one_rep", "sigma_mean_two_reps", "n_diff", "sigma_diff", "flag"]
    tab = tab[cols].sort_values(["period", "target", "method", "size_flow"], ascending=[False, True, False, False])
    tab.to_csv(OUT / "noise_scaling.csv", index=False, float_format="%.3f")
    ht = heavy_tails(w)
    ht.to_csv(OUT / "noise_tails.csv", index=False, float_format="%.3f")
    tr, tref = tail_reference(w, ht)
    tr.to_csv(OUT / "noise_tails_residuals.csv", index=False, float_format="%.4f")
    tref.to_csv(OUT / "noise_tails_reference.csv", index=False, float_format="%.6g")
    bias = running_median_bias()
    figure(tab, fits, OUT / "noise_scaling.png")

    pd.set_option("display.width", 250)
    f2 = lambda x: f"{x:.3f}"  # noqa: E731
    print(tab.drop(columns=["first", "kind", "pe_lo", "pe_hi", "flag"]).to_string(index=False, float_format=f2))
    print(fits.to_string(index=False, float_format=f2))
    print(ht.T.to_string(float_format=f2))
    print(bias.to_string(index=False, float_format=f2))


if __name__ == "__main__":
    main()
