"""Daily panels, a per-day level, and a simple state-space model.

A plan is a schedule: a list of days, each a panel of distinct sites (one 24 h composite each).

Observation models (log composite at site c on day t; hot-spot hypothesis i, x5 as in the design):
  y_ct = level_t + ln(1 + 4 W_ci) + W_c . u_t + e_ct,   e_ct ~ N(0, sigma_c^2) independent.
  M0  single level (the design model): level_t = m for all t, u = 0.
  M1  per-day level: level_t free on every day (fixed effects). A day then informs the contrasts only
      through the sites sampled together that day (a day-specific lab-batch effect is the same thing).
  M2  city level as a random walk: level_t = m + sum of N(0, sigma_m^2) daily steps, sigma_m = 0.1/day
      (sensitivity 0.3/day); m free.
  M3  M2 + zone effects u_t (one per hypothesis zone) AR(1): u_t = phi u_{t-1} + N(0, 0.05^2 I), stationary start,
      phi = 0.98 (stationary sd 0.25, ~50-day memory; sensitivity phi = 0.9, sd 0.115). The background
      drifts by zone; W_c . u_t is its linearized effect on the composite (log-space Jacobian).
Everything except the hot-spot mean is Gaussian, so for a schedule the data are N(mu_i, Sigma) with
fixed effects X (1 column, or one per day in M1). Pairwise separation of hypotheses i, j is
Delta_ij = sqrt((mu_i - mu_j)' P (mu_i - mu_j)), P = Sigma^-1 - Sigma^-1 X (X' Sigma^-1 X)^-1 X' Sigma^-1
(the generalized-least-squares version of greenway_design.discrimination; M0 reproduces it exactly).
Probability of correct localization: Monte Carlo, hot spot in each zone in turn (N_MC replicates each),
classified by the smallest (y - mu_i)' P (y - mu_i), i.e. the likelihood-ratio rule with the
nuisance integrated out (M2, M3) or profiled (levels).
Information loss: mean over pairs of Delta^2(model) / Delta^2(M0) for the same site-days (for the
K-panels: ratio of the pair-mean Delta^2 at day 7, 14, 30; NaN where M0 was not run). For M1 the
zone sd is also given from the Fisher matrix with one level column per day.

Schedules of the greedy hot-spot plan (obs_common.GREEDY_HOT, the last row of
scenarios/greenway/greedy_hotspot.csv):
  naive      site c on days 1..n_c (max n_c days; the last days hold only the most-sampled sites);
  balanced   the same site-days in max n_c days, plant/inlet samples first on distinct days, then each
             site on its n_c least-loaded days;
  panel      balanced + the plant (WT6011) added on each day that has no plant/inlet sample.
K-panels (K = 2, 4, 8 sites per day): built day by day under M1, the greedy hot-spot objective of
greenway_design.main() (pairs >= 2 sigma, then soft sum, then min) on the cumulative per-day
separation; each day's panel must contain the plant or an inlet (the reference and first upstream site
chosen jointly, then greedily). Built until all pairs >= 2 sigma under M1 (cap 60 days); the
resulting cycle of panels then repeats, and time to localize is evaluated under M0-M3 up to 60 days.
A 'free' variant drops the reference constraint.
Random numbers: each schedule, model, and hot-spot zone (greedy plan), and each K-panel design and model,
draws from its own generator (obs_common.obs_rng, with the ids of SCHEDULE_ID and MODEL_ID).

Reads: scenarios/greenway/sensitivities.npz and greedy_hotspot.csv.
Writes (scenarios/robustness/): obs_panels_greedy.csv (schedules of the greedy plan), obs_panels_K.csv
(per day, per model), obs_panels_K_summary.csv, obs_panels_K_schedules.csv, obs_panels.png.
Feeds the daily-panel values of the SI robustness section (make_paper_values.py, RobPanel* and Panel*).
Run: python -W ignore scenarios/robustness/obs_panels.py (under a minute).
"""

import matplotlib
import numpy as np
import pandas as pd

from obs_common import (GREEDY_HOT, H, IX, J, NZ, OUT, OUTLET, REFS, SIGMA, SITES, W, gd, hot_predictions, obs_rng,
                        pairs_stats, schur, sd_summary)

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

N_MC = 200
T_MAX = 60
KS = [2, 4, 8]
MU = hot_predictions()  # (sites, zones)
NH = MU.shape[1]
REF_IX = [IX[s] for s in REFS if s in IX]
MODELS = {
    "M0 single level": dict(level="single", sm=0.0, su=0.0, phi=0.0),
    "M1 per-day level": dict(level="daily", sm=0.0, su=0.0, phi=0.0),
    "M2 RW level 0.1": dict(level="single", sm=0.1, su=0.0, phi=0.0),
    "M2 RW level 0.3": dict(level="single", sm=0.3, su=0.0, phi=0.0),
    "M3 RW 0.1 + AR(1) zones phi 0.98": dict(level="single", sm=0.1, su=0.05, phi=0.98),
    "M3 RW 0.1 + AR(1) zones phi 0.9": dict(level="single", sm=0.1, su=0.05, phi=0.9),
}
# Fixed identifiers of the models and schedules in the random stream.
MODEL_ID = {"M0 single level": 0, "M1 per-day level": 1, "M2 RW level 0.1": 2, "M2 RW level 0.3": 3,
            "M3 RW 0.1 + AR(1) zones phi 0.98": 4, "M3 RW 0.1 + AR(1) zones phi 0.9": 5}
SCHEDULE_ID = {"any (M0, design)": 0, "naive (site c on days 1..n_c)": 1, "balanced (same site-days)": 2,
               "panel (plant/inlet every day)": 3}


# --- schedules -------------------------------------------------------------------------------------
def obs_list(schedule):
    return [(c, t) for t, day in enumerate(schedule) for c in day]


def naive(counts):
    return [[c for c, n in counts.items() if n > d] for d in range(max(counts.values()))]


def balanced(counts, n_days, ref_every_day=False):
    days = [[] for _ in range(n_days)]
    order = sorted(counts, key=lambda c: (c not in REF_IX, -counts[c]))
    ref_days = set()
    for c in order:
        free = [d for d in range(n_days) if c not in days[d]]
        if c in REF_IX:  # spread the plant/inlet samples over distinct days first
            free.sort(key=lambda d: (d in ref_days, len(days[d]), d))
        else:
            free.sort(key=lambda d: (len(days[d]), d))
        for d in free[:counts[c]]:
            days[d].append(c)
            if c in REF_IX:
                ref_days.add(d)
    if ref_every_day:
        for d in range(n_days):
            if not any(c in REF_IX for c in days[d]):
                days[d].append(IX[OUTLET])
    return days


# --- M1 static quantities --------------------------------------------------------------------------
def day_D2(day):
    return gd.discrimination(W, {c: 1 for c in day}, SIGMA) ** 2 if len(day) > 1 else np.zeros((NH, NH))


def fisher_daily(schedule):
    """Fisher matrix with one level column per day: [d, m_1..m_T, log k]."""
    T = len(schedule)
    rows = []
    for c, t in obs_list(schedule):
        e = np.zeros(T)
        e[t] = 1.0
        rows.append(np.concatenate([J[c, :NZ], e, [J[c, -1]]]) / SIGMA[c])
    R = np.array(rows)
    pr = gd.prior_row(R.shape[1])
    return R.T @ R + np.outer(pr, pr)


def counts_of(schedule):
    out = {}
    for c, _ in obs_list(schedule):
        out[c] = out.get(c, 0) + 1
    return out


# --- Gaussian state-space quantities -------------------------------------------------------------
def covariance(obs, m):
    c = np.array([o[0] for o in obs])
    t = np.array([o[1] for o in obs], float)
    S = np.diag(SIGMA[c] ** 2)
    if m["sm"] > 0:
        S = S + m["sm"] ** 2 * np.minimum.outer(t, t)
    if m["su"] > 0:
        var = m["su"] ** 2 / (1 - m["phi"] ** 2)
        S = S + var * m["phi"] ** np.abs(np.subtract.outer(t, t)) * (W[c] @ W[c].T)
    return S


def projector(S, obs, m):
    t = np.array([o[1] for o in obs])
    X = np.ones((len(obs), 1)) if m["level"] == "single" else (t[:, None] == np.unique(t)[None, :]).astype(float)
    Si = np.linalg.inv(S)
    A = Si @ X
    return Si - A @ np.linalg.pinv(X.T @ A) @ A.T


def evaluate(obs, m, ids=None):
    """Separation matrix and Monte Carlo accuracy per zone for a list of observations. ids identify the
    case in the random stream (no Monte Carlo when None); each hot-spot zone adds its index."""
    c = np.array([o[0] for o in obs])
    S = covariance(obs, m)
    P = projector(S, obs, m)
    Mu = MU[c]  # (N, NH)
    M = Mu.T @ P @ Mu
    d = np.diag(M)
    D = np.sqrt(np.clip(d[:, None] + d[None, :] - 2 * M, 0, None))
    acc = None
    if ids is not None:
        L = np.linalg.cholesky(S)
        B = Mu.T @ P
        acc = np.zeros(NH)
        for i in range(NH):
            y = Mu[:, [i]] + L @ obs_rng("panels", 0, *ids, i).standard_normal((len(obs), N_MC))
            score = -2 * B @ y + d[:, None]
            acc[i] = (score.argmin(axis=0) == i).mean()
    return D, acc


def summarize(D, D0=None):
    mn, frac = pairs_stats(D)
    off = ~np.eye(len(D), dtype=bool)
    ratio = float((D[off] ** 2 / D0[off] ** 2).mean()) if D0 is not None else np.nan
    return mn, frac, ratio


# --- K-panel design ------------------------------------------------------------------------------
def objective(D2):
    off = np.sqrt(D2[~np.eye(NH, dtype=bool)])
    return int((off >= gd.SEPARATION).sum()), float(np.minimum(off / gd.SEPARATION, 1).sum()), float(off.min())


def k_panels(K, ref=True):
    D2, schedule = np.zeros((NH, NH)), []
    n = len(SITES)
    for _ in range(T_MAX):
        firsts = REF_IX if ref else range(n)
        best = max(((objective(D2 + day_D2([a, b])), (a, b)) for a in firsts for b in range(n) if b != a),
                   key=lambda x: x[0])
        panel = list(best[1])
        while len(panel) < K:
            best = max(((objective(D2 + day_D2(panel + [c])), c) for c in range(n) if c not in panel),
                       key=lambda x: x[0])
            panel.append(best[1])
        schedule.append(panel)
        D2 = D2 + day_D2(panel)
        if objective(D2)[0] == NH * (NH - 1):
            break
    return schedule


def main() -> None:
    # 1. Schedules of the greedy hot-spot plan.
    n_days = max(GREEDY_HOT.values())
    scheds = {"naive (site c on days 1..n_c)": naive(GREEDY_HOT),
              "balanced (same site-days)": balanced(GREEDY_HOT, n_days),
              "panel (plant/inlet every day)": balanced(GREEDY_HOT, n_days, ref_every_day=True)}
    rows = []
    obs_static = [(c, 0) for c, k in GREEDY_HOT.items() for _ in range(k)]
    m0 = "M0 single level"
    D0, acc0 = evaluate(obs_static, MODELS[m0], (SCHEDULE_ID["any (M0, design)"], MODEL_ID[m0]))  # M0 needs no schedule
    F0 = gd.fisher(J, GREEDY_HOT, SIGMA)
    med0, mx0 = sd_summary(gd.zone_std(schur(F0), H))
    rows.append(dict(schedule="any (M0, design)", model=m0, days="-",
                     site_days=sum(GREEDY_HOT.values()),
                     min_separation=pairs_stats(D0)[0], pairs_separable=pairs_stats(D0)[1], info_ratio=1.0,
                     acc_mean=acc0.mean(), acc_worst=acc0.min(), median_zone_sd=med0, max_zone_sd=mx0,
                     panels=""))
    for name, sch in scheds.items():
        obs = obs_list(sch)
        cnt = counts_of(sch)
        D0s, _ = evaluate([(c, 0) for c, _ in obs], MODELS[m0])
        for mname, m in MODELS.items():
            if mname.startswith("M0"):
                continue
            D, acc = evaluate(obs, m, (SCHEDULE_ID[name], MODEL_ID[mname]))
            mn, frac, ratio = summarize(D, D0s)
            med = mx = np.nan
            if mname.startswith("M1"):
                med, mx = sd_summary(gd.zone_std(schur(fisher_daily(sch)), H))
                assert np.allclose(D ** 2, sum(day_D2(day) for day in sch), atol=1e-8)
            rows.append(dict(schedule=name, model=mname, days=len(sch), site_days=len(obs), min_separation=mn,
                             pairs_separable=frac, info_ratio=ratio, acc_mean=acc.mean(), acc_worst=acc.min(),
                             median_zone_sd=med, max_zone_sd=mx,
                             panels=" | ".join(",".join(SITES[c] for c in day) for day in sch)))
        assert cnt == {**GREEDY_HOT, **({IX[OUTLET]: cnt[IX[OUTLET]]} if "panel" in name else {})}
    g = pd.DataFrame(rows)
    g.to_csv(OUT / "obs_panels_greedy.csv", index=False, float_format="%.4f")
    with pd.option_context("display.width", 250):
        print(g.drop(columns="panels").to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    for name, sch in scheds.items():
        print(name, " | ".join(",".join(SITES[c] for c in day) for day in sch))

    # 2. K-panels, time to localize.
    per_day, summ, schedules = [], [], []
    for ref in (True, False):
        for K in KS:
            cyc = k_panels(K, ref)
            label = f"K={K}" + ("" if ref else " (no reference)")
            for t, day in enumerate(cyc):
                schedules.append(dict(design=label, day=t + 1, panel=",".join(SITES[c] for c in day)))
            full = [cyc[t % len(cyc)] for t in range(T_MAX)]
            obs_full = obs_list(full)
            for mname, m in MODELS.items():
                if not ref and not (mname.startswith("M1") or mname.startswith("M3 RW 0.1 + AR(1) zones phi 0.98")):
                    continue
                Sfull = covariance(obs_full, m)
                Lfull = np.linalg.cholesky(Sfull)
                rng = obs_rng("panels", 1, int(ref), K, MODEL_ID[mname])
                LZ = Lfull @ rng.standard_normal((len(obs_full), N_MC))  # leading rows = data up to day T
                rec = []
                for T in range(1, T_MAX + 1):
                    obs = [o for o in obs_full if o[1] < T]
                    N = len(obs)
                    S = Sfull[:N, :N]
                    P = projector(S, obs, m)
                    Mu = MU[[o[0] for o in obs]]
                    M = Mu.T @ P @ Mu
                    d = np.diag(M)
                    D = np.sqrt(np.clip(d[:, None] + d[None, :] - 2 * M, 0, None))
                    mn, frac = pairs_stats(D)
                    B = Mu.T @ P
                    acc = np.array([((-2 * B @ (Mu[:, [i]] + LZ[:N]) + d[:, None]).argmin(0) == i).mean()
                                    for i in range(NH)])
                    off = ~np.eye(NH, dtype=bool)
                    rec.append(dict(design=label, model=mname, day=T, site_days=N, min_separation=mn,
                                    mean_D2=float((D[off] ** 2).mean()),
                                    pairs_separable=frac, acc_mean=acc.mean(), acc_worst=acc.min()))
                rec = pd.DataFrame(rec)
                per_day.append(rec)

                def first(cond):
                    r = rec[cond]
                    return int(r["day"].iloc[0]) if len(r) else np.nan

                summ.append(dict(design=label, model=mname, cycle_days=len(cyc),
                                 days_all_pairs_2sigma=first(rec["pairs_separable"] == 1.0),
                                 days_acc90=first(rec["acc_mean"] >= 0.90),
                                 days_acc95=first(rec["acc_mean"] >= 0.95),
                                 acc_day7=rec["acc_mean"].iloc[6], acc_day14=rec["acc_mean"].iloc[13],
                                 acc_day30=rec["acc_mean"].iloc[29], acc_day60=rec["acc_mean"].iloc[59],
                                 worst_day30=rec["acc_worst"].iloc[29]))
    per_day = pd.concat(per_day)
    per_day.to_csv(OUT / "obs_panels_K.csv", index=False, float_format="%.4f")
    summ = pd.DataFrame(summ)
    # information ratio: mean pairwise Delta^2 relative to M0 for the same schedule and day
    base = per_day[per_day["model"] == "M0 single level"].set_index(["design", "day"])["mean_D2"]
    for T in (7, 14, 30):
        r = per_day[per_day["day"] == T].set_index(["design", "day"])["mean_D2"]
        ratio = (r / base.reindex(r.index).values).droplevel("day")
        mm = per_day[per_day["day"] == T]["model"].values
        lut = {(d, m): v for (d, v), m in zip(ratio.items(), mm)}
        summ[f"info_ratio_day{T}"] = [lut.get((d, m), np.nan) for d, m in zip(summ["design"], summ["model"])]
    # site-days = K x days
    summ["K"] = summ["design"].str.extract(r"K=(\d+)").astype(int)
    for col in ("days_all_pairs_2sigma", "days_acc90", "days_acc95"):
        summ[col.replace("days", "site_days")] = summ[col] * summ["K"]
    summ.to_csv(OUT / "obs_panels_K_summary.csv", index=False, float_format="%.4f")
    pd.DataFrame(schedules).to_csv(OUT / "obs_panels_K_schedules.csv", index=False)
    with pd.option_context("display.width", 250):
        print(summ.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    for r in schedules:
        if r["day"] <= 3:
            print(r)

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), sharey=True)
    cols = {"M0 single level": "#7f8c8d", "M1 per-day level": "#1f4e79", "M2 RW level 0.1": "#2e86c1",
            "M2 RW level 0.3": "#85c1e9", "M3 RW 0.1 + AR(1) zones phi 0.98": "#c0392b",
            "M3 RW 0.1 + AR(1) zones phi 0.9": "#e67e22"}
    for ax, K in zip(axes, KS):
        for mname, d in per_day[per_day["design"] == f"K={K}"].groupby("model", sort=False):
            ax.plot(d["day"], d["acc_mean"], color=cols[mname], label=mname, lw=1.5)
        ax.axhline(0.95, color="k", ls=":", lw=1)
        ax.set_title(f"K = {K} sites per day (plant/inlet in each panel)", fontsize=10)
        ax.set_xlabel("days")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("P(correct zone), mean over zones")
    axes[0].legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(OUT / "obs_panels.png", dpi=150)


if __name__ == "__main__":
    main()
