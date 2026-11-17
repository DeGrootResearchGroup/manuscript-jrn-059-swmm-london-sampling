"""Left censoring at the limit of quantification (Tobit, left-censored log-normal).

Absolute composite concentration at site c (flow-proportional 24 h composite, gc/L):
    C_c = s * pi_bg * N_c * g_c / (Q_c * 86 400 000 L/m3/d)
  s      shedding rate, params.yaml shedding.s_rna_gc_per_infected_day (2e8 gc per infected person-day; LIT,
         clinical; WBE back-calculation ~2e10, so the prevalence attached to a concentration is uncertain x100);
  pi_bg  background prevalence (fraction infected), scenario;
  N_c    effective contributing population of site c: min over zones with W_cz > 0.01 of P_z / W_cz
         (P_z: 2021 DA zone population, scenarios/zones/zones_summary.csv; the min picks a zone that
         reaches c whole), times exp(dlnC/dlnk) for decay (1-4 %);
  g_c    = sum_z W_cz f_z, the prevalence multiplier (1 at uniform prevalence; hot spot: f = 5 in one zone);
  Q_c    mean flow at c, scenarios/greenway/sensitivities.npz Q_mean (m3/s).
Observation: y_c = ln C_c + e, e ~ N(0, sigma_c^2) (the design noise of config/params.yaml);
the composite value is reported only if y_c >= ln LOQ, otherwise "< LOQ" (censoring applied to the
composite as a whole; replicate-level non-detects and the ND process are not modelled).

LOQ (no LOQ in params.yaml), from the ODM file via scenarios/odm_noise.load() (sheets 6 and 7 only):
  L1 lowest quantified N1 replicate at GRWY or VICT, whole record (GRWY);
  L2 lowest quantified N1 replicate at GRWY or VICT, post-switch (2023-04-03 on; the design-sigma era);
  L3 1000 gc/L, a practical level: the lower quartile of the quantified replicates in samples that also
     have a non-detect replicate, post-switch (998.8 at GRWY, 994.2 at VICT). Non-detects in this record
     are not a sharp threshold (they also occur in samples whose other replicates are 1e3-1e4 gc/L),
     so L1 and L2 are lower bounds on the working LOQ.

Fisher information for the location of a left-censored normal, z = (ln LOQ - mean)/sigma:
    I = r(z) / sigma^2,  r(z) = 1 - Phi(z) + z phi(z) + phi(z)^2 / Phi(z)   (0 <= r <= 1),
sigma known. Each design row is weighted by r(z_c) at uniform background (local design), giving
zone sd; hot-spot separation uses the same weights (approximation).
Monte Carlo (greedy hot-spot plan, all sites x 7): hot spot x5 in each zone in turn, censored data,
classified by (a) the Tobit likelihood with the common level profiled (grid + parabolic refinement)
and (b) the design's Gaussian rule with non-detects replaced by ln(LOQ/2) (a common substitution).
Each prevalence, LOQ, plan, and hot-spot zone draws from its own generator (obs_common.obs_rng).

Printed checks: the effective populations of the sewers arriving at the plant (obs_common.ARRIVING)
against the plant's.

Reads: scenarios/greenway/sensitivities.npz, greedy_hotspot.csv, scenarios/zones/zones_summary.csv,
and the ODM workbook (data/odm/, through scenarios/odm_noise.load).
Writes (scenarios/robustness/): obs_censoring_sites.csv (concentrations, censoring probability, r by site
and scenario), obs_censoring.csv (zone sd, separation, Monte Carlo accuracy), obs_censoring.png.
Feeds the censoring values of the SI robustness section (make_paper_values.py, RobCens*).
Run: python -W ignore scenarios/robustness/obs_censoring.py (about a minute).
"""

import matplotlib
import numpy as np
import pandas as pd
from scipy.stats import norm

from obs_common import (ARRIVING, DK, GREEDY_HOT, GREEDY_LABEL, H, IX, J, OUT, REFS, ROOT, SIGMA, SITES, W, ZONES, gd,
                        hot_predictions, obs_rng, pairs_stats, schur, sd_summary)
from scenarios.odm_noise import load as odm_load

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

N_MC = 150
S_RNA = float(gd.PARAMS["shedding"]["s_rna_gc_per_infected_day"])
PREV = [1e-4, 5e-4, 2e-3, 1e-2]  # background prevalence scenarios
Q = np.load(ROOT / "scenarios" / "greenway" / "sensitivities.npz")
Q_MEAN = Q["Q_mean"][np.isfinite(Q[f"W_{gd.COMPOSITE}"]).all(axis=1)]  # same site filter as greenway_design.load


def loq_values():
    w = odm_load()
    n1 = w[w["siteID"].isin(["GRWY", "VICT"]) & (w["type"] == "covN1") & ~w["nd"]]
    post = n1[n1["date"] >= "2023-04-03"]
    i1, i2 = n1["value"].idxmin(), post["value"].idxmin()
    return {f"L1 lowest quantified, whole record ({n1.loc[i1, 'siteID']}) ": float(n1.loc[i1, "value"]),
            f"L2 lowest quantified, post-switch ({post.loc[i2, 'siteID']})": float(post.loc[i2, "value"]),
            "L3 practical (lower quartile in mixed-ND samples)": 1000.0}


def populations():
    P = pd.read_csv(ROOT / "scenarios" / "zones" / "zones_summary.csv", index_col="zone")["population"]
    P = P.reindex(ZONES).to_numpy()
    ratio = np.where(W > 0.01, P[None, :] / np.where(W > 0, W, np.nan), np.inf)
    return np.nanmin(ratio, axis=1) * np.exp(DK)


def r_info(z):
    Phi = norm.cdf(z)
    phi = norm.pdf(z)
    return 1 - Phi + z * phi + np.where(Phi > 1e-300, phi**2 / np.maximum(Phi, 1e-300), 0.0)


def tobit_classify(y, cens, a, sigma, lnL, Mu, m0):
    """y, cens: (N, R); a: (N,) log offsets; Mu: (N, NH). Profile the level m on a grid, refine
    parabolically. Returns the arg-max hypothesis per replicate."""
    grid = m0 + np.linspace(-4, 4, 41)
    NH = Mu.shape[1]
    best = np.full((NH, y.shape[1]), -np.inf)
    for i in range(NH):
        mean = (a + Mu[:, i])[:, None, None] + grid[None, :, None]  # (N, G, 1)
        zu = (y[:, None, :] - mean) / sigma[:, None, None]
        zc = (lnL - mean) / sigma[:, None, None]
        ll = np.where(cens[:, None, :], norm.logcdf(zc), -0.5 * zu**2).sum(axis=0)  # (G, R)
        k = np.clip(ll.argmax(axis=0), 1, len(grid) - 2)
        r = np.arange(ll.shape[1])
        l0, l1, l2 = ll[k - 1, r], ll[k, r], ll[k + 1, r]
        den = l0 - 2 * l1 + l2
        off = np.where(den < 0, 0.5 * (l0 - l2) / den, 0.0)
        best[i] = l1 - 0.25 * (l0 - l2) * off  # parabola maximum
    return best.argmax(axis=0)


def gauss_classify(y, sigma, Mu):
    w = 1 / sigma**2
    out = []
    for i in range(Mu.shape[1]):
        res = y - Mu[:, [i]]
        res = res - (w[:, None] * res).sum(0) / w.sum()
        out.append((w[:, None] * res**2).sum(0))
    return np.array(out).argmin(axis=0)


def main() -> None:
    loqs = loq_values()
    N = populations()
    a_site = np.log(S_RNA * N / (Q_MEAN * 86_400_000.0))  # ln concentration per unit prevalence
    Yhot = hot_predictions()
    n = len(SITES)
    plans = {GREEDY_LABEL: GREEDY_HOT, f"all {n} x 7 d": {i: 7 for i in range(n)}}

    site_rows = []
    for prev in PREV:
        lnC = a_site + np.log(prev)
        for lname, L in loqs.items():
            z = (np.log(L) - lnC) / SIGMA
            for c in range(n):
                site_rows.append(dict(prevalence=prev, loq=lname, loq_gc_L=L, site=SITES[c], N_eff=N[c],
                                      Q_m3s=Q_MEAN[c], conc_uniform_gc_L=np.exp(lnC[c]),
                                      p_censored=norm.cdf(z[c]), r_info=r_info(z[c])))
    sites = pd.DataFrame(site_rows)
    sites.to_csv(OUT / "obs_censoring_sites.csv", index=False, float_format="%.5g")
    print("effective population and concentration per 1 pct prevalence (s = %.1e):" % S_RNA)
    print(pd.DataFrame(dict(site=SITES, N_eff=N.round(0), Q_m3s=Q_MEAN.round(3),
                            conc_at_1pct=np.exp(a_site + np.log(0.01)).round(0))).to_string(index=False))
    print(f"sum of N_eff over the sewers arriving at the plant ({', '.join(ARRIVING)}):",
          round(float(sum(N[IX[s]] for s in ARRIVING))), " plant:", round(float(N[IX[SITES[0]]])))
    print({k: round(v, 2) for k, v in loqs.items()})

    upstream = np.array([s not in REFS for s in SITES])
    rows = []
    for i_prev, prev in enumerate(PREV):
        lnC = a_site + np.log(prev)
        m0 = np.log(prev)
        for i_loq, (lname, L) in enumerate([("no censoring", 0.0)] + list(loqs.items())):
            lnL = np.log(L) if L > 0 else -np.inf
            r = r_info((lnL - lnC) / SIGMA) if L > 0 else np.ones(n)
            sig_eff = SIGMA / np.sqrt(np.maximum(r, 1e-12))
            for i_plan, (pname, counts) in enumerate(plans.items()):
                F = gd.fisher(J, counts, sig_eff)
                med, mx = sd_summary(gd.zone_std(schur(F), H))
                mn, frac = pairs_stats(gd.discrimination(W, counts, sig_eff))
                idx = np.array([c for c, k in counts.items() for _ in range(k)])
                sig = SIGMA[idx]
                Mu = Yhot[idx]
                acc_t, acc_g, pc = [], [], []
                for i in range(len(ZONES)):
                    rng = obs_rng("censoring", i_prev, i_loq, i_plan, i)
                    y = (a_site[idx] + m0 + Mu[:, i])[:, None] + sig[:, None] * rng.standard_normal((len(idx), N_MC))
                    cens = y < lnL
                    pc.append(cens.mean())
                    acc_t.append((tobit_classify(np.where(cens, lnL, y), cens, a_site[idx], sig, lnL, Mu, m0) == i).mean())
                    ysub = np.where(cens, lnL - np.log(2), y) - a_site[idx][:, None]
                    acc_g.append((gauss_classify(ysub, sig, Mu) == i).mean())
                rows.append(dict(prevalence=prev, loq=lname, loq_gc_L=L, plan=pname,
                                 plant_conc_gc_L=np.exp(lnC[0]), upstream_conc_median=np.exp(np.median(lnC[upstream])),
                                 p_censored_mc=float(np.mean(pc)), mean_r=float(np.mean(r[idx])),
                                 median_zone_sd=med, max_zone_sd=mx, min_separation=mn, pairs_separable=frac,
                                 acc_tobit=float(np.mean(acc_t)), worst_tobit=float(np.min(acc_t)),
                                 acc_substitute=float(np.mean(acc_g)), worst_substitute=float(np.min(acc_g))))
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "obs_censoring.csv", index=False, float_format="%.4g")
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(t.to_string(index=False, float_format=lambda x: f"{x:.3g}"))

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    zz = np.linspace(-3, 3, 200)
    axes[0].plot(zz, r_info(zz), color="#1f4e79")
    axes[0].plot(zz, 1 - norm.cdf(zz), color="#7f8c8d", ls="--", label="fraction quantified")
    axes[0].set_xlabel("z = (ln LOQ − ln C) / σ")
    axes[0].set_ylabel("Tobit information / Gaussian")
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.3)
    for (lname, d), col in zip(t[t["plan"] == f"all {len(SITES)} x 7 d"].groupby("loq", sort=False),
                               ["#7f8c8d", "#2e86c1", "#e67e22", "#c0392b"]):
        axes[1].plot(d["prevalence"] * 100, d["acc_tobit"], "o-", color=col, label=lname.strip())
        axes[1].plot(d["prevalence"] * 100, d["acc_substitute"], "x:", color=col)
    axes[1].set_xscale("log")
    axes[1].set_xlabel("background prevalence, % (s = 2e8 gc/infected/day)")
    axes[1].set_ylabel(f"P(correct zone), all {len(SITES)} × 7")
    axes[1].set_title("o Tobit; x LOQ/2 substitution", fontsize=9)
    axes[1].legend(fontsize=6)
    axes[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "obs_censoring.png", dpi=150)


if __name__ == "__main__":
    main()
