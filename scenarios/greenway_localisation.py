"""Localisation of a single hot spot by simulation, adaptive sampling, a noise sweep, and the
population-only representation matrix (approach review, 2026-11-03, items 2, 3, 4 and 6).

Model, as in scenarios/greenway_design.py: hypothesis i is a hot spot in zone i, shedding HOT times
the other zones, so a 24 h composite at site c has ln C = level + ln(1 + (HOT - 1) W_c,i) + e, with
e ~ N(0, sigma_c^2) and sigma_c the plant or the upstream value (params.yaml noise). The level is
unknown and common to all samples of a campaign.

Classifier: the hypothesis with the smallest weighted residual sum of squares after removing the
weighted mean (the profiled level), i.e. maximum likelihood over the hypotheses, one per hypothesis zone of
scenarios/greenway_design.py.

1. Probability of correct localisation (Monte Carlo, N_REP replicates per true zone) for fixed
   plans: plant only, inlets, the greedy hot-spot plan at each step, and all candidate sites for
   1-14 days. Variants: Student-t errors with 3 degrees of freedom scaled to the same median
   absolute deviation, and background heterogeneity (every zone's log shedding offset by
   N(0, tau^2), tau = 0.3).
2. Adaptive sampling (scenarios/greenway_adaptive.py; approach review round 2): each day the plant
   and K different upstream sites, chosen from the posterior so far; the posterior has t errors, a
   background between zones, and an unknown hot-spot factor. Simulated under a realistic truth (t
   errors, background TAU, factor HOT), with stress tests, other analyses, and fixed plans analysed
   with the same posterior. The first version (Gaussian, factor known, no background, a site could
   be sampled twice a day) is the "naive" analysis.
3. Noise sweep: the greedy hot-spot plan length (all pairs separable at >= 2 sigma), the Monte Carlo
   accuracy of all sites x 7 days, and adaptive site-days, for several (sigma_plant, sigma_upstream).
4. Population-only W: each zone's share of the population upstream of each site (no hydraulics, no
   decay), against the transport W, and the design results with it.

Outputs (scenarios/greenway/): localisation_fixed.csv, localisation_confusion_<plan>.csv,
localisation_adaptive.csv, localisation_adaptive_stress.csv, localisation_fixed_robust.csv,
localisation_sigma_sweep.csv, localisation_incidence.csv.

Run: python scenarios/greenway_localisation.py
"""

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import scenarios.greenway_adaptive as ga  # noqa: E402
import scenarios.greenway_design as gd  # noqa: E402

OUT = gd.OUT
HOT, SEP = gd.HOT, gd.SEPARATION
N_REP, N_REP_ADAPT, N_REP_STRESS, TAU = 1000, 40, 20, 0.3
RNG = np.random.default_rng(20261103)


def site_sigma(sites, s_plant, s_up):
    return np.array([s_plant if s in gd.NOISE["plant_sites"] else s_up for s in sites])


def predictions(W):
    return np.log1p((HOT - 1.0) * W)  # (sites, zones): hypothesis i -> column i


def classify(y, Y, w):
    """y: (reps, samples) observations; Y: (samples, hyps) predictions; w: (samples,) weights.
    Returns the index of the best hypothesis per replicate."""
    r = y[:, :, None] - Y[None, :, :]  # (reps, samples, hyps)
    r -= (w[None, :, None] * r).sum(axis=1, keepdims=True) / w.sum()
    return np.argmin((w[None, :, None] * r**2).sum(axis=1), axis=1)


def accuracy(W, sigma, counts, n_rep=N_REP, errors="gauss", tau=0.0):
    idx = np.array([c for c, n in counts.items() for _ in range(n)])
    Yall = predictions(W)
    Y, s = Yall[idx], sigma[idx]
    w = 1.0 / s**2
    nz = W.shape[1]
    conf = np.zeros((nz, nz))
    for i in range(nz):
        mu = np.tile(Y[:, i], (n_rep, 1))
        if tau > 0:
            # Background heterogeneity: every zone's shedding offset by exp(N(0, tau^2)); recompute
            # the composite from the zone shares.
            off = np.exp(RNG.normal(0, tau, (n_rep, nz)))
            f = off.copy(); f[:, i] *= HOT
            mu = np.log((W[idx][None, :, :] * f[:, None, :]).sum(axis=2))
        if errors == "gauss":
            e = RNG.normal(size=mu.shape)
        else:  # Student-t, 3 df, scaled to the Gaussian's median absolute deviation
            e = RNG.standard_t(3, size=mu.shape) * (0.6745 / 0.7649)
        y = mu + e * s[None, :] + RNG.normal(0, 1.0, (n_rep, 1))  # arbitrary common level
        k = classify(y, Y, w)
        conf[i] = np.bincount(k, minlength=nz) / n_rep
    return conf


def greedy_hotspot(W, sigma, start, cap=80):
    """The greedy of greenway_design.main(): add the site-day that separates the most pairs, then
    the largest sum of min(D/SEP, 1), then the largest minimum separation. Returns the steps."""
    counts, steps = dict(start), []
    nz = W.shape[1]
    npairs = nz * (nz - 1)
    for _ in range(cap):
        best = None
        for c in range(len(W)):
            t = {**counts, c: counts.get(c, 0) + 1}
            D = gd.discrimination(W, t, sigma)
            off = D[~np.eye(nz, dtype=bool)]
            key = (int((off >= SEP).sum()), float(np.minimum(off / SEP, 1).sum()), float(off.min()))
            if best is None or key > best[0]:
                best = (key, c)
        counts[best[1]] = counts.get(best[1], 0) + 1
        steps.append((sum(counts.values()), dict(counts), best[0][0] / npairs))
        if best[0][0] == npairs:
            break
    return steps


def main() -> None:
    sites, zones, W, _ = gd.load()
    ix = {s: k for k, s in enumerate(sites)}
    sigma = site_sigma(sites, gd.NOISE["sigma_ln_plant"], gd.NOISE["sigma_ln_upstream"])
    plant = ix["WT6011"]
    inlets = [ix[s] for s in ("WT2203", "WT1420") if s in ix]
    upstream = [k for k in range(len(sites)) if k != plant]

    # 1. Fixed plans.
    hot = pd.read_csv(OUT / "greedy_hotspot.csv")
    plans = {"plant, 7 days": {plant: 7}, "inlets, 7 days each": {c: 7 for c in inlets}}
    for r in hot.itertuples():
        counts = {}
        for part in r.plan.split("; "):
            s, n = part.split("x"); counts[ix[s]] = int(n)
        plans[f"greedy hot-spot, {r.site_days} site-days"] = counts
    for n in (1, 2, 3, 5, 7, 10, 14):
        plans[f"all {len(sites)} sites, {n} days"] = {k: n for k in range(len(sites))}
    rows = []
    for name, counts in plans.items():
        conf = accuracy(W, sigma, counts)
        acc = np.diag(conf)
        row = dict(plan=name, site_days=sum(counts.values()), distinct_sites=len(counts),
                   correct_mean=acc.mean(), correct_min=acc.min(), worst_zone=zones[int(acc.argmin())])
        if name.startswith(("greedy hot-spot, 10 ", f"all {len(sites)} sites, 7")) or name == list(plans)[-8]:
            row["correct_mean_t3"] = np.diag(accuracy(W, sigma, counts, errors="t3")).mean()
            row["correct_mean_tau"] = np.diag(accuracy(W, sigma, counts, tau=TAU)).mean()
        rows.append(row)
        if name in ("inlets, 7 days each", list(plans)[-8], f"all {len(sites)} sites, 7 days"):
            tag = name.replace(" ", "_").replace(",", "")
            pd.DataFrame(conf, index=zones, columns=zones).to_csv(OUT / f"localisation_confusion_{tag}.csv",
                                                                  float_format="%.3f")
    fixed = pd.DataFrame(rows)
    fixed.to_csv(OUT / "localisation_fixed.csv", index=False, float_format="%.4f")
    print(fixed.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    # 2. Adaptive campaigns (scenarios/greenway_adaptive.py) with the robust posterior, under the
    # realistic truth: t errors at the fitted nu, a background of sd TAU between zones that persists
    # over the campaign, and a hot spot of factor HOT. Then stress tests (K = 2), the same data under
    # other analyses, and fixed plans analysed with the same posterior.
    plant_mask = np.array([s in gd.NOISE["plant_sites"] for s in sites])
    real = dict(tau=TAU)

    def campaign_row(label, K, n_rep, analysis="robust", null=False, **kw):
        rows = ga.run_campaigns(W, sigma, plant_mask, plant, upstream, K, n_rep, analysis=analysis, null=null,
                                seed=K, **kw)
        d = dict(case=label, K=K, analysis=analysis, **ga.summarise(rows))
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in d.items()}, flush=True)
        return d

    # Upstream analyses a day, up to every upstream site; seeds depend on K only (seed=K).
    arows = [campaign_row("realistic", K, N_REP_ADAPT, **real) for K in (*ga.K_SWEEP, len(upstream))]
    pd.DataFrame(arows).to_csv(OUT / "localisation_adaptive.csv", index=False, float_format="%.3f")
    stress = [
        campaign_row("ideal (Gaussian, no background)", 2, N_REP_STRESS, noise="gauss"),
        campaign_row("realistic + level moving daily 0.3", 2, N_REP_STRESS, level_sd=0.3, **real),
        campaign_row("background 0.5", 2, N_REP_STRESS, tau=0.5),
        *[campaign_row(f"hot-spot factor {k:g}", 2, N_REP_STRESS, kappa=k, **real) for k in (2.0, 3.0, 10.0)],
        campaign_row("no hot spot", 2, N_REP_STRESS, null=True, **real),
        campaign_row("two hot zones", 2, N_REP_STRESS, two_hot=True, **real),
        *[campaign_row("realistic", 2, N_REP_STRESS, analysis=a, **real)
          for a in ga.ANALYSES if a != "robust"],
        *[campaign_row("no hot spot", 2, N_REP_STRESS, analysis=a, null=True, **real)
          for a in ("naive", "robust + null 0.5")],
    ]
    pd.DataFrame(stress).to_csv(OUT / "localisation_adaptive_stress.csv", index=False, float_format="%.3f")
    frows = []
    fixed_plans = {f"greedy hot-spot, {int(hot.site_days.iloc[-1])} site-days": plans[list(plans)[-8]],
                   **{f"all {len(sites)} sites, {n} days": {k: n for k in range(len(sites))} for n in (3, 7, 14)}}
    for name, counts in fixed_plans.items():
        for analysis in ("naive", "robust"):
            res = np.array(ga.fixed_accuracy(W, sigma, plant_mask, counts, N_REP_ADAPT, analysis=analysis, **real))
            frows.append(dict(plan=name, site_days=sum(counts.values()), analysis=analysis, truth="realistic",
                              correct=res[:, 0].mean(), correct_min_zone=res[:, 0].min(),
                              correct_confident=res[:, 1].mean()))
            print(frows[-1], flush=True)
    pd.DataFrame(frows).to_csv(OUT / "localisation_fixed_robust.csv", index=False, float_format="%.3f")

    # 3. Noise sweep.
    # Upstream sigma swept with the plant at the measured plant/upstream ratio, plus the classical and
    # the N1/PMMoV estimates of the post-switch period.
    sp0, su0 = gd.NOISE["sigma_ln_plant"], gd.NOISE["sigma_ln_upstream"]
    nc = pd.read_csv(ROOT / "scenarios" / "odm" / "noise_components_postswitch.csv")
    def nsig(site, target, method):
        return float(nc[(nc.site == site) & (nc.target == target) & (nc.method == method) & (nc.subset == "all")]
                     .sigma_mean_two_reps.iloc[0])
    cases = [(f"upstream {su:.2f}" + (" (design)" if su == su0 else ""), round(su * sp0 / su0, 3), su)
             for su in (0.5, 0.65, su0, 1.0)]
    cases += [("classical", nsig("GRWY", "covN1", "classical"), nsig("VICT", "covN1", "classical")),
              ("N1/PMMoV", nsig("GRWY", "covN1/PMMoV", "robust"), nsig("VICT", "covN1/PMMoV", "robust"))]
    srows = []
    for label, sp, su in cases:
        s = site_sigma(sites, sp, su)
        steps = greedy_hotspot(W, s, {plant: 1})
        full = steps[-1]
        acc7 = np.diag(accuracy(W, s, {k: 7 for k in range(len(sites))}, n_rep=500)).mean()
        accg = np.diag(accuracy(W, s, full[1], n_rep=500)).mean()
        ad = ga.summarise(ga.run_campaigns(W, s, plant_mask, plant, upstream, 2, 10, seed=7, **real))
        srows.append(dict(noise=label, sigma_plant=sp, sigma_upstream=su, greedy_all_pairs_site_days=full[0],
                          greedy_all_pairs_reached=full[2] >= 1.0, greedy_correct=accg, all7_correct=acc7,
                          adaptive_K2_site_days_median=ad["site_days_median"], adaptive_K2_site_days_mean=ad["site_days_mean"],
                          adaptive_K2_correct=ad["correct"], adaptive_K2_inconclusive=ad["inconclusive"]))
        print(srows[-1])
    pd.DataFrame(srows).to_csv(OUT / "localisation_sigma_sweep.csv", index=False, float_format="%.3f")

    # 4. Population-only W: each zone's share of the population upstream of each site on the network
    # graph, flow splits shared by SWMM maximum link flow (scenarios/review/zoning_build.py), in the
    # site order of the transport W.
    zw = np.load(ROOT / "scenarios" / "review" / "zoning_W.npz", allow_pickle=True)
    key = next(k for k in zw.files if re.fullmatch(r"cur\d+\|current\d+\|split", k))  # names carry the counts
    order = [list(zw[f"sites|{key.split('|')[1]}"]).index(s) for s in sites]
    P = zw[key][order]
    steps = greedy_hotspot(P, sigma, {plant: 1})
    inc = dict(max_abs_W_minus_population=float(np.abs(W - P).max()),
               greedy_all_pairs_site_days_population=steps[-1][0],
               greedy_all_pairs_site_days_transport=int(hot.site_days.iloc[-1]),
               all7_correct_population=float(np.diag(accuracy(P, sigma, {k: 7 for k in range(len(sites))})).mean()),
               all7_correct_transport=float(fixed.loc[fixed.plan == f"all {len(sites)} sites, 7 days", "correct_mean"].iloc[0]))
    pd.DataFrame([inc]).to_csv(OUT / "localisation_incidence.csv", index=False, float_format="%.4f")
    print(inc)


if __name__ == "__main__":
    main()
