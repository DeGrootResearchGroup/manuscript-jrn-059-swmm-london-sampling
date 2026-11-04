"""Per-site multiplicative bias b_c ~ N(0, sigma_b^2), persistent across days.

The model predicts concentration, ln C_c = ln(load_c) - ln Q_c, with the flow Q_c taken from the model
as known. Where the flow is not measured, an error in it (or any other site-specific offset) is the
same on every day at that site; b_c represents it.

Parameters [d (contrasts, one fewer than the zones), m, b_1..b_n (one per site), log k]. A composite at site c on any day has the row
[W_c H, 1, e_c, dlnC/dlnk] (e_c the unit vector of site c), so the bias is the same on every day
at that site and repeat days cannot average it away. Prior: log k as in greenway_design, and
b_c ~ N(0, sigma_b^2) (precision 1/sigma_b^2 on each bias). Zone sd = Cramer-Rao sd of each zone's
log f relative to the zone mean, from the Schur complement of F on the contrasts.

Check: integrating b out gives, for each site, the mean of its n_c composites with variance
sigma_c^2/n_c + sigma_b^2 (Gaussian marginal); the two give the same zone sd (asserted below).
The same marginal variance gives the hot-spot separation with the bias treated as nuisance
(greenway_design.discrimination with per-site variance v_c instead of sigma_c^2/n_c).

Cases: N1 sigma of the earlier noise estimates (0.35 plant and inlets, 0.74 upstream), from a
centred trend that included the date itself; N1 sigma now in config/params.yaml (0.61 / 0.83,
re-derived with the leave-one-out trend); and N1/PMMoV robust sigma re-derived with the
leave-one-out trend (0.75 / 1.31, scenarios/odm/noise_components_postswitch.csv; 0.48 / 1.02 in the
earlier estimates; mean of two replicates, no flow-bias term). sigma_b = 0, 0.1, 0.2, 0.3, with the
bias at every site ("all") or only upstream ("upstream": plant and inlet flows are measured at the
plant). Plans: all sites x 7, 30, 1000 days; the greedy hot-spot plan at 0.35 / 0.74 (rerun on the current W)
and at the current sigma (last row of scenarios/greenway/greedy_hotspot.csv).

Also: the greedy hot-spot search of greenway_design.main() rerun with the bias as nuisance
(separation from the marginal variance), for the site-days needed to separate every pair at 2 sigma.

Outputs: obs_site_bias.csv (summary), obs_site_bias_zones.csv (per-zone sd), obs_site_bias_greedy.csv,
obs_site_bias.png.
Run: python -W ignore scenarios/review/obs_site_bias.py
"""

import numpy as np
import pandas as pd

from obs_common import (GREEDY30, GREEDY_FILE, SIGMA_CURRENT, DK, greedy_hotspot, plan_label, H, IX, J, NAMES, CONTRASTS, NZ, OUT, REFS, SITES, ZONES, W, gd,
                        discrimination_v, hot_predictions, pairs_stats, schur, sd_summary, sigma_sites)

SIGMAS = {"N1 review (0.35/0.74)": sigma_sites(0.35, 0.74),
          "N1 current (%.2f/%.2f)" % SIGMA_CURRENT: sigma_sites(*SIGMA_CURRENT),
          "N1/PMMoV (0.75/1.31)": sigma_sites(0.75, 1.31)}
SIGMA_B = [0.0, 0.1, 0.2, 0.3]
n = len(SITES)
PLANS = {f"all {n} x {d} d": {i: d for i in range(n)} for d in (7, 30, 1000)}
PLANS[f"greedy hot-spot, 0.35/0.74 plan ({sum(GREEDY30.values())} site-days)"] = GREEDY30
PLANS[f"greedy hot-spot, current plan ({sum(GREEDY_FILE.values())} site-days)"] = GREEDY_FILE
UPSTREAM = np.array([s not in REFS for s in SITES])


def fisher_bias(counts, sigma, sb, biased):
    """Fisher information with explicit bias columns, order [d, m, b..., log k]."""
    E = np.eye(n)[:, biased]
    Ja = np.column_stack([J[:, :NZ + 1], E, J[:, -1]])
    F = gd.fisher(Ja, counts, sigma)  # adds the log k prior on the last column
    if sb > 0:
        F[NZ + 1:-1, NZ + 1:-1] += np.eye(E.shape[1]) / sb**2
    else:  # sigma_b = 0: biases fixed at zero (drop them)
        keep = [i for i in range(len(F)) if not (NZ + 1 <= i < len(F) - 1)]
        F = F[np.ix_(keep, keep)]
    return F


def marginal(counts, sigma, sb, biased):
    idx = sorted(counts)
    v = np.array([sigma[c] ** 2 / counts[c] + (sb**2 if biased[c] else 0.0) for c in idx])
    F = np.outer(gd.prior_row(J.shape[1]), gd.prior_row(J.shape[1])) + (J[idx].T / v) @ J[idx]
    return F, idx, v


def main() -> None:
    Y = hot_predictions()
    rows, zrows = [], []
    for slabel, sigma in SIGMAS.items():
        for where, biased in (("all", np.ones(n, bool)), ("upstream", UPSTREAM)):
            for sb in SIGMA_B:
                if where == "upstream" and sb == 0:
                    continue
                for plabel, counts in PLANS.items():
                    F = fisher_bias(counts, sigma, sb, biased)
                    sd = gd.zone_std(schur(F), H)
                    Fm, idx, v = marginal(counts, sigma, sb, biased)
                    sd_m = gd.zone_std(schur(Fm), H)
                    assert np.allclose(sd, sd_m, rtol=1e-6), (sd, sd_m)
                    if sb == 0:  # same as greenway_design.score / zone_std
                        Ds, rank, S = gd.score(Fm, NAMES, CONTRASTS, np.vstack([J[idx], gd.prior_row(J.shape[1])]))
                        assert np.allclose(gd.zone_std(S, H), sd)
                    D = discrimination_v(Y[idx], v)
                    mn, frac = pairs_stats(D)
                    med, mx = sd_summary(sd)
                    rows.append(dict(sigma=slabel, bias_at=where, sigma_b=sb, plan=plabel,
                                     site_days=sum(counts.values()), median_zone_sd=med, max_zone_sd=mx,
                                     min_separation=mn, pairs_separable=frac))
                    zrows += [dict(sigma=slabel, bias_at=where, sigma_b=sb, plan=plabel, zone=z, zone_sd=s)
                              for z, s in zip(ZONES, sd)]
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "obs_site_bias.csv", index=False, float_format="%.4f")
    pd.DataFrame(zrows).pivot_table(index=["sigma", "bias_at", "sigma_b", "plan"], columns="zone",
                                    values="zone_sd").to_csv(OUT / "obs_site_bias_zones.csv", float_format="%.4f")
    with pd.option_context("display.width", 200, "display.max_rows", 200):
        print(t.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    # Greedy hot-spot search with the bias as nuisance.
    g = []
    for slabel, sigma in SIGMAS.items():
        for sb in SIGMA_B:
            def sep(counts, sigma=sigma, sb=sb):
                _, idx, v = marginal(counts, sigma, sb, np.ones(n, bool))
                return discrimination_v(Y[idx], v)
            steps = greedy_hotspot(sigma, cap=150, sep_fn=sep)
            last = steps[-1]
            g.append(dict(sigma=slabel, sigma_b=sb, site_days=last["site_days"],
                          reached_all_pairs=last["pairs_separable"] == 1.0,
                          pairs_separable=last["pairs_separable"], min_separation=last["min_separation"],
                          distinct_sites=len(last["counts"]), plan=plan_label(last["counts"])))
    g = pd.DataFrame(g)
    g.to_csv(OUT / "obs_site_bias_greedy.csv", index=False, float_format="%.4f")
    print(g.drop(columns="plan").to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    # Figure: zone sd (median, max) against days at every site, N1 sigma, bias at all sites.
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    days = np.unique(np.round(np.logspace(0, 3, 25)).astype(int))
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharex=True)
    for sb, col in zip(SIGMA_B, ["#1f4e79", "#2e86c1", "#e67e22", "#c0392b"]):  # current sigma
        med, mx = [], []
        for d in days:
            F = fisher_bias({i: int(d) for i in range(n)}, sigma_sites(*SIGMA_CURRENT), sb, np.ones(n, bool))
            a, b = sd_summary(gd.zone_std(schur(F), H))
            med.append(a)
            mx.append(b)
        axes[0].plot(days, med, color=col, label=f"σ_b = {sb}")
        axes[1].plot(days, mx, color=col)
    for ax, ttl in zip(axes, ["median zone sd", "max zone sd (pass-through zones)"]):
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel(f"days at every one of the {len(SITES)} sites")
        ax.set_title(ttl, fontsize=10)
        ax.grid(alpha=0.3, which="both")
    axes[0].set_ylabel("sd of ln f_z (relative to zone mean)")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "obs_site_bias.png", dpi=150)


if __name__ == "__main__":
    main()
