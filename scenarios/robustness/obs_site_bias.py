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

Cases: the N1 sigma of config/params.yaml (plant and the sewers sampled there, and upstream), and the
robust N1/PMMoV sigma of the same derivation (GRWY and VICT rows of
scenarios/odm/noise_components_postswitch.csv, mean of two replicates, rounded as params.yaml rounds
the N1 values; no flow-bias term). sigma_b = 0, 0.1, 0.2, 0.3, with the bias at every site ("all") or
only upstream ("upstream": plant and inlet flows are measured at the plant). Plans: all sites x 7, 30,
1000 days, and the greedy hot-spot plan (last row of scenarios/greenway/greedy_hotspot.csv).

Also: the greedy hot-spot search of greenway_design.main() rerun with the bias as nuisance
(separation from the marginal variance), for the site-days needed to separate every pair at 2 sigma.

Reads: scenarios/greenway/sensitivities.npz, greedy_hotspot.csv, and
scenarios/odm/noise_components_postswitch.csv.
Writes (scenarios/robustness/): obs_site_bias.csv (summary), obs_site_bias_zones.csv (per-zone sd),
obs_site_bias_greedy.csv, obs_site_bias.png.
Feeds the site-bias values of the SI robustness section (make_paper_values.py, RobBias* and RobFloor*).
Run: python -W ignore scenarios/robustness/obs_site_bias.py (about a minute).
"""

import matplotlib
import numpy as np
import pandas as pd

from obs_common import (CONTRASTS, GREEDY_HOT, H, J, NAMES, NZ, OUT, REFS, ROOT, SIGMA_PAIR, SITES, ZONES, discrimination_v,
                        gd, greedy_hotspot, hot_predictions, pairs_stats, plan_label, schur, sd_summary, sigma_sites)

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def pmmov_sigma() -> tuple[float, float]:
    """Robust N1/PMMoV sigma (mean of two replicates) at the plant (GRWY) and upstream (VICT), post-switch."""
    t = pd.read_csv(ROOT / "scenarios" / "odm" / "noise_components_postswitch.csv")
    t = t[(t.target == "covN1/PMMoV") & (t.method == "robust") & (t.subset == "all")].set_index("site")
    return round(float(t.loc["GRWY", "sigma_mean_two_reps"]), 2), round(float(t.loc["VICT", "sigma_mean_two_reps"]), 2)


SIGMAS = {"N1 (%.2f/%.2f)" % SIGMA_PAIR: sigma_sites(*SIGMA_PAIR),
          "N1/PMMoV (%.2f/%.2f)" % pmmov_sigma(): sigma_sites(*pmmov_sigma())}
SIGMA_B = [0.0, 0.1, 0.2, 0.3]
GREEDY_CAP = 150  # most site-days the greedy hot-spot search may add
n = len(SITES)
PLANS = {f"all {n} x {d} d": {i: d for i in range(n)} for d in (7, 30, 1000)}
PLANS[f"greedy hot-spot plan ({sum(GREEDY_HOT.values())} site-days)"] = GREEDY_HOT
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
            steps = greedy_hotspot(sigma, cap=GREEDY_CAP, sep_fn=sep)
            last = steps[-1]
            g.append(dict(sigma=slabel, sigma_b=sb, site_days=last["site_days"],
                          reached_all_pairs=last["pairs_separable"] == 1.0,
                          pairs_separable=last["pairs_separable"], min_separation=last["min_separation"],
                          distinct_sites=len(last["counts"]), plan=plan_label(last["counts"])))
    g = pd.DataFrame(g)
    g.to_csv(OUT / "obs_site_bias_greedy.csv", index=False, float_format="%.4f")
    print(g.drop(columns="plan").to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    # Figure: zone sd (median, max) against days at every site, N1 sigma, bias at all sites.
    days = np.unique(np.round(np.logspace(0, 3, 25)).astype(int))
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharex=True)
    for sb, col in zip(SIGMA_B, ["#1f4e79", "#2e86c1", "#e67e22", "#c0392b"]):  # N1 sigma
        med, mx = [], []
        for d in days:
            F = fisher_bias({i: int(d) for i in range(n)}, sigma_sites(*SIGMA_PAIR), sb, np.ones(n, bool))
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
