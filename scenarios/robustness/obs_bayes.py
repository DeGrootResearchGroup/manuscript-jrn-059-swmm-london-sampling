"""Bayesian D and A criteria with a weak prior on the zone contrasts.

Prior: ln f_z = m + u_z, u_z ~ N(0, tau^2) independent, tau = 0.5 and 1.0. With H the orthonormal
contrast basis of greenway_design (d = H^T u), the contrasts get the prior d ~ N(0, tau^2 I_(n-1)),
with n the number of hypothesis zones;
m stays flat and log k keeps its design prior. Posterior precision of the contrasts:
P = S + I / tau^2, with S the Schur complement of the plan's Fisher matrix (greenway_design.fisher)
on the contrasts.
  Bayesian D:  BD = log det(I + tau^2 S) = log det P - log det(prior precision); 0 with no data,
               twice the expected information gain (nats) of the linear-Gaussian model.
  Bayesian A:  A = mean over the n zones of the posterior variance of ln f_z - mean (H P^-1 H^T);
               the prior value is tau^2 (n-1)/n. Reported also as rms zone sd = sqrt(A).
  Directions identified (statistical rank): eigen-directions of the contrasts whose posterior sd
               is at most half the prior sd, i.e. eigenvalues of tau^2 S >= 3.
Both are finite for every plan, including the plant alone.

Greedy Bayesian-A: one site-day at a time, WT6011 forced first (as in the Ds greedy), the
candidate that most lowers A; 60 site-days. Greedy Bayesian-D likewise (largest BD). Compared with the Ds greedy of greenway_design.main()
(reimplemented to run to 60 site-days; it reproduces scenarios/greenway/greedy.csv) and the
greedy hot-spot path, all scored on the same criteria.

Checks (asserted): the standard plans reproduce the Ds of scenarios/greenway/plans.csv, the Ds greedy
reproduces greedy.csv, and the greedy hot-spot path reproduces greedy_hotspot.csv.

Reads: scenarios/greenway/sensitivities.npz, plans.csv, greedy.csv, and greedy_hotspot.csv.
Writes (scenarios/robustness/): obs_bayes_plans.csv, obs_bayes_greedy.csv, obs_bayes_greedy.png.
Not used by the paper; a check that the design conclusions hold under Bayesian criteria.
Run: python -W ignore scenarios/robustness/obs_bayes.py (under a minute).
"""

import matplotlib
import numpy as np
import pandas as pd

from obs_common import (CONTRASTS, GW, H, IX, J, NAMES, NZ, OUT, OUTLET, SIGMA, SITES, W, gd, greedy_hotspot, menu,
                        pairs_stats, schur, sd_summary)

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

TAUS = [0.5, 1.0]
N_STEPS = 60


def bayes(F, tau):
    S = schur(F)
    P = S + np.eye(NZ) / tau**2
    cov = H @ np.linalg.inv(P) @ H.T
    zv = np.clip(np.diag(cov), 0, None)
    lam = np.linalg.eigvalsh(tau**2 * (S + S.T) / 2)
    return dict(BD=float(np.linalg.slogdet(np.eye(NZ) + tau**2 * S)[1]), A=float(zv.mean()),
                rms_sd=float(np.sqrt(zv.mean())), med_sd=float(np.median(np.sqrt(zv))),
                max_sd=float(np.sqrt(zv.max())), identified=int((lam >= 3).sum()))


def evaluate(counts, J_=J, W_=W):
    F = gd.fisher(J_, counts, SIGMA)
    Ds, rank, S = gd.score(F, NAMES, CONTRASTS, np.vstack([J_[sorted(counts)], gd.prior_row(J_.shape[1])]))
    sd = gd.zone_std(S, H) if rank == NZ else np.full(NZ + 1, np.nan)
    med, mx = sd_summary(sd)
    mn, frac = pairs_stats(gd.discrimination(W_, counts, SIGMA))
    row = dict(site_days=sum(counts.values()), distinct_sites=len(counts), rank=rank, Ds=Ds,
               cr_median_zone_sd=med, cr_max_zone_sd=mx, min_separation=mn, pairs_separable=frac)
    for tau in TAUS:
        for k, v in bayes(F, tau).items():
            row[f"{k}_tau{tau}"] = v
    return row


def ds_greedy():
    counts, path = {IX[OUTLET]: 1}, [dict({IX[OUTLET]: 1})]
    for _ in range(N_STEPS - 1):
        best = None
        for c in range(len(SITES)):
            trial = {**counts, c: counts.get(c, 0) + 1}
            F = gd.fisher(J, trial, SIGMA)
            Ds, rank, _ = gd.score(F, NAMES, CONTRASTS, np.vstack([J[sorted(trial)], gd.prior_row(J.shape[1])]))
            key = (rank, Ds if np.isfinite(Ds) else -np.inf, np.linalg.slogdet(F + 1e-9 * np.eye(len(F)))[1])
            if best is None or key > best[0]:
                best = (key, c)
        counts[best[1]] = counts.get(best[1], 0) + 1
        path.append(dict(counts))
    return path


def a_greedy(tau, crit="A"):
    sign = 1.0 if crit == "A" else -1.0  # minimize A, maximize BD
    counts, path = {IX[OUTLET]: 1}, [dict({IX[OUTLET]: 1})]
    for _ in range(N_STEPS - 1):
        best = min(((sign * bayes(gd.fisher(J, {**counts, c: counts.get(c, 0) + 1}, SIGMA), tau)[crit], c)
                    for c in range(len(SITES))))
        counts[best[1]] = counts.get(best[1], 0) + 1
        path.append(dict(counts))
    return path


def added(path):
    out = [SITES[next(iter(path[0]))]]
    for a, b in zip(path, path[1:]):
        out.append(next(SITES[c] for c in b if b[c] != a.get(c, 0)))
    return out


def main() -> None:
    # Standard plans (rows of plans.csv).
    plans = menu()
    rows = [dict(plan=k, **evaluate(v)) for k, v in plans.items()]
    # The other composite type at the same plans, as in greenway_design.main().
    other = "flow" if gd.COMPOSITE == "time" else "time"
    _, _, W_o, dk_o = gd.load(other)
    J_o, _ = gd.rows(W_o, dk_o)
    for k in ("inlets, 7 days each", f"all {len(SITES)} sites, 7 days"):
        rows.append(dict(plan=k + f" ({other}-prop.)", **evaluate(plans[k], J_o, W_o)))
    t = pd.DataFrame(rows)
    ref = pd.read_csv(GW / "plans.csv")
    assert np.allclose(t["Ds"].replace(-np.inf, np.nan).fillna(-1), ref["Ds"].replace(-np.inf, np.nan).fillna(-1),
                       atol=1e-3)
    t.to_csv(OUT / "obs_bayes_plans.csv", index=False, float_format="%.4f")
    cols = ["plan", "site_days", "rank", "Ds", "cr_median_zone_sd"] + [
        f"{k}_tau{tau}" for tau in TAUS for k in ("BD", "rms_sd", "max_sd", "identified")]
    print(t[cols].to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    # Greedy paths.
    paths = {"Ds greedy": ds_greedy(), **{f"Bayes-A greedy (tau={tau})": a_greedy(tau) for tau in TAUS},
             **{f"Bayes-D greedy (tau={tau})": a_greedy(tau, "BD") for tau in TAUS}}
    ref = pd.read_csv(GW / "greedy.csv")
    assert added(paths["Ds greedy"])[1:len(ref) + 1] == [p.split("+")[1] for p in ref["plan"]]
    hot = [st["added"] for st in greedy_hotspot(SIGMA, cap=150)]
    assert hot == list(pd.read_csv(GW / "greedy_hotspot.csv")["added"])
    hp, c = [{IX[OUTLET]: 1}], {IX[OUTLET]: 1}
    for s in hot:
        c = {**c, IX[s]: c.get(IX[s], 0) + 1}
        hp.append(dict(c))
    paths["hot-spot greedy"] = hp
    g = []
    for name, path in paths.items():
        for counts, a in zip(path, added(path)):
            g.append(dict(path=name, added=a, **evaluate(counts)))
    g = pd.DataFrame(g)
    g.to_csv(OUT / "obs_bayes_greedy.csv", index=False, float_format="%.4f")
    sel = g[g["site_days"].isin([1, 2, 3, 5, 10, 13, 14, 20, 30, 45, 60])]
    print(sel[["path", "site_days", "distinct_sites", "rank", "Ds", "rms_sd_tau0.5", "rms_sd_tau1.0",
               "identified_tau1.0", "pairs_separable", "min_separation"]].to_string(
        index=False, float_format=lambda x: f"{x:.3f}"))
    for name, path in paths.items():
        print(name, "first 14:", ", ".join(added(path)[:14]))

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    cols = {"Ds greedy": "#1f4e79", "Bayes-A greedy (tau=0.5)": "#e67e22", "Bayes-A greedy (tau=1.0)": "#c0392b",
            "Bayes-D greedy (tau=0.5)": "#27ae60", "Bayes-D greedy (tau=1.0)": "#8e44ad",
            "hot-spot greedy": "#7f8c8d"}
    for name, d in g.groupby("path", sort=False):
        for ax, y in zip(axes, ["rms_sd_tau0.5", "rms_sd_tau1.0", "pairs_separable"]):
            ax.plot(d["site_days"], d[y], color=cols[name], label=name, lw=1.6)
    for ax, ttl in zip(axes, ["rms posterior zone sd, τ = 0.5", "rms posterior zone sd, τ = 1.0",
                              "pairs separable at 2σ (hot spot ×5)"]):
        ax.set_title(ttl, fontsize=10)
        ax.set_xlabel("site-days")
        ax.grid(alpha=0.3)
    n_zones = NZ + 1  # NZ counts the contrasts, one fewer than the zones
    axes[0].axhline(0.5 * np.sqrt((n_zones - 1) / n_zones), color="k", ls=":", lw=1)
    axes[1].axhline(1.0 * np.sqrt((n_zones - 1) / n_zones), color="k", ls=":", lw=1)
    axes[2].legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(OUT / "obs_bayes_greedy.png", dpi=150)


if __name__ == "__main__":
    main()
