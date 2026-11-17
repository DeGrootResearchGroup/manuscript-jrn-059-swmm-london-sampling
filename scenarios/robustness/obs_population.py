"""Population-allocation uncertainty as a prior on zone loads.

Zone load = P_z f_z (population x per-capita intensity). At linear order W_cz is proportional to
P_z f_z, so the data identify the load contrasts ln(P_z f_z) - mean; an error e_z in ln P_z passes
one-for-one into the per-capita contrast ln f_z = ln load_z - ln P_z. With e ~ N(0, tau_P^2 I):
    per-capita zone sd = sqrt(load zone sd^2 + tau_P^2 (1 - 1/n)),
with n the number of hypothesis zones, the load zone sd being greenway_design.zone_std (unchanged
by e). The floor as days -> infinity is tau_P sqrt((n-1)/n).

tau_P from the difference between two allocations of the 2021 census on the model network and
zones: the paper's, by dissemination block (DB), and the same swmmbuilder rule
(hydraulics.greenway_data.allocate) applied to the dissemination areas (DAs) of
data/census/da_2021_cd3539.gpkg. A DA counts as residential (the rule's `sewered` flag, for a
polygon with no pipe within the distance) when at least half its people live in residential blocks.
delta_z = ln(share_DB / share_DA) over the n hypothesis zones, centred:
  tau_hi = sd(delta)           (the DA allocation has the whole error, DB is truth);
  tau_lo = sd(delta)/sqrt(2)   (both allocations equally uncertain);
  tau_rob = 1.4826 MAD(delta)  (robust to one or two zones with a large change).

Hot-spot separation with e as a persistent nuisance (same e on every day): the plan's site means
have covariance V = diag(sigma_c^2/n_c) + tau_P^2 G G', G = W (linearized at uniform intensity),
and the separation of hypotheses i, j is the GLS norm of the difference of their predictions after
removing the common level (as greenway_design.discrimination when tau_P = 0).
Monte Carlo (hot spot x5 in each zone; truth: loads multiplied by exp(e_z), e drawn once per
replicate, predictions ln(sum_z W_cz exp(e_z) f_z) exact): (a) the design classifier, which ignores e;
(b) the GLS classifier with V. Each plan, tau, and hot-spot zone draws from its own generator
(obs_common.obs_rng).

Reads: scenarios/greenway/sensitivities.npz, greedy_hotspot.csv, scenarios/zones/zones_proposed.csv,
data/census/da_2021_cd3539.gpkg, and the network and census blocks through hydraulics/greenway_data.py.
Writes (scenarios/robustness/): obs_population.csv, obs_population_tau.csv (zone populations under both
allocations, delta, and the three tau values).
Feeds the population-allocation values of the SI robustness section (make_paper_values.py, RobPop*).
Run: python -W ignore scenarios/robustness/obs_population.py (under a minute).
"""

import geopandas as gpd
import numpy as np
import pandas as pd

from obs_common import (GREEDY_HOT, GREEDY_LABEL, H, J, OUT, ROOT, SIGMA, SITES, W, ZONES, gd, hot_predictions, obs_rng,
                        pairs_stats, schur, sd_summary)
import hydraulics.greenway_data as bg  # noqa: E402 (obs_common puts the repository root on sys.path)

N_MC = 300


def zone_populations() -> pd.DataFrame:
    """People of each zone under the block (DB) and DA allocations, same rule, model network and zones."""
    net = bg.load_network(lambda m: None)
    sub = net.catchment(bg.OUTLET)
    db = bg.blocks(net)
    da = gpd.read_file(ROOT / "data" / "census" / "da_2021_cd3539.gpkg").set_index("id").to_crs(db.crs)
    da["population"] = pd.to_numeric(da["pop"], errors="coerce").fillna(0)
    res = (db.assign(rp=db["population"].where(db["residential"], 0))
           .groupby(db["parent"].astype(str))[["population", "rp"]].sum())
    da["residential"] = (res["rp"] >= 0.5 * res["population"]).reindex(da.index.astype(str), fill_value=False).to_numpy()
    zones = pd.read_csv(ROOT / "scenarios" / "zones" / "zones_proposed.csv", index_col="node")["zone"]
    t = {}
    for name, poly in (("population_db", db), ("population_da", da)):
        p = pd.Series(bg.allocate(net, poly).within(sub))
        t[name] = p.groupby(zones.reindex(p.index).fillna("rest")).sum()
    return pd.DataFrame(t).rename_axis("zone")


def tau_values():
    # The hypothesis zones only: rest is among them when it is not negligible (greenway_design.REST_MIN).
    p = zone_populations().reindex(ZONES)
    p["share_db"] = p["population_db"] / p["population_db"].sum()
    p["share_da"] = p["population_da"] / p["population_da"].sum()
    delta = np.log(p["share_db"] / p["share_da"])
    delta = delta - delta.mean()
    sd = float(delta.std(ddof=1))
    rob = float(1.4826 * np.median(np.abs(delta - np.median(delta))))
    return p, delta, {"tau_lo = sd/sqrt2": sd / np.sqrt(2), "tau_rob = robust sd": rob, "tau_hi = sd": sd}


def gls_separation(Y, v, G, tau):
    V = np.diag(v) + tau**2 * G @ G.T
    Vi = np.linalg.inv(V)
    one = np.ones((len(v), 1))
    P = Vi - Vi @ one @ one.T @ Vi / (one.T @ Vi @ one).item()
    M = Y.T @ P @ Y
    d = np.diag(M)
    return np.sqrt(np.clip(d[:, None] + d[None, :] - 2 * M, 0, None)), P


def classify(y, Y, P):
    B = Y.T @ P
    return (-2 * B @ y + np.diag(B @ Y)[:, None]).argmin(axis=0)


def main() -> None:
    pops, delta, taus = tau_values()
    pops.assign(delta_ln_share=delta).assign(**taus).reset_index().to_csv(
        OUT / "obs_population_tau.csv", index=False, float_format="%.4f")
    print(delta.round(3).to_dict())
    print({k: round(v, 3) for k, v in taus.items()})

    n = len(SITES)
    plans = {GREEDY_LABEL: GREEDY_HOT, **{f"all {n} x {k} d": {i: k for i in range(n)} for k in (7, 30, 1000)}}
    Yall = hot_predictions()
    rows = []
    for i_plan, (pname, counts) in enumerate(plans.items()):
        idx = sorted(counts)
        v = np.array([SIGMA[c] ** 2 / counts[c] for c in idx])
        F = gd.fisher(J, counts, SIGMA)
        sd_load = gd.zone_std(schur(F), H)
        Y = Yall[idx]
        D0, P0 = gls_separation(Y, v, W[idx], 0.0)
        for i_tau, (tname, tau) in enumerate([("none", 0.0)] + list(taus.items())):
            sd_pc = np.sqrt(sd_load**2 + tau**2 * (1 - 1 / len(ZONES)))
            D, P = gls_separation(Y, v, W[idx], tau)
            mn, frac = pairs_stats(D)
            acc_a, acc_b = [], []
            for i in range(len(ZONES)):
                rng = obs_rng("population", i_plan, i_tau, i)
                e = tau * rng.standard_normal((len(ZONES), N_MC))
                f = np.ones((len(ZONES), 1)) * np.exp(e)
                f[i] *= gd.HOT
                mean = np.log(W[idx] @ f)  # (sites, R), exact nonlinear, population error included
                y = mean + np.sqrt(v)[:, None] * rng.standard_normal(mean.shape)
                acc_a.append((classify(y, Y, P0) == i).mean())
                acc_b.append((classify(y, Y, P) == i).mean())
            med_l, mx_l = sd_summary(sd_load)
            med_p, mx_p = sd_summary(sd_pc)
            rows.append(dict(plan=pname, site_days=sum(counts.values()), tau=tname, tau_value=tau,
                             load_median_sd=med_l, load_max_sd=mx_l, percap_median_sd=med_p, percap_max_sd=mx_p,
                             min_separation=mn, pairs_separable=frac, acc_design_rule=np.mean(acc_a),
                             worst_design_rule=np.min(acc_a), acc_gls_rule=np.mean(acc_b),
                             worst_gls_rule=np.min(acc_b)))
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "obs_population.csv", index=False, float_format="%.4f")
    with pd.option_context("display.width", 250):
        print(t.to_string(index=False, float_format=lambda x: f"{x:.3f}"))


if __name__ == "__main__":
    main()
