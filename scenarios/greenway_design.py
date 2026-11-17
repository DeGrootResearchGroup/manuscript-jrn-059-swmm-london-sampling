"""Sampling-plan design on the Greenway model from the composite sensitivities
(scenarios/greenway_sensitivities.py). Criterion: Ds on the zone contrasts, with the shedding rate s
unknown.

Parameters (log space): zone shedding rates per person log(s f_z) = m + (H d)_z for the hypothesis zones (one per zone, and rest when it is not negligible), with H an
orthonormal basis of the contrasts (columns orthogonal to 1) and d the contrasts (one fewer than the zones); m is the overall level and
absorbs log s (f and s only appear as s f); a negligible rest zone (below REST_MIN) sits at the level m. Nuisance:
m and log k. One 24 h composite at site c gives the row
    J_c = [W_c[zones] H, 1, dlogC_c/dlogk]
(sum_z W_c,z = 1 gives the m column) and F_c = J_c^T J_c / sigma_c^2, with sigma_c the composite
noise at site c (params.yaml noise: the plant value at the plant and at its three inlets, which
each drain a large share of the catchment, and the sewershed value
upstream). Composites on different days
are independent with the same row (the hydraulics repeat daily), so a plan's information is
F = sum_c n_c F_c, n_c = days sampled at c.

Prior: log k ~ N(log k0, K_PRIOR^2) (decay changes the signal by only 1-5 %, so the
data can't estimate k, and with no prior k contaminates the contrasts). It adds 1/K_PRIOR^2 to F's
log k entry, i.e. one pseudo-observation row.

Score: aquakin.design_criterion(F, "D", subset=contrasts) (Ds, larger is better; -inf when the plan
can't separate every contrast). Since repeat days add no new direction, a plan needs at least as
many distinct samples as contrasts + m + k (one more than the hypothesis zones) for a finite Ds.

Greedy plan: add one site-day at a time, choosing the candidate that most increases the rank of
F's contrast block and then Ds (log det is submodular once full rank).

Hypothesis discrimination: hot spot = zone i at HOT x the others (HOT is a placeholder).
Predicted log composites y_i(c) = log(1 + (HOT - 1) W_c,i) up to the unknown level; the
separation of hypotheses i and j is the norm of y_i - y_j over the plan's samples, after removing
the best common shift, in units of each sample's sigma: with weights w = 1/sigma_c^2, the
separation is sqrt(sum w (d - d_w)^2), where d_w is the weighted mean of the differences d (each
day counted). With equal sigma this is the norm of the centred differences over sigma.
Separation >= 2 is the threshold used here for "distinguishable" (about a 2-sigma difference).

Outputs: scenarios/greenway/plans.csv, greedy.csv, and discrimination_<plan>.csv.
"""

import sys
from pathlib import Path

import numpy as np
# aquakin first: it enables JAX 64-bit mode, which must be set before JAX is used.
from aquakin.integrate.experiment_design import _criterion, _subset_indices
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import pandas as pd
from scipy.linalg import null_space

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scenarios.common import INLETS, PLANT, REST_MIN  # noqa: E402
from transport.kinetics import load_params  # noqa: E402

OUT = ROOT / "scenarios" / "greenway"
SEPARATION = 2.0
GREEDY_DAYS_PER_SITE = 3  # the D_s greedy plan runs to this many site-days per candidate site
GREEDY_RIDGE = 1e-9  # ridge added to F for the log-determinant that breaks ties between rank-deficient plans
HOT_CAP = 120  # most site-days of the greedy hot-spot plan; it stops as soon as every pair is separable


def load(mode: str | None = None):
    mode = mode or COMPOSITE
    d = np.load(OUT / "sensitivities.npz")
    sites, zones = list(d["sites"]), list(d["zones"])
    W, dk = d[f"W_{mode}"], d[f"dk_{mode}"]
    rest_share = W[sites.index(PLANT), zones.index("rest")] if "rest" in zones else 0.0
    z = [i for i, n in enumerate(zones) if n != "rest" or rest_share >= REST_MIN]
    ok = np.isfinite(W).all(axis=1)  # a site that receives no zone flow carries no signal
    return [s for s, k in zip(sites, ok) if k], [zones[i] for i in z], W[ok][:, z], dk[ok]


def rows(W: np.ndarray, dk: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    H = null_space(np.ones((1, W.shape[1])))  # (n_z, n_z - 1), orthonormal
    J = np.column_stack([W @ H, np.ones(len(W)), dk])
    return J, H


def prior_row(n_params: int) -> np.ndarray:
    """Pseudo-observation of log k (last parameter), in Fisher units (its outer product is the prior)."""
    r = np.zeros(n_params)
    r[-1] = 1.0 / K_PRIOR
    return r


def fisher(J: np.ndarray, counts: dict[int, int], sigma: np.ndarray) -> np.ndarray:
    F = np.outer(prior_row(J.shape[1]), prior_row(J.shape[1]))
    for c, n in counts.items():
        F += n * np.outer(J[c], J[c]) / sigma[c] ** 2
    return F


def _rank(A: np.ndarray, rtol: float = 1e-4) -> int:
    """Numerical rank. rtol was 1e-8 until 2026-11-03: the plant row is the flow-weighted mix of the
    two inlet rows to 6e-6 (a mass balance), and at 1e-8 that operator residual counted as a direction.
    Genuine directions here have singular values above 1e-2."""
    sv = np.linalg.svd(A, compute_uv=False)
    return int((sv > rtol * sv[0]).sum()) if len(sv) and sv[0] > 0 else 0


_DS = {}


def design_D(F, names, contrasts) -> float:
    """aquakin.design_criterion(F, "D", subset=contrasts, names=names), the same function (aquakin's _criterion)
    compiled once per (names, contrasts). The eager call dispatches some 30 small JAX operations (about 5 ms); the
    compiled one takes about 0.1 ms and returns bit-identical values (checked on every greedy step of
    equity_alternatives.py)."""
    key = (tuple(names), tuple(contrasts))
    f = _DS.get(key)
    if f is None:
        sub, nui = _subset_indices(list(names), list(contrasts))
        f = _DS[key] = jax.jit(lambda M: _criterion(M, "D", sub, nui))
    return float(f(jnp.asarray(F, dtype=float)))


def score(F, names, contrasts, J_plan):
    """Ds, the number of contrast directions the plan identifies (rank of its distinct rows minus
    the rank of their nuisance columns), and the Schur complement."""
    nz = len(contrasts)
    rank = _rank(J_plan) - _rank(J_plan[:, nz:])
    Ds = design_D(F, names, contrasts) if rank == nz else -np.inf
    S = F[:nz, :nz] - F[:nz, nz:] @ np.linalg.pinv(F[nz:, nz:]) @ F[nz:, :nz]
    return Ds, rank, S


def zone_std(S: np.ndarray, H: np.ndarray) -> np.ndarray:
    """Cramer-Rao std of each zone's log f relative to the zone mean (NaN if not identifiable)."""
    try:
        cov = H @ np.linalg.inv(S) @ H.T
    except np.linalg.LinAlgError:
        return np.full(H.shape[0], np.nan)
    return np.sqrt(np.clip(np.diag(cov), 0, None))


def discrimination(W: np.ndarray, counts: dict[int, int], sigma: np.ndarray) -> np.ndarray:
    idx = [c for c, n in counts.items() for _ in range(n)]
    Y = np.log1p((HOT - 1.0) * W[idx])  # (samples, zones)
    w = 1.0 / sigma[idx] ** 2  # (samples,)
    nz = W.shape[1]
    D = np.zeros((nz, nz))
    for i in range(nz):
        diff = Y[:, [i]] - Y
        diff -= (w[:, None] * diff).sum(axis=0) / w.sum()  # remove the unknown common level (weighted)
        D[i] = np.sqrt((w[:, None] * diff**2).sum(axis=0))
    return D


PARAMS = load_params()
NOISE = PARAMS["noise"]
COMPOSITE = PARAMS["design"]["composite"]  # "time" or "flow": the 24 h composite of the design
K_PRIOR = PARAMS["design"]["k_prior_sigma_ln"]
HOT = PARAMS["design"]["hot_spot_factor"]


def site_sigma(sites, s_plant=None, s_up=None) -> np.ndarray:
    """Noise sd of each site: the plant value at the plant and the sewers arriving at it (params.yaml
    noise.plant_sites), the upstream value elsewhere; by default the values of params.yaml."""
    s_plant = NOISE["sigma_ln_plant"] if s_plant is None else s_plant
    s_up = NOISE["sigma_ln_upstream"] if s_up is None else s_up
    return np.array([s_plant if s in NOISE["plant_sites"] else s_up for s in sites])


def setup():
    """The sites, hypothesis zones, representation fractions, noise, and plant of every simulation:
    (sites, zones, W, sigma, plant index, upstream site indices, plant_mask), plant_mask marking the
    sites whose flow the plant measures."""
    sites, zones, W, _ = load()
    sigma = site_sigma(sites)
    plant = sites.index(PLANT)
    upstream = [k for k in range(len(sites)) if k != plant]
    plant_mask = np.array([s in NOISE["plant_sites"] for s in sites])
    return sites, list(zones), W, sigma, plant, upstream, plant_mask


def main(out: Path | None = None) -> None:
    """out: folder holding sensitivities.npz and receiving the outputs (default scenarios/greenway)."""
    global OUT
    OUT = Path(out) if out else OUT
    sites, zones, W, dk = load()
    sigma = site_sigma(sites)
    J, H = rows(W, dk)
    contrasts = [f"d{i + 1:02d}" for i in range(len(zones) - 1)]
    names = contrasts + ["m", "log_k"]
    ix = {s: i for i, s in enumerate(sites)}
    outlet = sites[0]
    inlets = [s for s in INLETS if s in ix]

    def summarise(label, counts, W_=W, J_=J):
        F = fisher(J_, counts, sigma)
        Ds, rank, S = score(F, names, contrasts, np.vstack([J_[sorted(counts)], prior_row(J_.shape[1])]))
        D = discrimination(W_, counts, sigma)
        off = D[~np.eye(len(D), dtype=bool)]
        sd = zone_std(S, H) if rank == len(contrasts) else np.full(len(zones), np.nan)
        return dict(plan=label, site_days=sum(counts.values()), distinct_sites=len(counts), rank=rank, Ds=Ds,
                    median_zone_sd=np.nanmedian(sd) if np.isfinite(sd).any() else np.nan,
                    max_zone_sd=np.nanmax(sd) if np.isfinite(sd).any() else np.nan,
                    min_separation=off.min(), pairs_separable=float((off >= SEPARATION).mean())), D, sd

    menu = {
        "WWTP, 1 day": {ix[outlet]: 1},
        "WWTP, 7 days": {ix[outlet]: 7},
        "inlets, 1 day each": {ix[s]: 1 for s in inlets},
        "inlets, 7 days each": {ix[s]: 7 for s in inlets},
        "WWTP + inlets, 7 days": {**{ix[outlet]: 7}, **{ix[s]: 7 for s in inlets}},
        f"all {len(sites)} sites, 1 day": {i: 1 for i in range(len(sites))},
        f"all {len(sites)} sites, 7 days": {i: 7 for i in range(len(sites))},
    }
    table, zone_sd = [], {}
    for label, counts in menu.items():
        row, D, sd = summarise(label, counts)
        table.append(row)
        zone_sd[label] = sd
        pd.DataFrame(D, index=zones, columns=zones).to_csv(
            OUT / f"discrimination_{label.replace(' ', '_').replace(',', '').replace('+', 'plus')}.csv",
            float_format="%.3f")
    # The other composite type at the same sites, as a comparison.
    other = "flow" if COMPOSITE == "time" else "time"
    _, _, W_t, dk_t = load(other)
    J_t, _ = rows(W_t, dk_t)
    for label in ("inlets, 7 days each", f"all {len(sites)} sites, 7 days"):
        row, _, _ = summarise(label + f" ({other}-prop.)", menu[label], W_t, J_t)
        table.append(row)
    plans = pd.DataFrame(table)
    plans.to_csv(OUT / "plans.csv", index=False, float_format="%.4f")
    print(plans.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    # Greedy: one site-day at a time, the plant always in, budget GREEDY_DAYS_PER_SITE site-days per site.
    counts, steps = {ix[outlet]: 1}, []
    for _ in range(GREEDY_DAYS_PER_SITE * len(sites) - 1):
        best = None
        for c in range(len(sites)):
            trial = dict(counts)
            trial[c] = trial.get(c, 0) + 1
            F = fisher(J, trial, sigma)
            Ds, rank, _ = score(F, names, contrasts, np.vstack([J[sorted(trial)], prior_row(J.shape[1])]))
            key = (rank, Ds if np.isfinite(Ds) else -np.inf,
                   np.linalg.slogdet(F + GREEDY_RIDGE * np.eye(len(F)))[1])
            if best is None or key > best[0]:
                best = (key, c)
        counts[best[1]] = counts.get(best[1], 0) + 1
        row, _, sd = summarise(f"greedy +{sites[best[1]]}", counts)
        steps.append(row)
        if row["rank"] == len(contrasts) and not any(k.startswith("greedy") for k in zone_sd):
            zone_sd[f"greedy, full rank ({row['distinct_sites']} sites, 1 day each)"] = sd
    # Per-zone standard deviation of log shedding (relative to the zone mean) for each plan, for maps.
    pd.DataFrame(zone_sd, index=zones).rename_axis("zone").to_csv(OUT / "zone_sd.csv", float_format="%.4f")
    greedy = pd.DataFrame(steps)
    greedy.to_csv(OUT / "greedy.csv", index=False, float_format="%.4f")
    print(greedy.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    # Greedy for finding a single hot zone (the most useful criterion for locating a hot spot). One
    # site-day at a time, WT6011 always in; choose the site-day that separates the most zone
    # pairs (separation >= SEPARATION), then the largest sum of min(separation / SEPARATION, 1)
    # so progress on not-yet-separable pairs counts, then the largest minimum separation.
    def objective(counts):
        D = discrimination(W, counts, sigma)
        off = D[~np.eye(len(D), dtype=bool)]
        return (int((off >= SEPARATION).sum()), float(np.minimum(off / SEPARATION, 1.0).sum()), float(off.min()))

    counts, steps = {ix[outlet]: 1}, []
    n_pairs = len(zones) * (len(zones) - 1)
    for _ in range(HOT_CAP):
        best = max(((objective({**counts, c: counts.get(c, 0) + 1}), c) for c in range(len(sites))),
                   key=lambda x: x[0])
        counts[best[1]] = counts.get(best[1], 0) + 1
        sep, _, mn = best[0]
        steps.append(dict(site_days=sum(counts.values()), added=sites[best[1]], distinct_sites=len(counts),
                          pairs_separable=sep / n_pairs, min_separation=mn,
                          plan="; ".join(f"{sites[c]}x{n}" for c, n in sorted(counts.items(), key=lambda x: -x[1]))))
        if sep == n_pairs:
            break
    hot = pd.DataFrame(steps)
    hot.to_csv(OUT / "greedy_hotspot.csv", index=False, float_format="%.4f")
    print(hot.drop(columns="plan").to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print("final plan:", hot["plan"].iloc[-1])
    D = discrimination(W, counts, sigma)
    pd.DataFrame(D, index=zones, columns=zones).to_csv(OUT / "discrimination_greedy_hotspot.csv", float_format="%.3f")


if __name__ == "__main__":
    main(Path(sys.argv[sys.argv.index("--out") + 1]) if "--out" in sys.argv else None)
