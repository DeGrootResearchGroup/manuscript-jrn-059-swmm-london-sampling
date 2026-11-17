"""Equity metrics and minimax designs on the alternatives (the ON-Marg zoning and the wider pool of
candidate sites), with the transport model's own representation fractions.

Cases, each a folder holding sensitivities.npz from scenarios/greenway_sensitivities.py:
- main:  the trunk zones and the current sites (scenarios/greenway/), for reference;
- onmarg: the ON-Marg zoning of equity_zoning.py, with its plant, inlets, and zone outlets as sites
  (zoning_onm_material/greenway/);
- pool:  the trunk zones with the wider pool of candidate sites: the current sites, plus the
  pumping stations, flow-monitor maintenance holes, and off-road public maintenance holes with no
  drop structure and at least 5,000 people upstream (candidates_min5000.csv), plus the best site
  of the targeted search in equity_trunk_sites.py (best_trunk_site.txt)
  (pool_min5000/greenway/), less the new sites that receive the flow of fewer than 5,000 people in
  the hydraulic model (equity_pool_filter.py; pool_min5000_flow/greenway/).

For each case, as equity_minimax.py and equity_relax.py do for the main zoning: the first full-rank
plan of the Ds greedy and its zone SDs; the Ds and minimax greedy paths from it to BUDGET site-days;
the relaxed (fractional) minimax optimum at the snapshots; and the equity summaries on ON-Marg
material resources (worst/best SD ratio, concentration index of zone variance, and Spearman rho).
Zone scores are population-weighted DA means: zone_indices.csv for the trunk zones,
zones_summary.csv for the ON-Marg zones.

A site counts toward the "sites per zone" check when it sees at least 80 % of one zone, the same
threshold used to count convenient candidate sites per zone.

Reads: sensitivities.npz in each case folder, scenarios/equity/zone_indices.csv and
zone_indicators.csv, and zoning_onm_material/zones_summary.csv. A case whose
sensitivities.npz is missing is skipped. Each case folder is made by
python scenarios/greenway_sensitivities.py OUT_FILE --zones DIR --out DIR/greenway [--sites FILE]
(see scenarios/greenway_sensitivities.py), followed for the pool by equity_pool_filter.py.
Writes (scenarios/equity/): alternatives_steps.csv, alternatives_relaxed.csv, alternatives_summary.csv,
and alternatives_zone_sd.csv. alternatives_summary.csv and alternatives_zone_sd.csv are read by
paper/make_paper_values.py, and alternatives_relaxed.csv by it and by fig_candidates.pdf
(figures/paper_figures.py).
Run: python scenarios/equity/equity_alternatives.py (about 20 min).
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scenarios"))
sys.path.insert(0, str(ROOT / "scenarios" / "equity"))
import greenway_design as gd  # noqa: E402
from equity_minimax import concentration_index  # noqa: E402
from equity_relax import minimax_relaxed  # noqa: E402
from equity_candidates import POOL_MIN_POP  # noqa: E402
from scenarios.common import OWN_SHARE  # noqa: E402

EQ = ROOT / "scenarios" / "equity"
BUDGET = 200
FACTORS = gd.PARAMS["design"]["equity_factors"]  # run on until every zone is within ln(min) or CAP
CAP = 4000
SEE_SHARE = 0.8  # a site counts toward the sites per zone when it sees at least this share of the zone
SNAPSHOTS = [30, 45, 100]
CASES = {
    "main": ROOT / "scenarios" / "greenway",
    "onmarg": EQ / "zoning_onm_material" / "greenway",
    "pool": EQ / f"pool_min{POOL_MIN_POP}_flow" / "greenway",
}


def zone_scores(case, zones):
    if case == "onmarg":
        s = pd.read_csv(EQ / "zoning_onm_material" / "zones_summary.csv", index_col="zone")
        return s.loc[zones, "onm_material"].to_numpy(), s.loc[zones, "population"].to_numpy()
    zi = pd.read_csv(EQ / "zone_indices.csv", index_col=0).loc[zones, "onm_material"].to_numpy()
    zp = pd.read_csv(EQ / "zone_indicators.csv", index_col=0).loc[zones, "population_da"].to_numpy()
    return zi, zp


def run_case(case, folder):
    gd.OUT = folder
    sites, zones, W, dk = gd.load()
    sigma = np.array([gd.NOISE["sigma_ln_plant"] if s in gd.NOISE["plant_sites"] else gd.NOISE["sigma_ln_upstream"]
                      for s in sites])
    J, H = gd.rows(W, dk)
    contrasts = [f"d{i + 1:02d}" for i in range(len(zones) - 1)]
    names = contrasts + ["m", "log_k"]
    nz = len(contrasts)
    mat, pop = zone_scores(case, zones)

    def evaluate(counts):
        F = gd.fisher(J, counts, sigma)
        Ds, rank, S = gd.score(F, names, contrasts, np.vstack([J[sorted(counts)], gd.prior_row(J.shape[1])]))
        sd = gd.zone_std(S, H) if rank == nz else np.full(len(zones), np.nan)
        return Ds, rank, sd, F

    counts = {0: 1}
    while evaluate(counts)[1] < nz:
        best = None
        for c in range(len(sites)):
            trial = {**counts, c: counts.get(c, 0) + 1}
            Ds, rank, _, F = evaluate(trial)
            key = (rank, Ds if np.isfinite(Ds) else -np.inf, np.linalg.slogdet(F + 1e-9 * np.eye(len(F)))[1])
            if best is None or key > best[0]:
                best = (key, c)
        counts[best[1]] = counts.get(best[1], 0) + 1
    start = dict(counts)
    sd0 = evaluate(start)[2]
    own = W.max(axis=0) > OWN_SHARE  # some site sees only this zone
    good = (W >= SEE_SHARE).sum(axis=0)  # sites that see at least SEE_SHARE of the zone
    summary = dict(case=case, sites=len(sites), zones=len(zones), start_site_days=sum(start.values()),
                   own_site_zones=int(own.sum()), zones_without_80pct_site=int((good == 0).sum()),
                   start_max_sd=sd0.max(), start_min_sd=sd0.min(), start_ratio=sd0.max() / sd0.min(),
                   start_worst_zone=zones[int(np.argmax(sd0))], start_ci=concentration_index(sd0 ** 2, mat, pop),
                   start_rho=spearmanr(sd0, mat).statistic, start_rho_p=spearmanr(sd0, mat).pvalue,
                   mat_own=mat[own].mean() if own.any() else np.nan,
                   mat_diff=mat[~own].mean() if (~own).any() else np.nan)
    zone_sd = pd.DataFrame({"case": case, "zone": zones, "onm_material": mat, "population": pop,
                            "start_sd": sd0, "own_site": own, "sites_80pct": good})

    keys = {"Ds": lambda Ds, sd: (Ds,), "minimax": lambda Ds, sd: tuple(-np.sort(sd)[::-1])}
    steps = []
    for plan, key in keys.items():
        counts = dict(start)
        while True:
            Ds, _, sd, _ = evaluate(counts)
            n = sum(counts.values())
            steps.append(dict(case=case, plan=plan, site_days=n, distinct_sites=len(counts), Ds=Ds, max_sd=sd.max(),
                              min_sd=sd.min(), worst_zone=zones[int(np.argmax(sd))], ratio=sd.max() / sd.min(),
                              ci_material=concentration_index(sd ** 2, mat, pop),
                              plan_sites="; ".join(f"{sites[c]}x{k}" for c, k in sorted(counts.items(), key=lambda x: -x[1]))))
            if n >= BUDGET and (sd.max() <= np.log(min(FACTORS)) or n >= CAP):
                break
            best = max(((key(*evaluate({**counts, c: counts.get(c, 0) + 1})[:3:2]), c) for c in range(len(sites))),
                       key=lambda x: x[0])
            counts[best[1]] = counts.get(best[1], 0) + 1
    relaxed = []
    for n in SNAPSHOTS:
        w, sd = minimax_relaxed(W, dk, sigma, n, must={0: 1})
        used = [k for k in np.argsort(-w) if w[k] >= 0.5]
        relaxed.append(dict(case=case, site_days=n, relaxed_max_sd=sd.max(), relaxed_min_sd=sd.min(),
                            relaxed_ci=concentration_index(sd ** 2, mat, pop), sites_used=len(used),
                            plan="; ".join(f"{sites[k]} {w[k]:.1f}" for k in used)))
    st = pd.DataFrame(steps)
    for t in (3, 2, 1.5):
        for p in keys:
            q = st[(st.plan == p) & (st.max_sd <= t)]
            summary[f"{p}_days_sd_le_{t}"] = q.site_days.min() if len(q) else np.nan
    for fac in FACTORS:
        for p in keys:
            q = st[(st.plan == p) & (st.max_sd <= np.log(fac))]
            summary[f"{p}_days_factor_{fac}"] = q.site_days.min() if len(q) else np.nan
    return summary, st, pd.DataFrame(relaxed), zone_sd


def main() -> None:
    out = [run_case(c, f) for c, f in CASES.items() if (f / "sensitivities.npz").exists()]
    summ = pd.DataFrame([o[0] for o in out])
    summ.to_csv(EQ / "alternatives_summary.csv", index=False, float_format="%.4f")
    pd.concat([o[1] for o in out]).to_csv(EQ / "alternatives_steps.csv", index=False, float_format="%.4f")
    rel = pd.concat([o[2] for o in out])
    rel.to_csv(EQ / "alternatives_relaxed.csv", index=False, float_format="%.4f")
    pd.concat([o[3] for o in out]).to_csv(EQ / "alternatives_zone_sd.csv", index=False, float_format="%.4f")
    print(summ.T.to_string())
    print(rel.drop(columns="plan").to_string(index=False, float_format=lambda x: f"{x:.3f}"))


if __name__ == "__main__":
    main()
