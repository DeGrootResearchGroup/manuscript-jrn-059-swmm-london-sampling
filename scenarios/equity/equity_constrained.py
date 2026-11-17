"""Ratio-constrained ("no zone worse than RATIO times the best") sampling plan on the main trunk
Greenway zoning, compared with the Ds and minimax greedy plans of equity_minimax.py. A fixed ratio
is another way to read "equal precision", but it can be met partly by not improving the zones
that are already precise, which leaves the worst zone less precise than minimax does; minimax is
therefore the main design and this plan the comparison.

From the same start as equity_minimax.py (the first full-rank Ds greedy plan), one site-day at a
time up to BUDGET:
- while the plan breaks the constraint (largest zone SD > RATIO x smallest), add the site-day that
  most reduces that ratio (ties: larger Ds);
- once it holds, add the site-day with the largest Ds among those that keep it; if none keeps it,
  go back to reducing the ratio.
Fisher information, noise, prior, and zone SDs from greenway_design.py, unchanged.

Reads: the main design inputs through scenarios/greenway_design.load, and
scenarios/equity/zone_indices.csv, zone_indicators.csv, and minimax_steps.csv.
Writes: scenarios/equity/constrained_steps_r<RATIO>.csv and a printed comparison with
minimax_steps.csv. The paper uses RATIO = 2 (paper/make_paper_values.py and fig_equity.pdf) and
RATIO = 1.5 (paper/make_paper_values.py checks that it is never met).
Run: python scenarios/equity/equity_constrained.py [RATIO] (default 2; under a minute each), after
equity_minimax.py; the paper needs the runs with no argument and with 1.5.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scenarios"))
sys.path.insert(0, str(ROOT / "scenarios" / "equity"))
import greenway_design as gd  # noqa: E402
from equity_minimax import concentration_index  # noqa: E402

OUT = ROOT / "scenarios" / "equity"
BUDGET = 200
SNAPSHOTS = [14, 20, 30, 45, 60, 100, 150, 200]


def main(ratio: float) -> None:
    sites, zones, W, dk = gd.load()
    sigma = np.array([gd.NOISE["sigma_ln_plant"] if s in gd.NOISE["plant_sites"] else gd.NOISE["sigma_ln_upstream"]
                      for s in sites])
    J, H = gd.rows(W, dk)
    contrasts = [f"d{i + 1:02d}" for i in range(len(zones) - 1)]
    names = contrasts + ["m", "log_k"]
    nz = len(contrasts)
    zi = pd.read_csv(OUT / "zone_indices.csv", index_col=0).loc[zones]
    mat = zi["onm_material"].to_numpy()
    pop = pd.read_csv(OUT / "zone_indicators.csv", index_col=0).loc[zones, "population_da"].to_numpy()

    def evaluate(counts):
        F = gd.fisher(J, counts, sigma)
        Ds, rank, S = gd.score(F, names, contrasts, np.vstack([J[sorted(counts)], gd.prior_row(J.shape[1])]))
        sd = gd.zone_std(S, H) if rank == nz else np.full(len(zones), np.nan)
        return Ds, rank, sd, F

    counts = {0: 1}  # same start as equity_minimax.py
    while evaluate(counts)[1] < nz:
        best = None
        for c in range(len(sites)):
            trial = {**counts, c: counts.get(c, 0) + 1}
            Ds, rank, _, F = evaluate(trial)
            key = (rank, Ds if np.isfinite(Ds) else -np.inf, np.linalg.slogdet(F + 1e-9 * np.eye(len(F)))[1])
            if best is None or key > best[0]:
                best = (key, c)
        counts[best[1]] = counts.get(best[1], 0) + 1

    steps = []
    while True:
        Ds, _, sd, _ = evaluate(counts)
        n = sum(counts.values())
        steps.append(dict(plan=f"ratio<={ratio:g}", site_days=n, distinct_sites=len(counts), Ds=Ds,
                          max_sd=sd.max(), min_sd=sd.min(), worst_zone=zones[int(np.argmax(sd))],
                          ratio=sd.max() / sd.min(), feasible=sd.max() <= ratio * sd.min(),
                          ci_material=concentration_index(sd ** 2, mat, pop),
                          plan_sites="; ".join(f"{sites[c]}x{k}" for c, k in sorted(counts.items(), key=lambda x: -x[1]))))
        if n >= BUDGET:
            break
        trials = []
        for c in range(len(sites)):
            Ds_c, _, sd_c, _ = evaluate({**counts, c: counts.get(c, 0) + 1})
            trials.append((sd_c.max() / sd_c.min(), Ds_c, c))
        ok = [t for t in trials if t[0] <= ratio]
        c = max(ok, key=lambda t: t[1])[2] if ok else min(trials, key=lambda t: (t[0], -t[1]))[2]
        counts[c] = counts.get(c, 0) + 1

    st = pd.DataFrame(steps)
    st.to_csv(OUT / f"constrained_steps_r{ratio:g}.csv", index=False, float_format="%.4f")
    mm = pd.read_csv(OUT / "minimax_steps.csv")
    both = pd.concat([mm, st])
    show = both[both["site_days"].isin(SNAPSHOTS)].pivot(index="site_days", columns="plan",
                                                         values=["max_sd", "min_sd", "ratio", "Ds", "ci_material"])
    print(show.round(3).to_string())
    first = st[st["feasible"]]["site_days"].min()
    print(f"\nfirst feasible (worst <= {ratio:g} x best): {first} site-days")
    if np.isfinite(first):
        row = st[st["site_days"] == first].iloc[0]
        d = mm[mm["plan"] == "Ds"]
        print(f"  then: max SD {row['max_sd']:.3f}, min SD {row['min_sd']:.3f}, Ds {row['Ds']:.3f} "
              f"(the Ds greedy reaches that Ds at {d[d['Ds'] >= row['Ds']]['site_days'].min()} site-days)")
        print(f"  plan: {row['plan_sites']}")
    print(f"share of steps feasible after the first: {st[st['site_days'] >= first]['feasible'].mean():.2f}")
    print(f"at {BUDGET}: {st.iloc[-1]['plan_sites']}")


if __name__ == "__main__":
    main(float(sys.argv[1]) if len(sys.argv) > 1 else 2.0)
