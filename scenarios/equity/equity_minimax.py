"""Minimax ("equal precision") sampling plan on the main trunk zoning of Greenway, against the Ds greedy
plan of scenarios/greenway_design.py. Fair is taken to mean equal precision: rather than maximize
the total information (Ds), which can leave one zone poorly estimated while the others are
precise, the minimax plan makes the largest zone SD as small as possible.

Both plans start from the first full-rank plan of the Ds greedy (one site-day at a time, WT6011
first, rank before Ds), since a zone's standard deviation only exists once every contrast is
identified. From there, one site-day at a time:
- Ds greedy: the site-day that most increases Ds (as greenway_design.py);
- minimax greedy: the site-day that most reduces the largest zone SD (ties: the next largest, and
  so on, i.e. the sorted SDs compared from the top).
The Fisher information, prior on log k, noise, and zone SDs are those of greenway_design.py, imported
unchanged.

Equity scores per plan, on ON-Marg material resources (zone_indices.csv from equity_indices.py):
- worst/best zone SD ratio;
- concentration index of zone variance over the population ranked by zone material score,
  CI = 2 cov_w(v, R) / mean_w(v), with R the population-weighted fractional rank from least to most
  marginalized zone and w the zone populations: 0 = variance spread evenly across people, > 0 =
  concentrated in more marginalized zones (range -1 to 1);
- Spearman rho of zone SD with zone material score.

Reads: the main design inputs through scenarios/greenway_design.load, and
scenarios/equity/zone_indices.csv and zone_indicators.csv.
Writes (scenarios/equity/): minimax_steps.csv (both greedy paths, step by step), minimax_zone_sd.csv
(zone SDs of both plans at selected budgets), minimax_sd.png (a diagnostic plot, not in the paper), and
a printed summary. minimax_steps.csv and minimax_zone_sd.csv are read by paper/make_paper_values.py and
by fig_equity.pdf (figures/paper_figures.py).
Run: python scenarios/equity/equity_minimax.py (a few minutes), after equity_indices.py.
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scenarios"))
import greenway_design as gd  # noqa: E402

OUT = ROOT / "scenarios" / "equity"
BUDGET = 200  # site-days: snapshots and the figure
# Equal-precision targets (params.yaml design.equity_factors): each plan runs on until every zone's SD
# is at most ln(smallest factor), or CAP site-days.
FACTORS = gd.PARAMS["design"]["equity_factors"]
CAP = 4000
SNAPSHOTS = [14, 20, 30, 45, 60, 100, 150, 200]


def concentration_index(v: np.ndarray, x: np.ndarray, w: np.ndarray) -> float:
    o = np.argsort(x, kind="stable")
    v, w = v[o], w[o] / w.sum()
    R = np.cumsum(w) - w / 2  # fractional rank, least to most marginalized
    mv = (w * v).sum()
    return 2 * (w * (v - mv) * (R - (w * R).sum())).sum() / mv


def main() -> None:
    sites, zones, W, dk = gd.load()
    sigma = np.array([gd.NOISE["sigma_ln_plant"] if s in gd.NOISE["plant_sites"] else gd.NOISE["sigma_ln_upstream"]
                      for s in sites])
    J, H = gd.rows(W, dk)
    contrasts = [f"d{i + 1:02d}" for i in range(len(zones) - 1)]
    names = contrasts + ["m", "log_k"]
    nz = len(contrasts)
    zi = pd.read_csv(OUT / "zone_indices.csv", index_col=0).loc[zones]
    mat, pop = zi["onm_material"].to_numpy(), pd.read_csv(OUT / "zone_indicators.csv", index_col=0).loc[zones, "population_da"].to_numpy()

    def evaluate(counts):
        F = gd.fisher(J, counts, sigma)
        Jp = np.vstack([J[sorted(counts)], gd.prior_row(J.shape[1])])
        Ds, rank, S = gd.score(F, names, contrasts, Jp)
        sd = gd.zone_std(S, H) if rank == nz else np.full(len(zones), np.nan)
        return Ds, rank, sd, F

    # Shared start: the Ds greedy up to full rank (as greenway_design.py).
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

    keys = {"Ds": lambda Ds, sd: (Ds,),
            "minimax": lambda Ds, sd: tuple(-np.sort(sd)[::-1])}
    steps, snaps = [], {}
    for plan, key in keys.items():
        counts = dict(start)
        while True:
            Ds, rank, sd, _ = evaluate(counts)
            n = sum(counts.values())
            steps.append(dict(plan=plan, site_days=n, distinct_sites=len(counts), Ds=Ds, max_sd=sd.max(),
                              min_sd=sd.min(), worst_zone=zones[int(np.argmax(sd))], ratio=sd.max() / sd.min(),
                              ci_material=concentration_index(sd ** 2, mat, pop),
                              rho_material=spearmanr(sd, mat).statistic,
                              plan_sites="; ".join(f"{sites[c]}x{k}" for c, k in sorted(counts.items(), key=lambda x: -x[1]))))
            if n in SNAPSHOTS or n == sum(start.values()):
                snaps[f"{plan}, {n} site-days"] = sd
            if n >= BUDGET and (sd.max() <= np.log(min(FACTORS)) or n >= CAP):
                break
            best = max(((key(*evaluate({**counts, c: counts.get(c, 0) + 1})[:3:2]), c) for c in range(len(sites))),
                       key=lambda x: x[0])
            counts[best[1]] = counts.get(best[1], 0) + 1
    st = pd.DataFrame(steps)
    st.to_csv(OUT / "minimax_steps.csv", index=False, float_format="%.4f")
    pd.DataFrame(snaps, index=zones).rename_axis("zone").to_csv(OUT / "minimax_zone_sd.csv", float_format="%.4f")

    show = st[st["site_days"].isin(SNAPSHOTS)].drop(columns="plan_sites")
    print(f"Shared start (first full-rank Ds greedy plan, {sum(start.values())} site-days): "
          + "; ".join(f"{sites[c]}x{k}" for c, k in start.items()))
    print(show.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    for fac in FACTORS:
        n = {p: st[(st["plan"] == p) & (st["max_sd"] <= np.log(fac))]["site_days"].min() for p in keys}
        print(f"site-days to bring every zone within a factor of {fac} (SD <= {np.log(fac):.3f}): Ds {n['Ds']}, minimax {n['minimax']}")
    for p in keys:
        last = st[st["plan"] == p].iloc[-1]
        print(f"{p} plan at {last['site_days']} site-days: {last['plan_sites']}")

    fig, ax = plt.subplots(figsize=(6.4, 3.8), dpi=150)
    for p, colour, label in (("Ds", "#9aa1ab", "Ds greedy (current design)"), ("minimax", "#2a5d9f", "minimax greedy")):
        d = st[st["plan"] == p]
        ax.plot(d["site_days"], d["max_sd"], color=colour, lw=2, label=f"{label}: worst zone")
        ax.plot(d["site_days"], d["min_sd"], color=colour, lw=1.2, ls=(0, (3, 2)), label=f"{label}: best zone")
    ax.set_yscale("log")
    ax.set_yticks([0.2, 0.3, 0.5, 1, 2, 3, 6])
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_formatter(plt.NullFormatter())
    ax.set_xlabel("Site-days sampled (24 h composites)")
    ax.set_ylabel("Zone SD of log intensity")
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", color="#e6e8eb", lw=0.8, which="both")
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "minimax_sd.png")


if __name__ == "__main__":
    main()
