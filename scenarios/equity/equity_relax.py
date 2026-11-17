"""Minimax sampling allocation by convex relaxation.

The greedy minimax of equity_minimax.py adds one site-day at a time and breaks near-ties by
floating-point noise, so its path, and its worst zone SD at a given budget, can jump between
otherwise equal runs. Here the number of days at each site is allowed to be fractional, w_c >= 0
with sum w_c = N, and

    minimize  max_z Var_z(w),   Var_z(w) = a_z^T F(w)^{-1} a_z,   F(w) = F0 + sum_c w_c J_c^T J_c / sigma_c^2,

where a_z picks zone z's log intensity relative to the zone mean (rows of H, zeros for the
nuisance level m and log k) and F0 is the prior on log k (greenway_design.py, unchanged). Each
Var_z is convex in w (a matrix-fractional function), so the maximum is convex and the optimum is
global and unique in value. It is a lower bound for any integer plan with N site-days (the greedy
minimax plans of equity_minimax.py are compared with it).

Solved by mirror descent on a soft maximum, with analytic gradients
dVar_z/dw_c = -(a_z^T F^{-1} J_c)^2 / sigma_c^2 (no extra packages needed).

Used as a module (minimax_relaxed); run on its own it compares the relaxation with the greedy
minimax of equity_minimax.py on the main zoning and the transport model's representation fractions.
Reads: the main design inputs through scenarios/greenway_design.load, and
scenarios/equity/minimax_steps.csv.
Writes: scenarios/equity/minimax_relaxed.csv (read by paper/make_paper_values.py and by fig_equity.pdf,
figures/paper_figures.py) and a printed summary.
Run: python scenarios/equity/equity_relax.py (under a minute), after equity_minimax.py.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scenarios"))
import greenway_design as gd  # noqa: E402

OUT = ROOT / "scenarios" / "equity"


def setup(W: np.ndarray, dk: np.ndarray, sigma: np.ndarray):
    """Rows scaled by 1/sigma, the prior matrix and the zone selectors."""
    J, H = gd.rows(W, dk)
    R = J / sigma[:, None]
    p = J.shape[1]
    F0 = np.outer(gd.prior_row(p), gd.prior_row(p))
    A = np.zeros((W.shape[1], p))
    A[:, : H.shape[1]] = H  # zone z's log f relative to the mean, as greenway_design.zone_std
    return R, F0, A


def variances(w, R, F0, A):
    F = F0 + (R.T * w) @ R
    Fi = np.linalg.inv(F)
    G = A @ Fi  # (zones, p)
    v = np.einsum("ij,ij->i", G, A)
    grad = -(G @ R.T) ** 2  # (zones, sites)
    return v, grad


def minimax_relaxed(W, dk, sigma, N, must=None, iters=4000):
    """Optimal fractional allocation of N site-days; returns (w, zone SDs). must: {site index: days}
    held as a minimum (e.g. the plant's first day).

    Mirror descent (exponentiated gradient) on the simplex of the free days, on a soft maximum of
    the zone variances, sharpened as it goes; the best iterate is kept. The problem is convex, so
    this approaches the global optimum."""
    R, F0, A = setup(W, dk, sigma)
    n = len(W)
    lb = np.zeros(n)
    for c, k in (must or {}).items():
        lb[c] = k
    free = N - lb.sum()
    p = np.full(n, 1.0 / n)
    best_v, best_w = np.inf, None
    for t in range(iters):
        w = lb + free * p
        v, grad = variances(w, R, F0, A)
        if v.max() < best_v:
            best_v, best_w = v.max(), w.copy()
        beta = 5 + 195 * t / iters  # soft maximum, sharpened over the run
        lam = np.exp(beta * (v / v.max() - 1))
        lam /= lam.sum()
        g = (lam @ grad) * free / v.max()  # d(soft max)/dp, scaled
        eta = 2.0 / np.sqrt(t + 1)
        p = p * np.exp(-eta * g / np.abs(g).max())
        p = np.maximum(p, 1e-12)
        p /= p.sum()
    v, _ = variances(best_w, R, F0, A)
    return best_w, np.sqrt(v)


def main() -> None:
    sites, zones, W, dk = gd.load()
    sigma = np.array([gd.NOISE["sigma_ln_plant"] if s in gd.NOISE["plant_sites"] else gd.NOISE["sigma_ln_upstream"]
                      for s in sites])
    greedy = pd.read_csv(OUT / "minimax_steps.csv")
    greedy = greedy[greedy["plan"] == "minimax"].set_index("site_days")
    rows = []
    for N in (14, 20, 30, 45, 60, 100, 200):
        w, sd = minimax_relaxed(W, dk, sigma, N, must={0: 1})
        rows.append(dict(site_days=N, relaxed_max_sd=sd.max(), relaxed_min_sd=sd.min(),
                         greedy_max_sd=greedy.loc[N, "max_sd"] if N in greedy.index else np.nan,
                         plan="; ".join(f"{sites[c]} {w[c]:.1f}" for c in np.argsort(-w) if w[c] > 0.05)))
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "minimax_relaxed.csv", index=False, float_format="%.4f")
    print(t.drop(columns="plan").to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    for _, r in t.iterrows():
        print(f"{r['site_days']}: {r['plan']}")


if __name__ == "__main__":
    main()
