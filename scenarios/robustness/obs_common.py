"""Shared set-up for the robustness analyses of the observation model (scenarios/robustness/obs_*.py).

Not run on its own. It loads the design quantities of scenarios/greenway_design.py (load, rows, fisher,
score, zone_std, discrimination, prior_row, HOT, K_PRIOR, SEPARATION) and defines the sites, the noise,
and the greedy hot-spot plan the obs_* scripts share:
  noise: config/params.yaml (sigma_ln_plant at the plant and the sewers sampled at the plant,
      sigma_ln_upstream elsewhere; derived with the leave-one-out trend of scenarios/odm_noise.py);
  greedy hot-spot plan: the last row of scenarios/greenway/greedy_hotspot.csv.
Reads scenarios/greenway/sensitivities.npz (through greenway_design.load) and greedy_hotspot.csv.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scenarios import greenway_design as gd  # noqa: E402
from scenarios.common import PLANT, STREAM_OBS, generator  # noqa: E402
from scenarios.propose_zones import ROOTS  # noqa: E402

OUT = Path(__file__).resolve().parent
GW = ROOT / "scenarios" / "greenway"
NOISE = gd.NOISE
SITES, ZONES, W, DK = gd.load()
J, H = gd.rows(W, DK)
NZ = len(ZONES) - 1  # contrasts
CONTRASTS = [f"d{i + 1:02d}" for i in range(NZ)]
NAMES = CONTRASTS + ["m", "log_k"]
IX = {s: i for i, s in enumerate(SITES)}
OUTLET = SITES[0]
assert OUTLET == PLANT
# The sewers sampled at the plant (the plant noise of params.yaml applies to them), and the plant with them.
INLETS = [s for s in NOISE["plant_sites"] if s != PLANT and s in IX]
REFS = [OUTLET] + INLETS
# Every sampled sewer arriving at the plant (the roots of the zoning, scenarios/propose_zones.py).
ARRIVING = [s for s in ROOTS if s in IX]

# Identifiers of the analyses in the random stream STREAM_OBS (scenarios/common.py); the replicate ids
# follow. scenarios/noise_scaling.py uses 4.
OBS_ID = {"censoring": 1, "population": 2, "panels": 3}


def obs_rng(analysis: str, *ids: int) -> np.random.Generator:
    """Random generator of one case or replicate of an obs_* analysis."""
    return generator(STREAM_OBS, OBS_ID[analysis], *ids)


def sigma_sites(plant: float = float(NOISE["sigma_ln_plant"]),
                upstream: float = float(NOISE["sigma_ln_upstream"])) -> np.ndarray:
    """Composite noise of each site: plant at the plant and the sewers sampled there, upstream elsewhere."""
    return np.array([plant if s in NOISE["plant_sites"] else upstream for s in SITES])


SIGMA_PAIR = (float(NOISE["sigma_ln_plant"]), float(NOISE["sigma_ln_upstream"]))
SIGMA = sigma_sites(*SIGMA_PAIR)


def parse_plan(text: str) -> dict[int, int]:
    """'WT277x8; WT7027x4; ...' -> {site index: days}."""
    out = {}
    for part in text.split(";"):
        s, n = part.strip().rsplit("x", 1)
        out[IX[s]] = int(n)
    return out


def menu() -> dict[str, dict[int, int]]:
    """The standard plans of plans.csv (same labels as greenway_design.main)."""
    n = len(SITES)
    return {
        "WWTP, 1 day": {IX[OUTLET]: 1},
        "WWTP, 7 days": {IX[OUTLET]: 7},
        "inlets, 1 day each": {IX[s]: 1 for s in INLETS},
        "inlets, 7 days each": {IX[s]: 7 for s in INLETS},
        "WWTP + inlets, 7 days": {**{IX[OUTLET]: 7}, **{IX[s]: 7 for s in INLETS}},
        f"all {n} sites, 1 day": {i: 1 for i in range(n)},
        f"all {n} sites, 7 days": {i: 7 for i in range(n)},
    }


def schur(F: np.ndarray, nz: int = NZ) -> np.ndarray:
    return F[:nz, :nz] - F[:nz, nz:] @ np.linalg.pinv(F[nz:, nz:]) @ F[nz:, :nz]


def sd_summary(sd: np.ndarray) -> tuple[float, float]:
    if not np.isfinite(sd).any():
        return np.nan, np.nan
    return float(np.nanmedian(sd)), float(np.nanmax(sd))


def pairs_stats(D: np.ndarray, thr: float = gd.SEPARATION) -> tuple[float, float]:
    off = D[~np.eye(len(D), dtype=bool)]
    return float(off.min()), float((off >= thr).mean())


def discrimination_v(Y: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Pairwise separation for predictions Y (samples x hypotheses) with independent sample variances v,
    after removing the best common shift (the greenway_design.discrimination formula with general v)."""
    w = 1.0 / v
    nh = Y.shape[1]
    D = np.zeros((nh, nh))
    for i in range(nh):
        diff = Y[:, [i]] - Y
        diff -= (w[:, None] * diff).sum(axis=0) / w.sum()
        D[i] = np.sqrt((w[:, None] * diff**2).sum(axis=0))
    return D


def hot_predictions(W_: np.ndarray = W, hot: float = gd.HOT) -> np.ndarray:
    return np.log1p((hot - 1.0) * W_)  # (sites, zones)


def greedy_hotspot(sigma: np.ndarray, cap: int = 80, W_: np.ndarray = W, start: dict | None = None,
                   sep_fn=None) -> list[dict]:
    """The greedy hot-spot search of greenway_design.main() for any sigma (or any separation function
    sep_fn(counts) -> D). Returns the steps."""
    sep_fn = sep_fn or (lambda counts: gd.discrimination(W_, counts, sigma))
    counts = dict(start or {IX[OUTLET]: 1})
    nzz = W_.shape[1]
    n_pairs = nzz * (nzz - 1)
    steps = []

    def objective(c):
        D = sep_fn(c)
        off = D[~np.eye(len(D), dtype=bool)]
        return int((off >= gd.SEPARATION).sum()), float(np.minimum(off / gd.SEPARATION, 1.0).sum()), float(off.min())

    while sum(counts.values()) < cap:
        best = max(((objective({**counts, c: counts.get(c, 0) + 1}), c) for c in range(len(SITES))),
                   key=lambda x: x[0])
        counts[best[1]] = counts.get(best[1], 0) + 1
        steps.append(dict(site_days=sum(counts.values()), added=SITES[best[1]],
                          pairs_separable=best[0][0] / n_pairs, min_separation=best[0][2], counts=dict(counts)))
        if best[0][0] == n_pairs:
            break
    return steps


def plan_label(counts: dict[int, int]) -> str:
    return "; ".join(f"{SITES[c]}x{n}" for c, n in sorted(counts.items(), key=lambda x: -x[1]))


# The greedy hot-spot plan of the design (scenarios/greenway/greedy_hotspot.csv, last row).
GREEDY_HOT = parse_plan(pd.read_csv(GW / "greedy_hotspot.csv")["plan"].iloc[-1])
GREEDY_LABEL = f"greedy hot-spot ({sum(GREEDY_HOT.values())} site-days)"
