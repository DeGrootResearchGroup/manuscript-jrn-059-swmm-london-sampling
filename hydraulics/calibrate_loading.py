"""Calibrate the two unknown dry-weather totals of the Greenway model: groundwater infiltration G and
non-residential flow N (L/s).

Method (targets in config/params.yaml, loading.calibration): the minimum night-flow method on the
plant's dry days. The plant's dry-day minimum is a fraction m of its daily mean Q (the reference
dry-weather flow). At the model outlet the steady infiltration arrives unchanged, so on day 3

    mean = G + R + N,        min = G + a (R + N),

where R is the residential sanitary flow (population x per-capita volume, fixed) and a is the
fraction of the mean wastewater flow (residential and non-residential) still arriving at the
outlet minimum. a comes from the routed SWMM run, so the night-time wastewater allowance is the
model's own, not an assumed constant. Solving with mean = Q and min = m Q gives

    R + N = Q (1 - m) / (1 - a),        G = Q - (R + N).

a depends weakly on N/R, so the build and run are repeated until G and N change by less than
2 L/s (TOL_L_S). The model's day-3 mean differs slightly from its inflow (flooding and continuity error);
Q is the target for the outlet mean, so the inflow is scaled by Q / (model mean) each iteration.

Outputs: RUN_DIR/iter_k/ (greenway.inp, .rpt, node_loading.csv, build_log.txt; the ~1 GB binary
.out only with --keep-out) and RUN_DIR/calibration.json. RUN_DIR is outside the repository.

Run: python hydraulics/calibrate_loading.py RUN_DIR [--max-iter 4] [--keep-out] [--start G N]
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyswmm
from pyswmm import Output
from swmm.toolkit.shared_enum import LinkAttribute

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from hydraulics import build_greenway  # noqa: E402

PARAMS = build_greenway.PARAMS
OUTLET_LINK = f"{build_greenway.OUTLET}_DUMMY"
# Day-3 outlet mean varies by about +-2 L/s between runs with near-equal inflow (DYNWAVE time
# stepping), so changes below 2 L/s are not resolved.
TOL_L_S = 2.0


def run_swmm(inp: Path, keep_out: bool = False) -> np.ndarray:
    """Run SWMM on ``inp`` and return the outlet flow (L/s) over the analysis day. The binary
    output is deleted afterwards unless ``keep_out``."""
    with pyswmm.Simulation(str(inp)) as sim:
        for _ in sim:
            pass
    with Output(str(inp.with_suffix(".out"))) as o:
        s = o.link_series(OUTLET_LINK, LinkAttribute.FLOW_RATE)
    t = np.array(list(s.keys()))
    q = np.array(list(s.values()))
    if not keep_out:
        inp.with_suffix(".out").unlink()
    return q[t >= t[0] + (t[-1] - t[0]) / 2]  # day 3 of the reported days 2-3, as hydraulics/run_summary.py


def solve_totals(Q: float, m: float, a: float, R: float, inflow_per_outflow: float = 1.0) -> tuple[float, float]:
    """Infiltration and non-residential totals (L/s) that give an outlet mean of ``Q`` and an outlet
    minimum of ``m Q``, for residual fraction ``a`` and residential flow ``R`` (module docstring).
    ``inflow_per_outflow`` scales outlet flows back to inflows (losses to flooding)."""
    wastewater = Q * (1 - m) / (1 - a)
    return (Q - wastewater) * inflow_per_outflow, wastewater * inflow_per_outflow - R


def main(run_dir: Path, max_iter: int, keep_out: bool = False, start: tuple | None = None) -> None:
    cal = PARAMS["loading"]["calibration"]
    Q = cal["dry_flow_1e3m3d"] * 1000 / 86.4  # L/s
    m = cal["plant_min_over_mean"]
    G, N = start or (PARAMS["loading"]["infiltration_L_s"], PARAMS["loading"]["nonresidential"]["total_L_s"])
    history = []
    for k in range(max_iter):
        out = run_dir / f"iter_{k}"
        build_greenway.main(out, G, N)
        R = pd.read_csv(out / "node_loading.csv")["sanitary_L_s"].sum()
        q = run_swmm(out / "greenway.inp", keep_out)
        mean, lo, hi = float(q.mean()), float(q.min()), float(q.max())
        a = (lo - G) / (mean - G)
        rec = dict(iteration=k, infiltration_L_s=G, nonresidential_L_s=N, residential_L_s=R,
                   inflow_L_s=G + R + N, outlet_mean_L_s=mean, outlet_min_over_mean=lo / mean,
                   outlet_max_over_mean=hi / mean, residual_fraction_a=a)
        history.append(rec)
        print(json.dumps(rec), flush=True)
        G_new, N_new = solve_totals(Q, m, a, R, (G + R + N) / mean)
        if N_new < 0:
            raise RuntimeError(f"no non-negative non-residential flow fits (N = {N_new:.1f} L/s): "
                               "the residential flow alone exceeds the diurnal part of the plant flow")
        done = bool(abs(G_new - G) < TOL_L_S and abs(N_new - N) < TOL_L_S)
        G, N = G_new, N_new
        if done:
            break
    result = dict(target_mean_L_s=Q, target_min_over_mean=m, infiltration_L_s=round(G, 1),
                  nonresidential_L_s=round(N, 1), converged=done, history=history)
    (run_dir / "calibration.json").write_text(json.dumps(result, indent=2))
    print(f"infiltration {G:.1f} L/s, non-residential {N:.1f} L/s, converged {done}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--max-iter", type=int, default=4)
    ap.add_argument("--keep-out", action="store_true", help="keep each iteration's SWMM binary output")
    ap.add_argument("--start", type=float, nargs=2, metavar=("G", "N"), help="starting totals, L/s (default: params.yaml)")
    a = ap.parse_args()
    a.run_dir.mkdir(parents=True, exist_ok=True)
    main(a.run_dir, a.max_iter, a.keep_out, tuple(a.start) if a.start else None)
