"""Check of the transport release window: how much shed mass takes more than a day to reach the plant,
and how much of it the day-3 composite misses.

greenway_sensitivities.py releases parcels from the start of day 2 and collects them over day 3, so the
day-3 composite holds every arrival with a travel time up to one day and only part of the longer ones.
With the loading and hydraulics repeating daily, each node's arrivals over day 3 should equal what it
sheds in one day (no decay); the shortfall is the mass the window misses. The mass that takes more than
a day is the part of the arrivals with a travel time over 24 h plus the missed mass, all of which is
later than 24 h.

Outputs: scenarios/greenway/travel_check.csv (catchment summary), travel_check_zones.csv (each zone's
share of the population and of the plant composite), and travel_check_nodes.csv (every loaded node).

Reads: hydraulics/greenway/greenway.inp, the SWMM binary output OUT_FILE (written by hydraulics/run_swmm.py,
not distributed), hydraulics/greenway/node_loading.csv, scenarios/zones/zones_proposed.csv, and
config/params.yaml.

Run: python scenarios/greenway_travel_check.py OUT_FILE
(OUT_FILE: hydraulics/greenway/greenway.out; a minute or two)
"""

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from transport.kinetics import load_params  # noqa: E402
from transport.parcel import build_parcel_operator  # noqa: E402
from transport.swmm_reader import prune_for_transport, read_network  # noqa: E402

DAY = 86400.0
OUT = ROOT / "scenarios" / "greenway"


def main(out_file: str) -> None:
    t0 = time.time()

    def say(msg):
        print(f"[{time.time() - t0:5.0f} s] {msg}", flush=True)

    params = load_params()
    outlet = params["hydraulics"]["outlet"]
    run = read_network(ROOT / "hydraulics" / "greenway" / "greenway.inp", out_file, start=DAY, end=3 * DAY,
                       exclude=(f"{outlet}_DUMMY",))
    net, _ = prune_for_transport(run.network, outlet)
    say("network read and pruned (step 1 of 3)")

    pop = pd.read_csv(ROOT / "hydraulics" / "greenway" / "node_loading.csv", index_col="node")["population"]
    zones = pd.read_csv(ROOT / "scenarios" / "zones" / "zones_proposed.csv", index_col="node")["zone"]
    pattern = np.asarray(params["loading"]["diurnal_pattern"])
    shape = pattern[((DAY + net.t) % DAY // 3600).astype(int)]
    src = [net.node_index[n] for n in pop.index if pop[n] > 0 and n in net.node_index]
    # The same windows as greenway_sensitivities.py: releases over days 2-3, outputs over day 3.
    op = build_parcel_operator(net, [outlet], outlet, (0.0, 2 * DAY), (DAY, 2 * DAY),
                               params["hydraulics"]["min_velocity_m_s"], source_nodes=src)
    say(f"plant operator built, {len(op.row) / 1e6:.1f} M entries (step 2 of 3)")

    node_pop = np.array([pop.get(n, 0.0) for n in net.nodes])
    S = (node_pop[:, None] * shape[None, :]).reshape(-1)       # person-equivalents per second
    node_of = op.col // op.n_t
    mass = S[op.col] * op.w * op.dt                             # mass of each entry arriving over day 3
    nn = len(net.nodes)
    arrived = np.bincount(node_of, weights=mass, minlength=nn)
    arrived_late = np.bincount(node_of, weights=mass * (op.tau_days > 1.0), minlength=nn)
    dt_h = float(np.median(np.diff(net.t)))
    shed = node_pop * shape[net.t < net.t[0] + DAY].sum() * dt_h  # mass shed in one day
    tau_max = np.zeros(nn)
    np.maximum.at(tau_max, node_of, op.tau_days * 24)

    d = pd.DataFrame({"node": net.nodes, "population": node_pop, "shed": shed, "arrived": arrived,
                      "arrived_over_24h": arrived_late, "tau_max_h": tau_max})
    d = d[d.population > 0].copy()
    d["capture"] = d.arrived / d.shed
    d["zone"] = [zones.get(n, "rest") for n in d.node]
    # Nodes whose travel is always under 12 h lose nothing to the window; their median capture (just under
    # 1, from the time discretization) is the reference, so that only the window's loss is counted as missed.
    near = d[d.tau_max_h < 12]
    c0 = near.capture.median()
    d["missed"] = (c0 * d.shed - d.arrived).clip(lower=0)

    total = c0 * d.shed.sum()
    summary = {
        "max_travel_h": d.tau_max_h.max(),
        "capture_check_near_nodes": c0,
        "mass_over_24h_pct": 100 * (d.arrived_over_24h.sum() + d.missed.sum()) / total,
        "mass_missed_pct": 100 * d.missed.sum() / total,
        "nodes_over_24h": int((d.tau_max_h > 24).sum()),
        "population_over_24h_pct": 100 * d.population[d.tau_max_h > 24].sum() / d.population.sum(),
    }
    z = d.groupby("zone")[["population", "arrived"]].sum()
    z["share_population"] = z.population / z.population.sum()
    z["share_composite"] = z.arrived / z.arrived.sum()
    z["diff_pp"] = 100 * (z.share_composite - z.share_population)
    summary["zone_share_max_change_pp"] = z.diff_pp.abs().max()

    pd.Series(summary).to_csv(OUT / "travel_check.csv", header=["value"], index_label="metric")
    z.to_csv(OUT / "travel_check_zones.csv", float_format="%.6f")
    d.sort_values("tau_max_h", ascending=False).to_csv(OUT / "travel_check_nodes.csv", index=False, float_format="%.6g")
    say("written (step 3 of 3)")
    print(pd.Series(summary).round(4).to_string())
    print(z.round(4).to_string())


if __name__ == "__main__":
    main(sys.argv[1])
