"""Representation fractions and log-sensitivities of every candidate 24 h composite on the Greenway
model.

For candidate site s and zone z, with each zone shedding f_z per person:
- C_s = sum_z f_z c_{s,z}(k), where c_{s,z} is zone z's contribution at f_z = 1, from the parcel
  operator over precomputed SWMM hydraulics;
- r(s, z) = d log C_s / d log f_z = f_z c_{s,z} / C_s (the representation fraction);
- d log C_s / d log k by forward-mode AD through the operator.

Shedding source: population x the diurnal pattern of params.yaml (as SWMM applies it, hourly steps), i.e.
shedding follows toilet use. Composites are over day 3 (00:00-24:00): flow-proportional
(sum of arriving mass / sum of flow) and time-proportional (mean concentration). Releases from
day 2 onward, so day 3 includes every arrival up to 24 h of travel.

Baseline: uniform f (the value cancels in r). k at the sewer temperature from params.yaml.

Sites: the plant (WT6011), the three sewers arriving at it (INLETS), and the outlet of every zone.

Reads: hydraulics/greenway/greenway.inp, the SWMM binary output OUT_FILE (written by hydraulics/run_swmm.py,
not distributed), hydraulics/greenway/node_loading.csv, the zoning in scenarios/zones/, and config/params.yaml.

Outputs: scenarios/greenway/sensitivities.npz (W_flow, W_time, dk_flow, dk_time, p_share, c_flow, c_time,
Q_mean, k, sites, zones), representation_flow.csv, representation_time.csv, and operator_summary.txt.

Run: python scenarios/greenway_sensitivities.py OUT_FILE [--zones DIR] [--out DIR]
     [--sites FILE] [--batch N]
(OUT_FILE: hydraulics/greenway/greenway.out; about 2 minutes for the 15 default sites)
Options (for alternative zonings and site pools; the defaults give the main results):
--zones DIR   folder with zones_proposed.csv and zones_summary.csv (default scenarios/zones);
--out DIR     output folder (default scenarios/greenway);
--sites FILE  extra candidate sites, one node per line (column 'node' if a CSV), after the default ones;
--batch N     build the operator for N sites at a time, to bound memory (default: all at once).
"""

import argparse
import sys
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scenarios.common import INLETS  # noqa: E402
from transport.kinetics import load_params, rate_constant  # noqa: E402
from transport.network import check_dag, upstream_nodes  # noqa: E402
from transport.parcel import build_parcel_operator  # noqa: E402
from transport.swmm_reader import prune_for_transport, read_network  # noqa: E402

DAY = 86400.0
OUT = ROOT / "scenarios" / "greenway"


def main(out_file: str, zones_dir: Path | None = None, out: Path | None = None, extra_sites: Path | None = None,
         batch: int | None = None) -> None:
    global OUT
    OUT = Path(out) if out else OUT
    zones_dir = Path(zones_dir) if zones_dir else ROOT / "scenarios" / "zones"
    OUT.mkdir(parents=True, exist_ok=True)
    params = load_params()
    outlet = params["hydraulics"]["outlet"]
    log = []

    def say(msg):
        log.append(msg)
        print(msg, flush=True)

    t0 = time.time()
    run = read_network(ROOT / "hydraulics" / "greenway" / "greenway.inp", out_file, start=DAY, end=3 * DAY,
                       exclude=(f"{outlet}_DUMMY",))
    net = run.network
    say(f"read {len(net.nodes)} nodes, {len(net.links)} links, {len(net.t)} steps in {time.time() - t0:.0f} s; "
        f"{len(run.reversed)} links reversed, {len(run.reversing)} change direction")
    say(f"reversed: {run.reversed[:30]}")
    say(f"reversing: {run.reversing[:30]}")
    net, rep = prune_for_transport(net, outlet)
    pop_all = pd.read_csv(ROOT / "hydraulics" / "greenway" / "node_loading.csv", index_col="node")["population"]
    say(f"pruned for transport: {len(rep.dry)} dry links dropped; cycles cut at {rep.cycle_breaks}; "
        f"{len(rep.stranded_nodes)} stranded nodes {rep.stranded_nodes[:10]} "
        f"(lateral {rep.stranded_lateral * 1000:.2f} L/s, population {pop_all.reindex(rep.stranded_nodes).fillna(0).sum():.0f})")
    problems = check_dag(net, outlet)
    if problems:
        say("check_dag: " + "; ".join(problems))
        raise SystemExit(1)

    zones = pd.read_csv(zones_dir / "zones_proposed.csv", index_col="node")["zone"]
    summary = pd.read_csv(zones_dir / "zones_summary.csv")
    sites = [outlet] + list(INLETS) + [n for n in summary["cut_node"] if n != outlet and n not in INLETS]
    if extra_sites:
        f = Path(extra_sites)
        extra = pd.read_csv(f)["node"].tolist() if f.suffix == ".csv" else f.read_text().split()
        missing = [n for n in extra if n not in net.node_index]
        if missing:
            say(f"extra sites not in the transport network, skipped: {missing}")
        sites += [n for n in dict.fromkeys(extra) if n not in sites and n in net.node_index]
    zone_names = sorted(z for z in zones.unique())
    pop = pd.read_csv(ROOT / "hydraulics" / "greenway" / "node_loading.csv", index_col="node")["population"]

    # Shedding source on the hydraulic grid, per zone at f = 1 [persons x pattern].
    pattern = np.asarray(params["loading"]["diurnal_pattern"])
    hour = ((DAY + net.t) % DAY // 3600).astype(int)
    shape = pattern[hour]
    src_nodes = [net.node_index[n] for n in pop.index if pop[n] > 0 and n in net.node_index]
    node_zone = np.array([zone_names.index(zones.get(n, "rest")) for n in net.nodes])
    node_pop = np.array([pop.get(n, 0.0) for n in net.nodes])
    k = rate_constant(params, "RNA")

    S_all = jnp.asarray(node_pop[:, None] * shape[None, :]).reshape(-1)  # every zone's source, at f = 1
    nz = len(zone_names)

    def contributions(log_k, op, Q, seg):
        """c[s, z] for both composite modes, at f = 1. One pass over the operator: each entry is summed into the
        (zone of its source node, site, output time) segment ``seg``. The entries, and the order in which each
        segment adds them, are those of op.arriving_mass_rate with the zone-z source (the other zones' entries
        only added zeros), so the result is bit-identical to one pass per zone."""
        kk = jnp.exp(log_k)
        n_s, n_o = len(op.samplers), len(op.t_out)
        vals = S_all[op.col] * op.w * jnp.exp(-kk * op.tau_days)
        rate_all = jax.ops.segment_sum(vals, seg, num_segments=nz * n_s * n_o).reshape(nz, n_s, n_o)
        out_flow, out_time = [], []
        for z in range(nz):
            rate = rate_all[z]  # (sites, n_out) persons-equivalent per s
            out_flow.append(rate.sum(axis=1) / Q.sum(axis=1))
            out_time.append(jnp.mean(rate / Q, axis=1))
        return jnp.stack(out_flow, axis=1), jnp.stack(out_time, axis=1)

    # The operator is built for a batch of sites at a time; a site's row does not depend on the others.
    batch = batch or len(sites)
    parts, Qs = [], []
    for b0 in range(0, len(sites), batch):
        chunk = sites[b0:b0 + batch]
        t0 = time.time()
        op = build_parcel_operator(net, chunk, outlet, (0.0, 2 * DAY), (DAY, 2 * DAY),
                                   params["hydraulics"]["min_velocity_m_s"], source_nodes=src_nodes)
        say(f"operator: {len(chunk)} sites, {len(op.row) / 1e6:.1f} M entries, built in {time.time() - t0:.0f} s; "
            f"max travel time {op.tau_days.max() * 24:.1f} h")
        Q = np.asarray(op.Q_out)
        t0 = time.time()
        seg = jnp.asarray(node_zone[op.col // op.n_t] * (len(chunk) * len(op.t_out)) + op.row)
        parts.append(jax.jvp(lambda lk, op=op, Q=Q, seg=seg: contributions(lk, op, Q, seg), (jnp.log(k),), (1.0,)))
        Qs.append(Q)
        say(f"contributions and d/dlog k in {time.time() - t0:.0f} s (k = {k:.4f} /d)")
        del op, seg
    c_flow, c_time = (jnp.concatenate([p[0][i] for p in parts]) for i in (0, 1))
    dc_flow, dc_time = (jnp.concatenate([p[1][i] for p in parts]) for i in (0, 1))
    Q = np.concatenate(Qs)
    results = {}
    for mode, c, dc in (("flow", c_flow, dc_flow), ("time", c_time, dc_time)):
        c, dc = np.asarray(c), np.asarray(dc)
        C = c.sum(axis=1, keepdims=True)
        W = c / C
        dk = dc.sum(axis=1) / C[:, 0]
        results[f"W_{mode}"], results[f"dk_{mode}"] = W, dk
        pd.DataFrame(W, index=sites, columns=zone_names).to_csv(OUT / f"representation_{mode}.csv", float_format="%.5f")
    # Each zone's share of the population upstream of each site, for over/under-representation
    # rho = r / p (nodes upstream through a split count in full).
    p_share = np.zeros((len(sites), len(zone_names)))
    for i, site in enumerate(sites):
        up = upstream_nodes(net, site)
        p_share[i] = np.bincount(node_zone[up], weights=node_pop[up], minlength=len(zone_names))
    results["p_share"] = p_share / p_share.sum(axis=1, keepdims=True)
    # Absolute contributions c[s, z] at f = 1 (for the detection analysis): arriving shedding,
    # in person-equivalents (each person sheds one unit per second on average over the diurnal pattern),
    # per m3 of flow. Times (shedding per person per second) x prevalence gives the composite concentration.
    np.savez(OUT / "sensitivities.npz", sites=np.array(sites), zones=np.array(zone_names), k=k, **results,
             Q_mean=Q.mean(axis=1), c_flow=np.asarray(c_flow), c_time=np.asarray(c_time))
    (OUT / "operator_summary.txt").write_text("\n".join(log))
    with np.printoptions(precision=3, suppress=True, linewidth=200):
        print(pd.DataFrame(results["W_flow"], index=sites, columns=zone_names).round(3).to_string())
        print("dlogC/dlogk (flow):", dict(zip(sites, np.round(results["dk_flow"], 4))))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out_file")
    ap.add_argument("--zones", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--sites", type=Path)
    ap.add_argument("--batch", type=int)
    a = ap.parse_args()
    main(a.out_file, a.zones, a.out, a.sites, a.batch)
