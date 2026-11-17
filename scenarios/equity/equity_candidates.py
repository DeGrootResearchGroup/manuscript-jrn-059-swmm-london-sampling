"""Preview: would a wider pool of candidate sampling sites help the minimax ("equal precision")
design? Pumping stations and flow-monitor maintenance holes are taken as convenient sites; general
maintenance holes are possible but harder to reach (roadways, private property).

Candidate pools, all within the Greenway catchment:
- current: the sites of the main design run (scenarios/greenway/sensitivities.npz: the plant, the
  plant inlets, and the zone outlets);
- + pumping stations (City nodes of type pump_station; private ones flagged and left out);
- + flow-monitor maintenance holes (City FlowMonitor flag);
- + off-road public maintenance holes: Location Boulevard, Park, City Land or Sidewalk (easier to reach
  than those in the roadway), and no drop structure, which the City of London Design Specifications &
  Requirements Manual, Ch. 3, §3.15.17(e), requires at maintenance holes used for City sampling.
Every new candidate needs at least MIN_POP people upstream (enough flow to sample, and enough
people for the sample to stand for its zone).

PREVIEW ONLY. The representation fractions of new sites are approximated by each zone's share of
the population upstream of the site (steady state, no transport or decay). The script prints how
well the proxy matches the transport model's representation fractions at the current sites. Flow splits are counted in full on each side, which overstates
upstream population below a split. The final answer needs greenway_sensitivities.py on the chosen
pool. Decay sensitivity dlogC/dlogk is set to the mean of the current sites (it is -0.01 to -0.05 and
the prior on k dominates). Noise: the plant value at the plant and inlets, the sewershed value
elsewhere (as greenway_design.py).

Designs: for each pool and budget, the optimal minimax allocation by convex relaxation
(equity_relax.py): fractional site-days, so a lower bound that integer plans approach (a greedy
search breaks near-ties by rounding noise and gives unstable results). Sites with at least half a
day are listed.

Reads: the network through hydraulics/greenway_data.py, hydraulics/greenway/node_loading.csv,
scenarios/zones/zones_proposed.csv, scenarios/greenway/sensitivities.npz, and
scenarios/equity/zone_indices.csv and zone_indicators.csv.
Writes (scenarios/equity/): candidates_min<MIN_POP>.csv (every candidate with type, access, upstream
population, and zone mix), candidates_minimax_min<MIN_POP>.csv (the preview designs per pool and
budget), and a printed summary. The default run, MIN_POP = POOL_MIN_POP = 5000, gives
candidates_min5000.csv, the wider candidate pool of equity_trunk_sites.py, equity_pool_filter.py, and
equity_alternatives.py (and of fig_candidates.pdf).
Run: python scenarios/equity/equity_candidates.py [MIN_POP] (under a minute), after equity_indices.py.
"""

import sys
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scenarios"))
sys.path.insert(0, str(ROOT / "scenarios" / "equity"))
import greenway_design as gd  # noqa: E402
from equity_minimax import concentration_index  # noqa: E402
from equity_relax import minimax_relaxed  # noqa: E402
from hydraulics.greenway_data import OUTLET, load_network  # noqa: E402
from scenarios.common import REST_MIN  # noqa: E402

OUT = ROOT / "scenarios" / "equity"
SNAPSHOTS = [30, 45, 100]
POOL_MIN_POP = 5000  # people upstream of any new candidate in the wider pool of the paper
MIN_POP = int(sys.argv[1]) if __name__ == "__main__" and len(sys.argv) > 1 else POOL_MIN_POP
OFF_ROAD = {"Boulevard", "Park", "City Land", "Sidewalk"}
CURRENT = [str(s) for s in np.load(ROOT / "scenarios" / "greenway" / "sensitivities.npz")["sites"]]


def design_zones(zp: pd.DataFrame) -> list[str]:
    """The zones the design estimates, from people per node per zone: every zone, and "rest" when it
    holds at least REST_MIN (scenarios/common.py) of the people (its population share stands in for its
    share of the plant composite)."""
    share = zp.sum() / zp.sum().sum()
    return [z for z in sorted(zp.columns) if z != "rest" or share[z] >= REST_MIN]


def main() -> None:
    net = load_network(lambda msg: None)
    G = net.catchment(OUTLET).graph
    N = net.nodes
    pop = pd.read_csv(ROOT / "hydraulics" / "greenway" / "node_loading.csv", index_col="node")["population"]
    pop = pop.reindex(list(G)).fillna(0.0)
    zone = pd.read_csv(ROOT / "scenarios" / "zones" / "zones_proposed.csv", index_col="node")["zone"].reindex(list(G))
    zp = pd.get_dummies(zone).mul(pop, axis=0)  # people per node per zone
    zones = design_zones(zp)

    def zone_mix(n):
        up = sorted(nx.ancestors(G, n) | {n})  # sorted: the same summation order on every run
        return zp.loc[up, zones].sum()

    cand = []
    for n in G:
        t = N.loc[n, "node_type"]
        name = str(N.loc[n, "name"] or "")
        kind = None
        if n in CURRENT:
            kind = "current"
        elif t == "pump_station":
            kind = "pump station (private)" if "private" in name.lower() or "mobile home" in name.lower() else "pump station"
        elif pd.notna(N.loc[n, "flow_monitor"]) and N.loc[n, "flow_monitor"] == 1:
            kind = "flow monitor"
        elif (t == "maintenance_hole" and N.loc[n, "access"] in OFF_ROAD
              and not (pd.notna(N.loc[n, "has_drop"]) and N.loc[n, "has_drop"] > 0)):
            kind = "off-road maintenance hole"
        if kind:
            cand.append(dict(node=n, kind=kind, name=name, access=N.loc[n, "access"], zone=zone[n]))
    c = pd.DataFrame(cand).set_index("node")
    mix = pd.DataFrame({n: zone_mix(n) for n in c.index}).T
    c["upstream_pop"] = mix.sum(axis=1)
    c = c[(c["kind"] == "current") | (c["upstream_pop"] >= MIN_POP)]
    W = mix.loc[c.index].div(mix.loc[c.index].sum(axis=1), axis=0)
    c = c.join(W.round(4))
    tag = f"_min{MIN_POP}"
    c.to_csv(OUT / f"candidates{tag}.csv")
    print("Candidates in the Greenway catchment (upstream population >= "
          f"{MIN_POP} for new sites):")
    print(c["kind"].value_counts().to_string())

    # Proxy check at the current sites.
    d = np.load(ROOT / "scenarios" / "greenway" / "sensitivities.npz")
    Wf = pd.DataFrame(d[f"W_{gd.COMPOSITE}"], index=d["sites"], columns=d["zones"])[zones].dropna()
    Wf = Wf.div(Wf.sum(axis=1), axis=0)
    err = (W.loc[Wf.index] - Wf).abs().max(axis=1)
    print(f"\nProxy vs W_flow at the current sites: max abs difference {err.max():.3f} (at {err.idxmax()}); "
          f"median {err.median():.3f}")
    dk0 = float(np.nanmean(d[f"dk_{gd.COMPOSITE}"]))

    zi = pd.read_csv(OUT / "zone_indices.csv", index_col=0).loc[zones, "onm_material"].to_numpy()
    zpop = pd.read_csv(OUT / "zone_indicators.csv", index_col=0).loc[zones, "population_da"].to_numpy()

    def run(pool_name, keep):
        sites = [s for s in c.index if keep(c.loc[s])]
        sites = [OUTLET] + [s for s in sites if s != OUTLET and W.loc[s].sum() > 0]
        Wp = W.loc[sites].to_numpy()
        dkp = np.full(len(sites), dk0)
        sigma = np.array([gd.NOISE["sigma_ln_plant"] if s in gd.NOISE["plant_sites"] else gd.NOISE["sigma_ln_upstream"]
                          for s in sites])
        rows = []
        for n in SNAPSHOTS:
            w, sd = minimax_relaxed(Wp, dkp, sigma, n, must={0: 1})
            used = [k for k in np.argsort(-w) if w[k] >= 0.5]
            rows.append(dict(pool=pool_name, candidates=len(sites), site_days=n, max_sd=sd.max(), min_sd=sd.min(),
                             worst_zone=zones[int(np.argmax(sd))], ratio=sd.max() / sd.min(),
                             ci_material=concentration_index(sd ** 2, zi, zpop),
                             new_sites_used=sum(1 for k in used if c.loc[sites[k], "kind"] != "current"),
                             plan="; ".join(f"{sites[k]} [{c.loc[sites[k], 'kind']}] {w[k]:.1f}" for k in used)))
        return rows

    pools = {
        "current sites (proxy W)": lambda r: r["kind"] == "current",
        "+ pumping stations": lambda r: r["kind"] in ("current", "pump station"),
        "+ pumping stations + flow monitors": lambda r: r["kind"] in ("current", "pump station", "flow monitor"),
        "+ off-road maintenance holes too": lambda r: r["kind"] in ("current", "pump station", "flow monitor", "off-road maintenance hole"),
    }
    res = pd.DataFrame([row for p, keep in pools.items() for row in run(p, keep)])
    res.to_csv(OUT / f"candidates_minimax{tag}.csv", index=False, float_format="%.4f")
    print()
    print(res.drop(columns="plan").to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    for p in pools:
        print(f"\n{p}, 100 site-days: {res[(res['pool'] == p) & (res['site_days'] == 100)]['plan'].iloc[0]}")


if __name__ == "__main__":
    main()
