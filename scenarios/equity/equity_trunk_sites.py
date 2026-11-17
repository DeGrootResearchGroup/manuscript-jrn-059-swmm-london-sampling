"""Targeted search for sampling maintenance holes in the hard, marginalized zones. The minimax
design's worst zones are those resolved only by differencing nested sites, and they have few
convenient candidate sites among the pumping stations, flow-monitor maintenance holes, and off-road
public maintenance holes of equity_candidates.py. The target zones are the N_TARGETS zones with
the largest SD in the optimal minimax allocation of BUDGET site-days over the current sites. Every
node in these zones is considered, whatever its access, so the field check can start from the best.
The best site that sees at least half of its zone is added to the wider pool of
equity_alternatives.py (best_trunk_site.txt), and the extra sites of that pool are written to
pool_min5000/sites.txt (see below).

A node is a candidate for target zone z if at least MIN_SHARE of the people upstream of it are in z
and at least MIN_POP people are upstream. Each candidate is added on its own to the current
sites, and the optimal minimax allocation of BUDGET site-days is found by convex relaxation
(equity_relax.py; proxy W as equity_candidates.py). The score is the worst zone SD then, compared
with the current sites alone; days_at_site is the (fractional) share the optimum gives the new site.

PREVIEW: proxy representation fractions (upstream population shares), so the same caveats as
equity_candidates.py apply.

The wider pool. pool_min5000/sites.txt lists, one node per line, the sites added to the current
sites for the "pool" case of equity_alternatives.py: every new candidate of
candidates_min<POOL_MIN_POP>.csv (equity_candidates.py: pumping stations other than private ones,
flow-monitor maintenance holes, and off-road public maintenance holes with no drop structure, each with
at least POOL_MIN_POP people upstream), in alphabetical order, then the best trunk site found here.
It is the --sites file of the transport run of that case,
    python scenarios/greenway_sensitivities.py OUT_FILE --sites scenarios/equity/pool_min5000/sites.txt
        --out scenarios/equity/pool_min5000/greenway
which adds these sites after the current ones; equity_pool_filter.py then drops the new sites whose
modelled flow serves fewer than POOL_MIN_POP people.

Reads: the network through hydraulics/greenway_data.py, hydraulics/greenway/node_loading.csv,
scenarios/zones/zones_proposed.csv, scenarios/greenway/sensitivities.npz, data/Sewer_Manholes_SAN.geojson
(street names), and scenarios/equity/candidates_min5000.csv.
Writes (scenarios/equity/): trunk_sites.csv (every candidate with access, drop structure, depth,
street, and score; read by paper/make_paper_values.py and fig_candidates.pdf), best_trunk_site.txt (read
by paper/make_paper_values.py), pool_min5000/sites.txt, and a printed top list per target zone.
Run: python scenarios/equity/equity_trunk_sites.py (about a minute), after equity_candidates.py.
"""

import sys
from pathlib import Path

import geopandas as gpd
import networkx as nx
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scenarios"))
sys.path.insert(0, str(ROOT / "scenarios" / "equity"))
import greenway_design as gd  # noqa: E402
from equity_candidates import CURRENT, POOL_MIN_POP, design_zones  # noqa: E402
from equity_relax import minimax_relaxed  # noqa: E402
from hydraulics.greenway_data import OUTLET, load_network  # noqa: E402

OUT = ROOT / "scenarios" / "equity"
N_TARGETS = 4
MIN_SHARE, MIN_POP = 0.5, 3000
BUDGET = 45
TOP = 6


def write_pool_sites(best: str) -> None:
    """pool_min5000/sites.txt: the new candidates of the wider pool, alphabetically, then the best trunk site."""
    c = pd.read_csv(OUT / f"candidates_min{POOL_MIN_POP}.csv", index_col="node")
    new = sorted(str(n) for n in c.index[~c["kind"].isin(["current", "pump station (private)"])])
    folder = OUT / f"pool_min{POOL_MIN_POP}"
    folder.mkdir(exist_ok=True)
    (folder / "sites.txt").write_text("\n".join(new + [best]) + "\n")


def main() -> None:
    net = load_network(lambda msg: None)
    G = net.catchment(OUTLET).graph
    N = net.nodes
    pop = pd.read_csv(ROOT / "hydraulics" / "greenway" / "node_loading.csv", index_col="node")["population"]
    pop = pop.reindex(list(G)).fillna(0.0)
    zone = pd.read_csv(ROOT / "scenarios" / "zones" / "zones_proposed.csv", index_col="node")["zone"].reindex(list(G))
    zp = pd.get_dummies(zone).mul(pop, axis=0)
    zones = design_zones(zp)
    zp = zp[zones]

    def upstream(nodes):
        # sorted, so that the sum runs in the same order on every run (set order depends on string hashing)
        M = pd.DataFrame({n: zp.loc[sorted(nx.ancestors(G, n) | {n})].sum() for n in nodes}).T
        return M, M.sum(axis=1), M.div(M.sum(axis=1).replace(0, np.nan), axis=0)

    M, tot, share = upstream([n for n in CURRENT if n in G])

    d = np.load(ROOT / "scenarios" / "greenway" / "sensitivities.npz")
    dk0 = float(np.nanmean(d[f"dk_{gd.COMPOSITE}"]))

    def worst_sd(sites):
        Wp = share.loc[sites, zones].fillna(0.0).to_numpy()
        sigma = np.array([gd.NOISE["sigma_ln_plant"] if s in gd.NOISE["plant_sites"] else gd.NOISE["sigma_ln_upstream"]
                          for s in sites])
        w, sd = minimax_relaxed(Wp, np.full(len(sites), dk0), sigma, BUDGET, must={0: 1}, iters=1500)
        return sd.max(), zones[int(np.argmax(sd))], w[-1], sd

    base = [OUTLET] + [s for s in CURRENT if s != OUTLET and tot.get(s, 0) > 0]
    b_sd, b_zone, _, b_sds = worst_sd(base)
    targets = [zones[i] for i in np.argsort(-b_sds)[:N_TARGETS]]
    print(f"current sites (proxy W), optimal minimax at {BUDGET} site-days: worst zone SD {b_sd:.3f} ({b_zone}); "
          f"targets {targets}")
    M2, tot2, share2 = upstream([n for n in G if zone[n] in targets and n not in M.index])
    M, tot, share = pd.concat([M, M2]), pd.concat([tot, tot2]), pd.concat([share, share2])

    mh = gpd.read_file(ROOT / "data" / "Sewer_Manholes_SAN.geojson")
    key = "GIS_ID" if mh["GIS_ID"].astype(str).isin(N.index).sum() > mh["GIS_FeatureKey"].astype(str).isin(N.index).sum() else "GIS_FeatureKey"
    street = mh.assign(k=mh[key].astype(str)).drop_duplicates("k").set_index("k")[["StreetName", "CrossStreetName"]]

    out = []
    for z in targets:
        cands = share.index[(share[z] >= MIN_SHARE) & (tot >= MIN_POP) & ~share.index.isin(CURRENT)]
        for n in cands:
            sd, wz, days, _ = worst_sd(base + [n])
            out.append(dict(target=z, node=n, node_type=N.loc[n, "node_type"], access=N.loc[n, "access"],
                            drop=N.loc[n, "has_drop"], depth=N.loc[n, "depth"], flow_monitor=N.loc[n, "flow_monitor"],
                            street=street["StreetName"].get(n), cross=street["CrossStreetName"].get(n),
                            upstream_pop=tot[n], share_target=share.loc[n, z],
                            pct_of_zone=M.loc[n, z] / zp[z].sum(), worst_sd=sd, worst_zone=wz, days_at_site=days))
    t = pd.DataFrame(out).sort_values(["target", "worst_sd"])
    t.to_csv(OUT / "trunk_sites.csv", index=False, float_format="%.4f")
    best = t[t["pct_of_zone"] >= 0.5].sort_values("worst_sd").iloc[0]
    (OUT / "best_trunk_site.txt").write_text(f"{best['node']}\n")
    write_pool_sites(best["node"])
    print(f"\nbest site seeing at least half of its zone: {best['node']} ({best['target']}, "
          f"{best['pct_of_zone']:.0%} of the zone; worst zone SD {best['worst_sd']:.3f})")
    for z in targets:
        s = t[t["target"] == z]
        print(f"\n{z}: {len(s)} candidates (>= {MIN_SHARE:.0%} of upstream people in {z}, >= {MIN_POP} people); best {TOP}:")
        print(s.head(TOP).drop(columns="target").to_string(index=False, float_format=lambda x: f"{x:.3f}"))


if __name__ == "__main__":
    main()
