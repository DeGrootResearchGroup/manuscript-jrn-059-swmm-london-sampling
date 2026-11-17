"""An equity-informed alternative zoning: zone cuts chosen on the
sewer graph so that zones differ as much as possible in a socio-economic indicator, instead of by
trunk connection and population alone. The main trunk zoning is unchanged; this writes an
alternative beside it. The onm_material zoning (LO = 5 %) is the
alternative zoning compared in equity_alternatives.py; the runs with LO = 3 % and 2 % give the R^2
values of the smaller lower bounds quoted in the paper.

Cut rule (the drainage trees, eligible cut nodes, and zone membership of scenarios/propose_zones.py,
with a different objective): each sampled sewer arriving at the plant is cut on its own, and a zone
is a cut node plus everything upstream of it down to the next cut, so each zone drains out through
its one cut node; what the cuts leave of each arriving sewer is its own zone, cut at the sewer's
sampled site. The cuts solve a form of the p-regions problem (Duque, Church and Middleton, 2011) exactly,
as a mixed-integer linear program (scipy's HiGHS): ZONE_COUNT zones, each LO to HI of the catchment
population, that minimize the within-zone heterogeneity sum_{i<j same zone} p_i p_j (x_i - x_j)^2 over the
units i of the tree contracted to the candidate cuts (each unit: the people that drain to it first,
p_i, and their mean indicator x_i). On a tree, units i and j share a zone exactly when no cut lies on
the paths from each down to where they meet (that node excluded), so t_ij >= 1 - (sum of those
cuts' x) makes t_ij their co-membership. The population weights, the size bounds, and this tree-cut
contiguity are this study's own; Duque et al. minimize unweighted pairwise dissimilarities and enforce
contiguity by tour-breaking, ordering, or flow constraints. The nodes below the sampled sites hold no
people and are 'rest', as in scenarios/propose_zones.py. Indicator per node: the population-weighted mean of the DA
values of the people loaded there (the model's block allocation, hydraulics/greenway_data.py:
pipe_population, with each block taking its DA's value).

Score of a zoning: R^2, the share of the person-level variance of the DA indicator that lies between
zones (1 = zones perfectly uniform inside).

Reads: the network and block allocation through hydraulics/greenway_data.py,
hydraulics/greenway/node_loading.csv, scenarios/zones/zones_proposed.csv and zones_summary.csv, and the
DA indicator (onm_material: scenarios/equity/indices/on_marg_2021/index-on-marg.xlsx, not distributed,
see data/README.md; lim_at: scenarios/equity/da_indicators.csv from equity_explore.py).
Writes scenarios/equity/zoning_<indicator>/ (with the suffix _lo<LO> when LO is not 0.05):
zones_proposed.csv and zones_summary.csv in the same format as scenarios/zones/ (so the design scripts
can read them), and comparison.txt (read by paper/make_paper_values.py for onm_material at LO = 0.05,
0.03, and 0.02).
Run: python scenarios/equity/equity_zoning.py [onm_material|lim_at] [LO]
(default onm_material and 0.05; LO is the smallest zone as a share of the catchment population). The
paper uses the runs onm_material, onm_material 0.03, and onm_material 0.02 (each about a minute).
"""

import sys
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import lil_matrix

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from hydraulics.greenway_data import OUTLET, load_network, pipe_population  # noqa: E402
import scenarios.propose_zones as pz  # noqa: E402
from scenarios.propose_zones import eligible  # noqa: E402

EQ = ROOT / "scenarios" / "equity"
ZONE_COUNT = 14  # as the main zoning (propose_zones.ZONE_COUNT)
LO, HI = 0.05, 0.15


def da_values(name: str) -> pd.Series:
    if name == "lim_at":
        d = pd.read_csv(EQ / "da_indicators.csv", index_col=0)
        x = d["v_CA21_1025"] / d["v_CA21_1010"].replace(0, np.nan)
    else:
        om = pd.read_excel(EQ / "indices" / "on_marg_2021" / "index-on-marg.xlsx", sheet_name="DA_2021")
        x = om.set_index("DAUID")["material_resources_DA21"]
    x.index = x.index.astype(str)
    return x


def node_moments(net, G, x: pd.Series) -> pd.DataFrame:
    """Per node: people with a value (P), sum of people*x (S1) and of people*x^2 (S2)."""
    pipes = pipe_population(net)  # one row per pipe and block it serves
    up = pd.Series({k: u for u, _, k in G.edges(keys=True)})  # pipe -> upstream node
    p = pipes[pipes.index.isin(up.index)]
    e = pd.DataFrame({"up": up.reindex(p.index).to_numpy(), "people": p["population"].to_numpy(),
                      "x": p["da"].astype(str).map(x).to_numpy()})
    e = e[e["x"].notna() & (e["people"] > 0)]
    m = pd.DataFrame({"P": e["people"], "S1": e["people"] * e["x"], "S2": e["people"] * e["x"] ** 2,
                      "node": e["up"]}).groupby("node").sum()
    return m.reindex(list(G)).fillna(0.0)


def r2(zone_of: dict, m: pd.DataFrame) -> float:
    z = m.groupby(pd.Series(zone_of).reindex(m.index)).sum()
    P, S1, S2 = m.sum()
    between = (z["S1"] ** 2 / z["P"]).sum() - S1 ** 2 / P
    return between / (S2 - S1 ** 2 / P)


def search(G, m: pd.DataFrame, pop: pd.Series, ok: set, lo: float = LO) -> tuple[dict, list]:
    """The p-regions cuts (see the docstring). m: people with an indicator value and their moments per node;
    pop: all people per node (for the zone sizes)."""
    T = pz.drainage_tree(G)
    w = pop / pop.sum()
    V, par, _, up = pz.contract(T, w, ok, lo)
    keep = set(V)
    inside = set().union(*({r} | nx.ancestors(T, r) for r in pz.ROOTS))
    order = [v for v in nx.topological_sort(T) if v in inside]
    near = {}
    for v in reversed(order):
        near[v] = v if v in keep else near[next(T.successors(v))]
    unit = pd.Series(near)
    own_w = w.reindex(unit.index).groupby(unit).sum().reindex(V).fillna(0.0).to_numpy()
    mu = m.reindex(unit.index).groupby(unit).sum().reindex(V).fillna(0.0)
    pP = (mu["P"] / m["P"].sum()).to_numpy()
    xbar = (mu["S1"] / mu["P"].replace(0, np.nan)).fillna(0.0).to_numpy()
    ix = {v: i for i, v in enumerate(V)}
    n = len(V)
    upk = np.array([up[v] for v in V])
    # Path from each unit down to its root, on the contracted tree.
    down = {}
    for v in V:
        path, d = [v], v
        while d in par:
            d = par[d]
            path.append(d)
        down[v] = path
    pairs = []
    for a_ in range(n):
        for b_ in range(a_ + 1, n):
            pa, pb = down[V[a_]], down[V[b_]]
            if pa[-1] != pb[-1]:
                continue  # different arriving sewers: never one zone
            sb = set(pb)
            meet = next(u for u in pa if u in sb)
            on = pa[:pa.index(meet)] + pb[:pb.index(meet)]
            d_ab = pP[a_] * pP[b_] * (xbar[a_] - xbar[b_]) ** 2
            if d_ab > 0:
                pairs.append((a_, b_, [ix[u] for u in on], d_ab))
    X, Z, Y, Tt = 0, n, 2 * n, 3 * n
    N = 3 * n + len(pairs)
    A = lil_matrix((5 * n + 1 + len(pairs), N))
    lo_, hi_ = [], []
    for v in V:
        i, r = ix[v], 5 * ix[v]
        A[r, Y + i] = A[r, Z + i] = 1
        if v in par:
            A[5 * ix[par[v]], Y + i] = -1
        A[r + 1, Z + i], A[r + 1, X + i] = 1, -upk[i]      # z <= up x
        A[r + 2, Y + i], A[r + 2, X + i] = 1, upk[i]       # y <= up (1 - x)
        A[r + 3, Z + i], A[r + 3, X + i] = 1, -lo          # z >= LO x
        A[r + 4, Z + i], A[r + 4, X + i] = 1, -HI          # z <= HI x
        lo_ += [own_w[i], -np.inf, -np.inf, 0, -np.inf]
        hi_ += [own_w[i], 0, upk[i], np.inf, 0]
    A[5 * n, X:X + n] = 1
    lo_ += [ZONE_COUNT]; hi_ += [ZONE_COUNT]
    for q, (_, _, on, _) in enumerate(pairs):    # t >= 1 - sum of the cuts between
        r = 5 * n + 1 + q
        A[r, Tt + q] = 1
        for u in on:
            A[r, X + u] = 1
        lo_ += [1]; hi_ += [np.inf]
    lb, ub = np.zeros(N), np.r_[np.ones(n), upk, upk, np.ones(len(pairs))]
    lb[[X + ix[r] for r in pz.ROOTS]] = 1
    c = np.zeros(N)
    c[Tt:] = [d for *_, d in pairs]
    integ = np.r_[np.ones(n), np.zeros(2 * n + len(pairs))]
    sol = milp(c, constraints=[LinearConstraint(A.tocsr(), lo_, hi_)], integrality=integ,
               bounds=Bounds(lb, ub), options=dict(disp=False, mip_rel_gap=0))
    assert sol.status == 0, sol.message
    cuts = [v for v in V if sol.x[X + ix[v]] > 0.5]
    print(f"p-regions: {n} candidate cuts, {len(pairs)} pairs; zones "
          f"{sol.x[Z:Z + n][sol.x[X:X + n] > 0.5].min():.1%} to {sol.x[Z:Z + n][sol.x[X:X + n] > 0.5].max():.1%}")
    zone_of, out = pz.assign(T, pop, cuts)
    name = {z: f"E{i + 1:02d}" for i, (z, _, _) in enumerate(out[:-1])}
    name["rest"] = "rest"
    return {k: name[v] for k, v in zone_of.items()}, [(name[z], c_) for z, c_, _ in out]


def main(name: str, lo: float = LO) -> None:
    out = EQ / (f"zoning_{name}" if lo == LO else f"zoning_{name}_lo{lo:.2f}")
    out.mkdir(exist_ok=True)
    net = load_network(lambda msg: None)
    G = net.catchment(OUTLET).graph
    m = node_moments(net, G, da_values(name))
    pop = pd.read_csv(ROOT / "hydraulics" / "greenway" / "node_loading.csv", index_col="node")["population"]
    pop = pop.reindex(list(G)).fillna(0.0)

    main_zones = pd.read_csv(ROOT / "scenarios" / "zones" / "zones_proposed.csv", index_col="node")["zone"]
    zone_of, cuts = search(G, m, pop, eligible(net, G), lo)
    zones = pd.Series(zone_of, name="zone").rename_axis("node").sort_index()
    zones.to_csv(out / "zones_proposed.csv")
    s = pd.DataFrame(cuts, columns=["zone", "cut_node"])
    s["population"] = s["zone"].map(pop.groupby(zones).sum())
    s["share"] = s["population"] / pop.sum()
    s["nodes"] = s["zone"].map(zones.value_counts())
    s["cut_name"] = s["cut_node"].map(net.nodes["name"]).fillna("")
    mz = m.groupby(zones.reindex(m.index)).sum()
    s[name] = s["zone"].map(mz["S1"] / mz["P"])
    s.to_csv(out / "zones_summary.csv", index=False, float_format="%.4f")

    mm = m.groupby(main_zones.reindex(m.index).fillna("rest")).sum()
    shared = sorted(set(s["cut_node"]) & set(pd.read_csv(ROOT / "scenarios" / "zones" / "zones_summary.csv")["cut_node"]))
    lines = [
        f"indicator {name}; catchment mean {m['S1'].sum() / m['P'].sum():.4f}",
        f"main trunk zoning: {main_zones.nunique() - 1} zones + rest, R^2 = {r2(main_zones.to_dict(), m):.3f}, "
        f"zone means {(mm['S1'] / mm['P']).min():.3f} to {(mm['S1'] / mm['P']).max():.3f}",
        f"indicator zoning (zone size {lo:.0%}-{HI:.0%}):  {len(cuts) - 1} zones + rest, R^2 = {r2(zone_of, m):.3f}, "
        f"zone means {s[name].min():.3f} to {s[name].max():.3f}",
        f"cut nodes shared with the main zoning: {shared}",
        "",
        s.to_string(index=False, float_format=lambda v: f"{v:,.3f}"),
    ]
    (out / "comparison.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "onm_material", float(sys.argv[2]) if len(sys.argv) > 2 else LO)
