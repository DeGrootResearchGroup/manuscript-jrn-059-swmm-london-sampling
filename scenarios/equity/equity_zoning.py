"""An equity-informed alternative zoning: zone cuts chosen on the
sewer graph so that zones differ as much as possible in a socio-economic indicator, instead of by
trunk connection and population alone. The main trunk zoning is unchanged; this writes an
alternative beside it. The onm_material zoning, with its smallest zone merged by
equity_zoning_merge.py, is the alternative zoning compared in equity_alternatives.py.

Cut rule (the zone-membership rule of scenarios/propose_zones.py, with a different choice of cut):
a zone is a cut node plus everything upstream of it not already in a zone, so each zone drains out
through its one cut node. Repeatedly, among unassigned nodes whose unassigned upstream population is
LO to HI of the catchment total, cut at the node that maximizes the between-zone sum of squares it
would add, P_z (m_z - M)^2, where P_z and m_z are the candidate zone's population and its
population-weighted mean indicator and M the catchment mean (Ward's criterion). Stop when no node
qualifies; what is left forms the 'rest' zone around the plant, as in scenarios/propose_zones.py.
'rest' is a hypothesis zone like the others (greenway_design.py keeps it when it carries at least
REST_MIN of the plant composite). Indicator per node: the population-weighted mean of the DA values
of the people loaded there (the model's block allocation, hydraulics/build_greenway.py:
pipe_population, with each block taking its DA's value).

Score of a zoning: R^2, the share of the person-level variance of the DA indicator that lies between
zones (1 = zones perfectly uniform inside).

Outputs in scenarios/equity/zoning_<indicator>/: zones_proposed.csv and zones_summary.csv in the same
format as scenarios/zones/ (so the design scripts can read them), and comparison.txt.

Run: python scenarios/equity/equity_zoning.py [lim_at|onm_material] [LO]
(LO: smallest zone as a share of the catchment population, default 0.05; smaller gives more zones)
"""

import sys
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from hydraulics.build_greenway import OUTLET, load_network, pipe_population  # noqa: E402

EQ = ROOT / "scenarios" / "equity"
LO, HI = 0.05, 0.20  # as propose_zones.py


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


def search(G, m: pd.DataFrame, lo: float = LO) -> tuple[dict, list]:
    total = m["P"].sum()
    M = m["S1"].sum() / total
    unassigned = set(G)
    zone_of, cuts = {}, []
    up = {n: nx.ancestors(G, n) | {n} for n in G}
    while True:
        best, best_key = None, None
        for n in unassigned:
            if n == OUTLET:
                continue
            s = m.loc[list(up[n] & unassigned)].sum()
            if not (lo * total <= s["P"] <= HI * total):
                continue
            key = (-s["P"] * (s["S1"] / s["P"] - M) ** 2, n)
            if best_key is None or key < best_key:
                best, best_key = n, key
        if best is None:
            break
        name = f"E{len(cuts) + 1:02d}"
        members = up[best] & unassigned
        zone_of.update({k: name for k in members})
        unassigned -= members
        cuts.append((name, best))
    zone_of.update({k: "rest" for k in unassigned})
    cuts.append(("rest", OUTLET))
    return zone_of, cuts


def main(name: str, lo: float = LO) -> None:
    out = EQ / (f"zoning_{name}" if lo == LO else f"zoning_{name}_lo{lo:.2f}")
    out.mkdir(exist_ok=True)
    net = load_network(lambda msg: None)
    G = net.catchment(OUTLET).graph
    m = node_moments(net, G, da_values(name))
    pop = pd.read_csv(ROOT / "hydraulics" / "greenway" / "node_loading.csv", index_col="node")["population"]
    pop = pop.reindex(list(G)).fillna(0.0)

    main_zones = pd.read_csv(ROOT / "scenarios" / "zones" / "zones_proposed.csv", index_col="node")["zone"]
    zone_of, cuts = search(G, m, lo)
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
    main(sys.argv[1] if len(sys.argv) > 1 else "lim_at", float(sys.argv[2]) if len(sys.argv) > 2 else LO)
