"""The ON-Marg alternative zoning with any very small zone merged, ready for the design scripts. The
merged zoning is the alternative zoning compared in equity_alternatives.py.

A zone (other than "rest") holding less than MIN_SHARE of the catchment population would be poorly
estimated by construction. Each such zone is merged with the smallest zone that drains into it: the
merged zone keeps that zone's name and takes the small zone's cut node, so it still drains out
through one node. When no zone is that small, the zoning is passed through unchanged.

Outputs in scenarios/equity/zoning_onm_material_merged/: zones_proposed.csv and zones_summary.csv in
the format of scenarios/zones/, and comparison.txt (R^2 of the main and merged zonings).

Run: python scenarios/equity/equity_zoning_merge.py
"""

import sys
from pathlib import Path

import networkx as nx
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scenarios" / "equity"))
from equity_zoning import EQ, da_values, node_moments, r2  # noqa: E402
from hydraulics.build_greenway import OUTLET, load_network  # noqa: E402

SRC = EQ / "zoning_onm_material"
MIN_SHARE = 0.025


def main() -> None:
    out = EQ / "zoning_onm_material_merged"
    out.mkdir(exist_ok=True)
    zones = pd.read_csv(SRC / "zones_proposed.csv", index_col="node")["zone"]
    s = pd.read_csv(SRC / "zones_summary.csv")
    net = load_network(lambda msg: None)
    G = net.catchment(OUTLET).graph
    merged = []
    for small in s.loc[(s.zone != "rest") & (s.share < MIN_SHARE), "zone"]:
        cut_small = s.set_index("zone").loc[small, "cut_node"]
        above = nx.ancestors(G, cut_small)
        feeders = s[(s.zone != small) & s.cut_node.isin(above)].sort_values("population")
        if feeders.empty:
            continue
        into = feeders["zone"].iloc[0]
        zones = zones.replace({small: into})
        s = s[s.zone != small].copy()
        s.loc[s.zone == into, "cut_node"] = cut_small
        merged.append(f"{small} into {into}")
    m = node_moments(net, G, da_values("onm_material"))
    pop = pd.read_csv(ROOT / "hydraulics" / "greenway" / "node_loading.csv", index_col="node")["population"]
    pop = pop.reindex(list(G)).fillna(0.0)
    s["population"] = s["zone"].map(pop.groupby(zones.reindex(pop.index)).sum())
    s["share"] = s["population"] / pop.sum()
    s["nodes"] = s["zone"].map(zones.value_counts())
    s["cut_name"] = s["cut_node"].map(net.nodes["name"]).fillna("")
    mz = m.groupby(zones.reindex(m.index)).sum()
    s["onm_material"] = s["zone"].map(mz["S1"] / mz["P"])
    zones.rename_axis("node").to_csv(out / "zones_proposed.csv")
    s.to_csv(out / "zones_summary.csv", index=False, float_format="%.4f")
    main_zones = pd.read_csv(ROOT / "scenarios" / "zones" / "zones_proposed.csv", index_col="node")["zone"]
    lines = [f"main trunk zoning: R^2 = {r2(main_zones.to_dict(), m):.3f}",
             f"ON-Marg zoning, merged: {', '.join(merged) or 'none (no zone below MIN_SHARE)'}; {len(s) - 1} zones + rest, R^2 = {r2(zones.to_dict(), m):.3f}, "
             f"zone means {s['onm_material'].min():.3f} to {s['onm_material'].max():.3f}", "",
             s.to_string(index=False, float_format=lambda v: f"{v:,.3f}")]
    (out / "comparison.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
