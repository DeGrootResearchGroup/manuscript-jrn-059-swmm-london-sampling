"""Shedding zones for the Greenway catchment: trunk sub-catchments of ~5-20 % of the population
each.

Rule: repeatedly cut at the node whose unassigned upstream population is closest to TARGET of the
catchment total, among nodes with LO to HI of it; the cut node and everything upstream of
it that isn't in a zone yet form the zone. What's left when no node qualifies is the 'rest' zone
around the plant. At a flow split, a node upstream of two cuts goes to the first zone cut.
Population per node from hydraulics/greenway/node_loading.csv; topology from swmmbuilder with the
same loop fixes as hydraulics/build_greenway.py.

Outputs: scenarios/zones/zones_proposed.csv (node, zone), zones_summary.csv, and zones_proposed.png.
Without options the rule searches for new cuts. Run with --fixed to reproduce the zones used in the
paper: the cuts are taken from APPROVED_CUTS and only zone membership is recomputed.
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from matplotlib.collections import LineCollection

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from figures.basemap import METRIC_CRS, draw_basemap, load_basemap  # noqa: E402
from hydraulics.build_greenway import OUTLET, load_network  # noqa: E402

OUT = ROOT / "scenarios" / "zones"
LO, HI = 0.05, 0.20
TARGET = 1 / 13  # aiming for ~12-15 zones


def propose(G: nx.MultiDiGraph, pop: pd.Series) -> tuple[dict, list]:
    total = pop.sum()
    unassigned = set(G)
    zone_of, cuts = {}, []
    up = {n: nx.ancestors(G, n) | {n} for n in G}
    while True:
        best, best_pop, best_key = None, 0.0, None
        for n in unassigned:
            p = pop.reindex(list(up[n] & unassigned)).sum()
            # Ties (chains with no population) go to the most downstream node, then by ID, so the
            # cut is the same every run and sits where the zone's flow is gathered.
            key = (round(abs(p - TARGET * total), 6), -len(up[n]), n)
            if LO * total <= p <= HI * total and n != OUTLET and (best_key is None or key < best_key):
                best, best_pop, best_key = n, p, key
        if best is None:
            break
        name = f"Z{len(cuts) + 1:02d}"
        members = up[best] & unassigned
        for m in members:
            zone_of[m] = name
        unassigned -= members
        cuts.append((name, best, best_pop))
    for m in unassigned:
        zone_of[m] = "rest"
    cuts.append(("rest", OUTLET, pop.reindex(list(unassigned)).sum()))
    return zone_of, cuts, up


# The cuts of the zones used in the paper, as cut nodes in cut order. With --fixed, zone membership
# is recomputed from these on the current network instead of searching for new cuts. Remade
# 2026-11-04 by the rule above on the dissemination-block population and the network with reused
# node IDs split; the earlier cuts (DA population) were OS1629, OS1425, OK330, WO582, WM1369,
# WM1529, OK332, CV2, WT1421, WO635, WT7027, WT277, and WT1392.
APPROVED_CUTS = ["CV114", "OS739", "OS1134", "WO582", "WO635", "WT7027", "WT277", "WM1369", "WM594",
                 "CH70", "OK78", "WT1769"]


def assign(G: nx.MultiDiGraph, pop: pd.Series, cut_nodes: list[str]) -> tuple[dict, list]:
    """Zones from given cut nodes, by the same rule as propose(): each cut takes itself and its
    upstream nodes not already in a zone."""
    unassigned = set(G)
    zone_of, cuts = {}, []
    up = {n: nx.ancestors(G, n) | {n} for n in G}
    for i, n in enumerate(cut_nodes):
        name = f"Z{i + 1:02d}"
        members = up[n] & unassigned
        for m in members:
            zone_of[m] = name
        unassigned -= members
        cuts.append((name, n, pop.reindex(list(members)).sum()))
    for m in unassigned:
        zone_of[m] = "rest"
    cuts.append(("rest", OUTLET, pop.reindex(list(unassigned)).sum()))
    return zone_of, cuts, up


def main(fixed: bool = False) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    net = load_network(lambda msg: None)
    sub = net.catchment(OUTLET)
    G = sub.graph
    pop = pd.read_csv(ROOT / "hydraulics" / "greenway" / "node_loading.csv", index_col="node")["population"]
    pop = pop.reindex(list(G)).fillna(0.0)
    zone_of, cuts, up = assign(G, pop, APPROVED_CUTS) if fixed else propose(G, pop)

    zones = pd.Series(zone_of, name="zone").rename_axis("node").sort_index()
    zones.to_csv(OUT / "zones_proposed.csv")
    summary = pd.DataFrame(cuts, columns=["zone", "cut_node", "population"])
    summary["share"] = summary["population"] / pop.sum()
    summary["nodes"] = summary["zone"].map(zones.value_counts())
    summary["cut_name"] = summary["cut_node"].map(net.nodes["name"]).fillna("")
    summary.to_csv(OUT / "zones_summary.csv", index=False, float_format="%.4f")
    print(summary.to_string(index=False, float_format=lambda x: f"{x:,.3f}"))

    # Map.
    P = net.full_data.set_index("pipe_id").to_crs(METRIC_CRS)
    edges = [(u, k) for u, _, k in G.edges(keys=True)]
    names = sorted(set(zones), key=lambda z: (z == "rest", z))
    # 13 distinct hues (no light/dark pairs of one hue), the rest zone in grey.
    palette = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2", "#17becf",
               "#bcbd22", "#000080", "#ff1493", "#006400", "#b8860b"]
    colour = {z: ("0.55" if z == "rest" else palette[i % len(palette)]) for i, z in enumerate(names)}
    fig, ax = plt.subplots(figsize=(10, 10))
    layers = load_basemap()
    draw_basemap(ax, layers, minor_roads=False, scale=0.6)
    # Line width by the population upstream of each pipe (sqrt), so the drainage tree reads
    # continuously from each zone to the plant, through force mains (dashed) too.
    total = pop.sum()
    lines, colours, widths, dashed = [], [], [], []
    for u, k in edges:
        geom = P.geometry[k]
        share = pop.reindex(list(up[u])).sum() / total
        w = 0.3 + 4.7 * np.sqrt(share)
        for part in getattr(geom, "geoms", [geom]):
            lines.append(np.asarray(part.coords))
            colours.append(colour[zone_of[u]])
            widths.append(w)
            dashed.append(P.loc[k, "structure_type"] == "force_main")
    order = np.argsort(widths, kind="stable")
    for fm in (False, True):
        idx = [i for i in order if dashed[i] == fm]
        ax.add_collection(LineCollection([lines[i] for i in idx], colors=[colours[i] for i in idx],
                                         linewidths=[widths[i] for i in idx], linestyles=(0, (3, 1.5)) if fm else "-",
                                         capstyle="butt" if fm else "round", zorder=5 + fm))
    from matplotlib.lines import Line2D
    stations = [n for n in G if net.nodes.loc[n, "node_type"] == "pump_station" and n != OUTLET]
    Ns = net.nodes.to_crs(METRIC_CRS).loc[stations]
    ax.scatter(Ns.geometry.x, Ns.geometry.y, marker="s", s=28, facecolor="white", edgecolor="k", linewidths=1,
               zorder=7)
    ax.legend(handles=[Line2D([], [], color="0.3", lw=0.3 + 4.7 * np.sqrt(f), label=f"{f:.0%} of population upstream")
                       for f in (0.01, 0.1, 0.5, 1.0)]
              + [Line2D([], [], color="0.3", lw=1.5, ls=(0, (3, 1.5)), label="force main"),
                 Line2D([], [], marker="s", color="w", markeredgecolor="k", markersize=6, label="pumping station"),
                 Line2D([], [], marker="o", color="w", markerfacecolor="k", markersize=6, label="zone outlet (cut)")],
              loc="lower left", frameon=True, fontsize=8, title="Pipe width", title_fontsize=8)
    N = net.nodes.to_crs(METRIC_CRS)
    for z in names:
        if z == "rest":
            continue
        pts = N.loc[[m for m in zones.index[zones == z] if m in N.index]].geometry
        ax.annotate(z, (pts.x.median(), pts.y.median()), fontsize=11, fontweight="bold", color=colour[z], zorder=9,
                    ha="center", va="center",
                    bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor=colour[z], alpha=0.85))
    for z, n, _ in cuts:
        x, y = N.geometry[n].x, N.geometry[n].y
        ax.scatter([x], [y], s=40 if z != "rest" else 90, c="k" if z != "rest" else "#c0392b", zorder=7,
                   edgecolors="white", linewidths=1)
        if z == "rest":
            ax.annotate("WT6011", (x, y), xytext=(6, -10), textcoords="offset points", fontsize=8, zorder=8)
    xmin, ymin, xmax, ymax = P.loc[[k for _, k in edges]].total_bounds
    ax.set_xlim(xmin - 500, xmax + 500)
    ax.set_ylim(ymin - 500, ymax + 500)
    ax.set_title(f"Proposed zones: {len(cuts) - 1} trunk sub-catchments ({LO:.0%}-{HI:.0%} of population) + rest; "
                 "dots: where each zone drains out",
                 fontsize=10, loc="left")
    fig.tight_layout()
    fig.savefig(OUT / "zones_proposed.png", dpi=150)


if __name__ == "__main__":
    main(fixed="--fixed" in sys.argv)
