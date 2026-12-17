"""Shedding zones for the Greenway catchment: connected sub-catchments of as equal a population as
the network allows, ZONE_COUNT of them.

The sewers arriving at the plant are sampled separately (ROOTS: the north trunk at WT1420, the south
sewer at WT2203, OS2272, and the Berkshire Village P.S., WT6005, at the start of its force main, which
takes no other flow on its way to the plant), so each is partitioned on its own and no zone is seen
only at the plant. Each network is a tree draining to its root once every flow split keeps only its
leaving link with the largest SWMM maximum flow (Link Flow Summary of hydraulics/greenway/greenway.rpt,
as in scenarios/robustness/zoning_common.py). Removing the pipes below the cut nodes splits the trees into
connected zones; each root's zone is what its cuts leave. The cuts minimize the difference between the
largest and the smallest zone population, the most uniform partition of a tree (Lucertini, Perl and
Simeone, 1993), found by dynamic programming over the trees with populations on a grid of about 3
people (propose()). Cuts are at nodes that could be sampled (eligible()). Among partitions with the
same range, the one closest to equal shares (least sum of squared differences) is taken. The few
nodes between the roots and the plant hold no population and form the 'rest' zone, which the design
leaves out (REST_MIN of scenarios/common.py).

Reads: the network of hydraulics/greenway_data.py, the population per node in
hydraulics/greenway/node_loading.csv, and the link flows in hydraulics/greenway/greenway.rpt.

Every analysis reads the zoning in scenarios/zones/ (zones_proposed.csv, node and zone,
zones_summary.csv, and zone_parents.csv, the zone each zone drains into); ZONE_CUTS holds its cut nodes. By default this script only checks that the zoning
reproduces: it optimizes the cuts, compares them with ZONE_CUTS, and compares the zone files it would
write with those in scenarios/zones/, and writes nothing.

Run: python scenarios/propose_zones.py [--fixed] [--out DIR | --write]   (under a minute)
--fixed     take the cuts from ZONE_CUTS instead of optimizing them (seconds);
--out DIR   write zones_proposed.csv, zones_summary.csv, zone_parents.csv, and the map zones_proposed.png to DIR;
--write     write them to scenarios/zones/, replacing the zoning that every analysis reads (after which
            the sensitivities and every analysis downstream must be rerun).
"""

import argparse
import filecmp
import re
import sys
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from scipy.signal import fftconvolve

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from figures.basemap import draw_basemap, load_basemap  # noqa: E402
from hydraulics.greenway_data import OUTLET, load_network  # noqa: E402
from scenarios.common import METRIC_CRS  # noqa: E402

ZONES = ROOT / "scenarios" / "zones"  # the zoning every analysis reads
ZONE_COUNT = 14
ROOTS = ["WT1420", "WT2203", "OS2272", "WT6005"]  # the sampled sewers arriving at the plant
PRUNE = 0.28  # a cut needs PRUNE / k of the population upstream (0.02 at 14 zones); checked against the optimum
# A maintenance hole needs a drop structure where an inlet sewer is this much above the outlet (City of London
# Design Specifications & Requirements Manual, Ch. 3, s. 3.15.9); used where the GIS has no drop record.
DROP_RISE_M = 0.6
INVERT_RANGE = (150.0, 350.0)  # plausible inverts (data issue D05); others are taken as missing


def eligible(net, G: nx.MultiDiGraph) -> set:
    """Nodes a cut may be placed at: pumping stations, and maintenance holes without a drop structure,
    which the City requires at maintenance holes used for City sampling (Design Specifications &
    Requirements Manual, Ch. 3, s. 3.15.17(e)). A maintenance hole's drop record decides; with no
    record, it has a drop if an arriving pipe's invert is DROP_RISE_M or more above the lowest leaving
    pipe's, and it is left out if those inverts are not recorded. Tees, caps, chambers, and the points
    where a pipe's material, slope, or installation date changes cannot be sampled."""
    N = net.nodes.reindex(list(G))
    P = net.full_data
    P = P[P["from_node"].isin(G) & P["to_node"].isin(G)]
    lo, hi = INVERT_RANGE
    ok = lambda s: s.where((s > lo) & (s < hi))
    rise = (P.assign(v=ok(P["ds_invert"])).groupby("to_node")["v"].max()
            - P.assign(v=ok(P["us_invert"])).groupby("from_node")["v"].min()).reindex(N.index)
    drop = N["has_drop"].astype("boolean").fillna((rise >= DROP_RISE_M).where(rise.notna()).astype("boolean"))
    mh = (N["node_type"] == "maintenance_hole") & drop.eq(False).fillna(False)
    return set(N.index[mh | (N["node_type"] == "pump_station")])


def link_flows() -> dict[str, float]:
    """SWMM maximum flow of each link (L/s), from the Link Flow Summary of the model's report."""
    text = (ROOT / "hydraulics" / "greenway" / "greenway.rpt").read_text()
    i = text.index("Link Flow Summary")
    j = text.find("Flow Classification Summary", i)
    q = {}
    for line in text[i:j if j > 0 else None].splitlines():
        m = re.match(r"\s+(\S+)\s+(CONDUIT|PUMP|ORIFICE|WEIR|OUTLET)\s+([-\d.]+)", line)
        if m:
            q[m.group(1)] = abs(float(m.group(3)))
    return q


def drainage_tree(G: nx.MultiDiGraph) -> nx.DiGraph:
    """The network as a tree: each node keeps the leaving link with the largest maximum flow (ties: link ID)."""
    q = link_flows()
    T = nx.DiGraph()
    T.add_nodes_from(G)
    for n in G:
        out = [(q.get(str(k), 0.0), str(k), v) for _, v, k in G.out_edges(n, keys=True)]
        if out:
            T.add_edge(n, max(out)[2])
    assert nx.is_tree(T.to_undirected())
    return T


def contract(T: nx.DiGraph, w: pd.Series, ok: set, prune: float):
    """The tree reduced to the candidate cuts and the roots. A candidate is an eligible node with at least
    prune of the population upstream. Returns the kept nodes, each one's next kept node downstream, the
    population share that drains to it first ('own'), and the share upstream of it. A kept node with no own
    population and a single kept node upstream is the same cut as that one, so only the downstream one is
    kept (where its zone's flow is gathered)."""
    inside = set().union(*({r} | nx.ancestors(T, r) for r in ROOTS))
    order = [v for v in nx.topological_sort(T) if v in inside]
    up = {}
    for v in order:
        up[v] = w[v] + sum(up[u] for u in T.predecessors(v) if u in up)
    keep = {v for v in inside if v in ok and v not in ROOTS and up[v] >= prune} | set(ROOTS)
    near = {}
    for v in reversed(order):
        near[v] = v if v in keep else near[next(T.successors(v))]
    own, par = {v: 0.0 for v in keep}, {}
    for v in order:
        own[near[v]] += w[v]
        if v in keep and v not in ROOTS:
            par[v] = near[next(T.successors(v))]
    kids = {v: [] for v in keep}
    for v, q in par.items():
        kids[q].append(v)
    for v in order:
        while v in keep and len(kids[v]) == 1 and own[v] < 1e-12 and kids[v][0] not in ROOTS:
            u = kids[v][0]
            own[v], kids[v] = own.pop(u), kids.pop(u)
            for c in kids[v]:
                par[c] = v
            par.pop(u)
            keep.discard(u)
    return sorted(keep), par, own, up


GRID = 1e-5  # population grid of the dynamic program, as a share of the total (about 3 people)


def _forest(V: list, par: dict, own: dict):
    """Children lists, a children-first order, grid sizes, and candidate counts of the contracted trees.
    Each node's subtree total is rounded to the grid and its own size is the difference from its children's
    rounded totals, so a zone's grid size (its cut's total less those of the cuts just upstream) is within
    half a grid step per cut of its population."""
    kids = {v: [] for v in V}
    for v, p in par.items():
        kids[p].append(v)
    order, stack = [], list(ROOTS)
    while stack:
        v = stack.pop()
        order.append(v)
        stack.extend(kids[v])
    order.reverse()
    sub, cand = {}, {}
    for v in order:
        sub[v] = own[v] + sum(sub[c] for c in kids[v])
        cand[v] = 1 + sum(cand[c] for c in kids[v])
    size = {v: round(sub[v] / GRID) for v in order}
    mine = {v: size[v] - sum(size[c] for c in kids[v]) for v in order}
    return kids, order, mine, cand, sum(size[r] for r in ROOTS)


def _feasible(S, k: int, lo: int, hi: int) -> bool:
    """Whether the trees can be cut into exactly k zones of grid size lo to hi, the roots cut. Each node
    keeps a table A[j, w]: some choice of cuts in its subtree has j cuts and w still flowing on below it.
    Children combine by 2-D convolution; then the node is cut (its zone, its own size plus w, within the
    bounds) or not (w plus its own size at most hi)."""
    kids, order, mine, cand, _ = S
    F = {}
    for v in order:
        J = min(k, cand[v])
        A = np.ones((1, 1), bool)
        for c in kids[v]:
            A = fftconvolve(A.astype(float), F.pop(c).astype(float))[:J + 1, :hi + 1] > 0.5
        nj, nw = A.shape
        B = np.zeros((min(nj + 1, J + 1), hi + 1), bool)
        o = mine[v]
        if v not in ROOTS:
            s, n = max(0, -o), min(nw, hi + 1 - o)
            if n > s:
                B[:nj, s + o:n + o] |= A[:, s:n]
        a, b = max(0, lo - o), min(nw - 1, hi - o)
        if b >= a:
            j = np.nonzero(A[:, a:b + 1].any(axis=1))[0]
            B[j[j + 1 < len(B)] + 1, 0] = True
        F[v] = B[:, :1] if v in ROOTS else B
    R = np.ones((1, 1))
    for r in ROOTS:
        R = (fftconvolve(R, F[r].astype(float))[:k + 1, :1] > 0.5).astype(float)
    return len(R) > k and R[k, 0] > 0.5


def _closest(S, k: int, lo: int, hi: int) -> list[str]:
    """Among the cuts into k zones of grid size lo to hi, those with the least sum of squared differences
    from equal shares (a min-plus version of _feasible that keeps how each entry was reached)."""
    kids, order, mine, cand, total = S
    target = total / k

    def merge(A, B, J, W):
        C = np.full((min(J + 1, len(A) + len(B) - 1), min(W + 1, A.shape[1] + B.shape[1] - 1)), np.inf)
        src = {}
        for j1, w1 in zip(*np.nonzero(np.isfinite(A))):
            jn, wn = min(len(B), len(C) - j1), min(B.shape[1], C.shape[1] - w1)
            if jn > 0 and wn > 0:
                cand_ = A[j1, w1] + B[:jn, :wn]
                cur = C[j1:j1 + jn, w1:w1 + wn]
                better = cand_ < cur
                cur[better] = cand_[better]
                for j2, w2 in zip(*np.nonzero(better)):
                    src[(j1 + j2, w1 + w2)] = (j1, w1)
        return C, src

    F, back = {}, {}
    for v in order:
        J = min(k, cand[v])
        A, steps = np.zeros((1, 1)), []
        for c in kids[v]:
            A, src = merge(A, F[c], J, hi)
            steps.append((c, src))
        nj, nw = A.shape
        o = mine[v]
        B, how = np.full((min(nj + 1, J + 1), hi + 1), np.inf), {}
        if v not in ROOTS:
            s, n = max(0, -o), min(nw, hi + 1 - o)
            if n > s:
                B[:nj, s + o:n + o] = A[:, s:n]
                for j, w in zip(*np.nonzero(np.isfinite(A[:, s:n]))):
                    how[(j, w + s + o)] = (False, j, w + s)
        a, b = max(0, lo - o), min(nw - 1, hi - o)
        for j in range(min(nj, len(B) - 1)):
            if b < a:
                break
            seg = A[j, a:b + 1] + ((o + np.arange(a, b + 1) - target) * GRID) ** 2
            i = int(np.argmin(seg))
            if seg[i] < B[j + 1, 0]:
                B[j + 1, 0], how[(j + 1, 0)] = seg[i], (True, j, a + i)
        F[v], back[v] = (B[:, :1] if v in ROOTS else B), (steps, how)
    R, top = np.zeros((1, 1)), []
    for r in ROOTS:
        R, src = merge(R, F[r], k, 0)
        top.append((r, src))
    assert len(R) > k and np.isfinite(R[k, 0])
    cuts = []

    def walk(v, j, w):
        steps, how = back[v]
        cut, j, w = how[(j, w)]
        if cut:
            cuts.append(v)
        for c, src in reversed(steps):
            j1, w1 = src[(j, w)]
            walk(c, j - j1, w - w1)
            j, w = j1, w1

    j, w = k, 0
    for r, src in reversed(top):
        j1, w1 = src[(j, w)]
        walk(r, j - j1, w - w1)
        j, w = j1, w1
    return cuts


def propose(T: nx.DiGraph, pop: pd.Series, ok: set, k: int = ZONE_COUNT) -> list[str]:
    """Cut nodes, roots included, of the most uniform partition into k zones (see the docstring), by
    dynamic programming on the contracted trees with populations on a grid of GRID of the total. For a
    smallest zone L, the least largest zone U*(L) never decreases as L grows, so U - L is least at the top
    of one of its steps. The search alternates between the next step's U (the least U feasible with every
    zone at least just above the last L) and the largest L that U allows, both by bisection on the grid
    with _feasible, and keeps the step with the least U - L. Among the partitions with that range, the
    one closest to equal shares (least sum of (z - 1/k)^2) is taken."""
    w = pop / pop.sum()
    prune = PRUNE / k
    V, par, own, _ = contract(T, w, ok, prune)
    S = _forest(V, par, own)
    total = S[-1]
    best, L0 = None, 0
    while _feasible(S, k, L0, total):
        a, b = L0, total  # least feasible U
        while b - a > 1:
            m = (a + b) // 2
            a, b = (a, m) if _feasible(S, k, L0, m) else (m, b)
        U = b if not _feasible(S, k, L0, a) else a
        a, b = L0, U + 1  # largest feasible L at that U
        while b - a > 1:
            m = (a + b) // 2
            a, b = (m, b) if _feasible(S, k, m, U) else (a, m)
        print(f"  step: largest zone {U * GRID:.4%}, smallest up to {a * GRID:.4%}, range {(U - a) * GRID:.4%}",
              flush=True)
        if best is None or U - a < best[0]:
            best = (U - a, a, U)
        L0 = a + 1
    _, L, U = best
    assert L * GRID >= prune, "the smallest zone is below PRUNE / k: lower PRUNE"
    cuts = _closest(S, k, L, U)
    print(f"most uniform: zones {L * GRID:.2%} to {U * GRID:.2%} of the population ({len(V)} candidate cuts)")
    return cuts


# The cut nodes of the zoning in scenarios/zones/, roots included: the cuts that propose() finds for
# ZONE_COUNT zones on the distributed network and population (zones 4.74 % to 8.93 % of the population).
# With --fixed, zone membership is computed from these instead of optimizing the cuts.
ZONE_CUTS =["DS428", "OK332", "OK48", "OS2220", "OS2272", "WM1172", "WM6002", "WO605", "WO635", "WT1420",
                 "WT160", "WT1863", "WT2203", "WT6005"]


def assign(T: nx.DiGraph, pop: pd.Series, cut_nodes: list[str]) -> tuple[dict, list]:
    """Zones from cut nodes: each node joins the first cut at or below it on the tree; nodes below
    every root form 'rest'. Zones are numbered tree by tree in ROOTS order, upstream cuts first."""
    cuts = set(cut_nodes)
    order = list(nx.topological_sort(T))
    rank = {v: i for i, v in enumerate(order)}
    tree = {}
    for r in ROOTS:
        for v in nx.ancestors(T, r) | {r}:
            tree[v] = ROOTS.index(r)
    named = sorted(cuts, key=lambda v: (tree[v], rank[v]))
    name = {v: f"Z{i + 1:02d}" for i, v in enumerate(named)}
    zone_of = {}
    for v in order:
        d = v
        while d is not None and d not in cuts:
            d = next(T.successors(d), None)
        zone_of[v] = name[d] if d is not None else "rest"
    zp = pop.groupby(pd.Series(zone_of)).sum()
    out = [(name[v], v, zp.get(name[v], 0.0)) for v in named]
    out.append(("rest", OUTLET, zp.get("rest", 0.0)))
    return zone_of, out


def parents(T: nx.DiGraph, zones: pd.Series, summary: pd.DataFrame) -> pd.Series:
    """The zone each zone drains into on the drainage tree T, 'plant' for the zone of an arriving sewer.
    Only the largest-flow path counts, as in the zoning; flow that a split sends down a smaller pipe is in
    the representation fractions instead."""
    cut = summary.set_index("zone")["cut_node"].drop("rest")
    below = {z: zones.get(next(T.successors(c), None), "rest") for z, c in cut.items()}
    return pd.Series({z: "plant" if b == "rest" else b for z, b in below.items()}, name="drains_into").rename_axis("zone")


def zone_parents() -> dict[str, str]:
    """parents() of the zoning in scenarios/zones/, read from its zone_parents.csv, so that the analyses
    need not load the network."""
    return pd.read_csv(ZONES / "zone_parents.csv", index_col="zone")["drains_into"].to_dict()


ZONE_FILES = ("zones_proposed.csv", "zones_summary.csv", "zone_parents.csv")


def main(fixed: bool = False, out: Path | None = None) -> None:
    """Zones from ZONE_CUTS (fixed) or from optimized cuts. With ``out``, the zone files and the map are
    written there; without, they are only compared with the zoning in ZONES."""
    net = load_network(lambda msg: None)
    sub = net.catchment(OUTLET)
    G = sub.graph
    pop = pd.read_csv(ROOT / "hydraulics" / "greenway" / "node_loading.csv", index_col="node")["population"]
    pop = pop.reindex(list(G)).fillna(0.0)
    T = drainage_tree(G)
    cut_nodes = ZONE_CUTS if fixed else propose(T, pop, eligible(net, G))
    if not fixed:
        print("cuts:", ", ".join(f'"{c}"' for c in cut_nodes))
        same = sorted(cut_nodes) == sorted(ZONE_CUTS)
        print(f"optimized cuts {'match' if same else 'DIFFER FROM'} ZONE_CUTS"
              + ("" if same else f": only optimized {sorted(set(cut_nodes) - set(ZONE_CUTS))}, "
                                 f"only in ZONE_CUTS {sorted(set(ZONE_CUTS) - set(cut_nodes))}"))
    zone_of, cuts = assign(T, pop, cut_nodes)
    zones = pd.Series(zone_of, name="zone").rename_axis("node").sort_index()
    summary = pd.DataFrame(cuts, columns=["zone", "cut_node", "population"])
    summary["share"] = summary["population"] / pop.sum()
    summary["nodes"] = summary["zone"].map(zones.value_counts())
    summary["cut_name"] = summary["cut_node"].map(net.nodes["name"]).fillna("")
    print(summary.to_string(index=False, float_format=lambda x: f"{x:,.3f}"))
    drains_into = parents(T, zones, summary)

    def write(folder: Path) -> None:
        zones.to_csv(folder / "zones_proposed.csv")
        summary.to_csv(folder / "zones_summary.csv", index=False, float_format="%.4f")
        drains_into.to_csv(folder / "zone_parents.csv")

    if out is None:
        with tempfile.TemporaryDirectory() as tmp:
            write(Path(tmp))
            same = {f: filecmp.cmp(Path(tmp) / f, ZONES / f, shallow=False) for f in ZONE_FILES}
        for f, ok in same.items():
            print(f"{f}: {'reproduces' if ok else 'DIFFERS FROM'} {(ZONES / f).relative_to(ROOT)}")
        print("nothing written (--out DIR writes the zoning elsewhere, --write replaces scenarios/zones/)")
        if not all(same.values()):
            raise SystemExit(1)
        return
    out.mkdir(parents=True, exist_ok=True)
    write(out)
    draw_map(out / "zones_proposed.png", net, G, pop, zones, cuts, summary)
    print(f"written to {out}")


def draw_map(path: Path, net, G: nx.MultiDiGraph, pop: pd.Series, zones: pd.Series, cuts: list,
             summary: pd.DataFrame) -> None:
    """Map of the zones: pipes coloured by zone and sized by the population upstream, with the cut nodes."""
    zone_of = zones.to_dict()
    up = {n: nx.ancestors(G, n) | {n} for n in G}  # for pipe widths: every node upstream, through splits too
    P = net.full_data.set_index("pipe_id").to_crs(METRIC_CRS)
    edges = [(u, k) for u, _, k in G.edges(keys=True)]
    names = sorted(set(zones), key=lambda z: (z == "rest", z))
    # 14 distinct hues (no light/dark pairs of one hue), the rest zone in grey.
    palette = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2", "#17becf",
               "#bcbd22", "#000080", "#ff1493", "#006400", "#b8860b", "#556b2f"]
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
    ax.set_title(f"Proposed zones: {len(cuts) - 1} sub-catchments, {summary['share'][:-1].min():.1%}-{summary['share'][:-1].max():.1%} of population; "
                 "dots: where each zone drains out",
                 fontsize=10, loc="left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--fixed", action="store_true", help="take the cuts from ZONE_CUTS instead of optimizing them")
    where = ap.add_mutually_exclusive_group()
    where.add_argument("--out", type=Path, help="write the zoning and its map to this folder")
    where.add_argument("--write", action="store_true",
                       help="write the zoning to scenarios/zones/, replacing the one every analysis reads")
    a = ap.parse_args()
    main(a.fixed, ZONES if a.write else a.out)
