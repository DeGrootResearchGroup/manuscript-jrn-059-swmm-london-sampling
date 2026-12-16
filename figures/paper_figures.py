"""Results figures for the backing paper (paper/figures/*.pdf).

Each figure is drawn from the project's result files, never from typed numbers, in the same way
as paper/make_paper_values.py. The main colours are blue, orange, and aqua, chosen so that every
pair stays distinct under the common forms of colour-vision deficiency, with grey for context. Model or upstream results are blue, plant-only results orange.

Figures:
- fig_hydraulics.pdf     modelled day-3 inflow at the plant against the plant's dry-day range
- fig_zones_plan.pdf     zones and candidate sites on the city map
- fig_representation.pdf zone shares at the plant and at its two largest arriving sewers against population
- fig_design.pdf         contrasts identified and zone pairs separated against site-days
- fig_noise.pdf          composite noise components at the plant and the hospital sewershed, after the
                         April 2023 extraction switch (bars) and over the whole record (ticks)
- fig_noise_tails.pdf    the measured residuals at the plant and the hospital sewershed against the
                         fitted Student-t and a normal with the same typical spread (SI)
- fig_map_separability.pdf  per zone, how many other zones a single hot spot there is separable from,
                         for three plans (small multiples)
- fig_map_uncertainty.pdf   per zone, the standard deviation of its log shedding factor for three plans
- fig_localization.pdf   probability of naming the hot zone against site-days (fixed plans, and adaptive campaigns
                         over the number of upstream composites a day), site-days needed against upstream noise,
                         and campaign length against the number of upstream composites a day
- fig_zones_onmarg.pdf   the ON-Marg alternative zoning and its candidate sites
- fig_candidates.pdf     the wider pool of candidate sites by kind, and those the best minimax plan uses
- fig_kappa.pdf          hot zone named with 95 % confidence against the hot-spot factor
- fig_si_limits.pdf      the same against the plant concentration with the laboratory's limits (SI)
- fig_example_campaign.pdf  one held-composite adaptive campaign day by day: each zone's probability of
                         being hot, and the composites analyzed each lab day
- fig_mismatch.pdf       held campaigns when the truth departs from the analysis model: names right and
                         campaigns named right against the true background, and names right against site bias
- fig_two_zone_kappa.pdf, fig_two_zone_stress.pdf, fig_example_campaign_multi.pdf, fig_two_zone_mismatch.pdf
                         the same results with the analysis that allows two hot zones (SI)
- fig_equity.pdf         zone precision against ON-Marg material resources, and the worst and best zone
                         under the D_s and minimax designs against site-days

Run: python figures/paper_figures.py [figure function names, to draw only those]
"""

import itertools
import re
import sys
from pathlib import Path

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import yaml
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from shapely.ops import unary_union

ROOT = Path(__file__).resolve().parents[1]
COMPOSITE = yaml.safe_load((ROOT / "config" / "params.yaml").read_text())["design"]["composite"]  # 24 h composite type
sys.path.insert(0, str(ROOT))
from figures.basemap import METRIC_CRS, draw_basemap, load_basemap  # noqa: E402
from scenarios.common import OWN_SHARE, PLANT  # noqa: E402

OUT = ROOT / "paper" / "figures"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
GREY, INK, MUTED = "#8a8984", "#0b0b0b", "#52514e"
PURPLE, GOLD = "#8e5bd6", "#c79a1a"
# The four streams that reach the plant: the three arriving sewers and the Berkshire Village force main
STREAMS = pd.Series({
    "WT1420": ("Arriving sewer WT1420", "s", AQUA),
    "OS2272": ("Arriving sewer OS2272", "D", PURPLE),
    "WT2203": ("South (Westminster) inlet, WT2203", "^", ORANGE),
    "WT6005": ("Berkshire Village force main, WT6005", "v", GOLD),
})
FULL_W, HALF_W = 6.5, 3.2  # inches, for a 6.5 in text block
POOL_FIG_SITE_DAYS = 100  # fig_candidates.pdf marks the sites of the best minimax plan at this budget


# Counts and plan labels that depend on the zoning are read from the results, as in
# paper/make_paper_values.py: the hypothesis zones are the index of zone_sd.csv (greenway_design.py),
# and the sites are those of sensitivities.npz that receive flow.
def n_hypothesis_zones() -> int:
    return len(pd.read_csv(ROOT / "scenarios" / "greenway" / "zone_sd.csv", index_col="zone"))


def count_sites() -> int:
    d = np.load(ROOT / "scenarios" / "greenway" / "sensitivities.npz")
    return int(np.isfinite(d[f"W_{COMPOSITE}"]).all(axis=1).sum())


def plan_named(names, pattern: str) -> str:
    """The one plan label among names that matches the regular expression pattern in full."""
    hits = sorted({str(n) for n in names if re.fullmatch(pattern, str(n))})
    if len(hits) != 1:
        raise ValueError(f"expected one plan matching {pattern!r}, found {hits}")
    return hits[0]


def first_full_rank(columns, plan: str = "Ds") -> tuple[str, int]:
    """Column of minimax_zone_sd.csv for the first full-rank plan (the snapshot of equity_minimax.py
    with the fewest site-days) and its site-days."""
    n = min(int(m.group(1)) for c in columns if (m := re.fullmatch(rf"{plan}, (\d+) site-days", c)))
    return f"{plan}, {n} site-days", n

plt.rcParams.update({
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "legend.fontsize": 7,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "lines.linewidth": 1.5,
    "legend.frameon": False, "savefig.bbox": "tight", "savefig.pad_inches": 0.02, "pdf.fonttype": 42,
    # Dense map layers (pipes, roads, water) are drawn with rasterized=True; this is their resolution.
    # The maps print about 1.28 times their drawn size, so 800 dpi gives about 625 dpi on the page,
    # above Elsevier's 500 dpi for combination artwork.
    "savefig.dpi": 800,
})


def grid(ax, axis="y"):
    ax.grid(axis=axis, color="#e4e3df", linewidth=0.5, zorder=0)
    ax.set_axisbelow(True)


def panel(ax, letter):
    ax.text(-0.02, 1.02, f"({letter})", transform=ax.transAxes, ha="right", va="bottom", fontsize=8,
            fontweight="bold", color=INK)


def ring(radii=(9, 14, 20, 28, 38, 50), n=8, centre=True):
    """Label offsets in points: the anchor itself, then rings of n directions, starting above."""
    offs = [(0.0, 0.0)] if centre else []
    for r in radii:
        offs += [(r * np.sin(2 * np.pi * k / n), r * np.cos(2 * np.pi * k / n)) for k in range(n)]
    return offs


def place_labels(ax, labels, obstacles, pad=1.5, avoid=()):
    """Place each label at the first of its offsets where it clears the point obstacles and the labels
    already placed, so that no label covers a marker or another label. Call it once the axes and the
    figure layout are final. labels: dicts with xy (data), text, kw (annotate arguments), offsets
    (points, tried in order) and leader (a thin line back to xy when the label is moved off it).
    obstacles: (x, y, radius in points). avoid: artists (e.g. a legend) that no label may cover."""
    fig = ax.figure
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    k = fig.dpi / 72
    boxes = []
    for x, y, rad in obstacles:
        X, Y = ax.transData.transform((x, y))
        boxes.append((X - rad * k, Y - rad * k, X + rad * k, Y + rad * k))
    for a in avoid:
        e = a.get_window_extent(rend)
        boxes.append((e.x0, e.y0, e.x1, e.y1))

    def extent(L, dx, dy):
        t = ax.annotate(L["text"], L["xy"], xytext=(dx, dy), textcoords="offset points", **L["kw"])
        e = t.get_window_extent(rend)
        t.remove()
        return (e.x0 - pad * k, e.y0 - pad * k, e.x1 + pad * k, e.y1 + pad * k)

    for L in labels:
        tried = [(dx, dy, extent(L, dx, dy)) for dx, dy in L["offsets"]]
        free = [t for t in tried if all(t[2][2] < o[0] or t[2][0] > o[2] or t[2][3] < o[1] or t[2][1] > o[3]
                                        for o in boxes)]
        dx, dy, b = free[0] if free else tried[0]
        kw = dict(L["kw"])
        if L.get("leader") and np.hypot(dx, dy) > 7:
            kw["arrowprops"] = dict(arrowstyle="-", color=MUTED, lw=0.5, shrinkA=0, shrinkB=2)
        ax.annotate(L["text"], L["xy"], xytext=(dx, dy), textcoords="offset points", **kw)
        boxes.append(b)


# ---------------------------------------------------------------------------------------------
def fig_hydraulics():
    q = pd.read_csv(ROOT / "hydraulics" / "greenway" / "outlet_flow_day3.csv")
    s = yaml.safe_load(open(ROOT / "config" / "params.yaml"))["loading"]["diurnal_pattern"]
    fig, ax = plt.subplots(figsize=(HALF_W * 1.25, 2.3))
    grid(ax)
    ax.step(np.arange(25), np.r_[s, s[0]], where="post", color=GREY, lw=1.0, label="Household pattern (input)")
    ax.plot(q["hour"], q["flow_L_s"] / q["flow_L_s"].mean(), color=BLUE, label="Model inflow at the plant")
    # Plant daily maximum and minimum rates over the daily mean, on dry days of the plant summaries:
    # median (dashed) and interquartile range (band).
    p = pd.read_csv(ROOT / "data" / "plant" / "greenway_daily_mps.csv")
    dd = p[p["dry"].astype(bool)]
    # Labels where the curves leave room: the maximum above its band at the start of the day, the
    # minimum below its band at the end.
    for col, lab in (("max_over_total", "plant daily maximum"), ("min_over_total", "plant daily minimum")):
        lo, med, hi = dd[col].quantile([0.25, 0.5, 0.75])
        ax.axhspan(lo, hi, color=ORANGE, alpha=0.15, lw=0)
        ax.axhline(med, color=ORANGE, lw=1.2, ls=(0, (4, 2)))
        if col == "max_over_total":
            ax.text(0.3, hi + 0.03, lab, color=MUTED, fontsize=7, ha="left", va="bottom")
        else:
            ax.text(23.7, lo - 0.03, lab, color=MUTED, fontsize=7, ha="right", va="top")
    ax.axhline(1, color=MUTED, lw=0.5)
    ax.set_xlim(0, 24)
    ax.set_xticks(range(0, 25, 3))
    ax.set_xlabel("Hour of day")
    ax.set_ylabel("Flow / daily mean")
    ax.legend(handles=[Line2D([], [], color=BLUE, label="Model inflow at the plant, day 3"),
                       Line2D([], [], color=ORANGE, lw=1.2, ls=(0, (4, 2)), label="Plant, dry days 2022–2024: median of daily max/mean and min/mean, with IQR"),
                       Line2D([], [], color=GREY, lw=1.0, label="Household pattern at each node (input)")],
              loc="upper center", bbox_to_anchor=(0.5, -0.22), fontsize=6.5, ncol=1)
    ax.set_ylim(0, None)
    fig.savefig(OUT / "fig_hydraulics.pdf")
    plt.close(fig)


# ---------------------------------------------------------------------------------------------
def final_plan() -> dict[str, int]:
    h = pd.read_csv(ROOT / "scenarios" / "greenway" / "greedy_hotspot.csv")
    full = h[h["pairs_separable"] >= 1.0].iloc[0]
    return {site: int(n) for site, n in re.findall(r"(\w+)x(\d+)", full["plan"])}


def zone_colours(hulls: dict) -> dict[str, str]:
    """Colour zones so that zones whose areas touch on the map differ: an exact colouring of the zone
    adjacency graph with the three hues, by backtracking (a fourth, yellow, only if three cannot do it).
    hulls: each zone's area (its pipes buffered), keyed by zone; the nodes in no zone ('rest') are grey."""
    zs = [z for z in hulls if z != "rest"]
    Z = nx.Graph()
    Z.add_nodes_from(zs)
    for a, b in itertools.combinations(zs, 2):
        if hulls[a].intersects(hulls[b]):
            Z.add_edge(a, b)
    hues = [BLUE, ORANGE, AQUA, "#eda100"]
    order = sorted(zs, key=lambda z: (-Z.degree(z), z))
    for k in (3, 4):
        col: dict[str, int] = {}

        def fill(i):
            if i == len(order):
                return True
            z = order[i]
            for c in range(k):
                if all(col.get(n) != c for n in Z[z]):
                    col[z] = c
                    if fill(i + 1):
                        return True
                    del col[z]
            return False

        if fill(0):
            return {z: hues[c] for z, c in col.items()} | {"rest": GREY}
    raise RuntimeError("zone map needs more than four colours")


ZONE_HULL_M = 60  # buffer around a zone's pipes for its outline and for map adjacency
ZONE_CLOSE_M = 250  # closing distance that smooths the outline over gaps between streets


def zone_map(zones: pd.Series, summary: pd.DataFrame, label=None, figsize=(5.2, 7.4)):
    """The network coloured by zone, pipe width by upstream population: the base of the zone maps.
    label(z) gives a zone's label text (default its name). Returns fig, ax, nodes, the width legend, and
    the zone and plant labels for place_labels."""
    from hydraulics.greenway_data import OUTLET, load_network
    net = load_network(lambda msg: None)
    sub = net.catchment(OUTLET)
    G = sub.graph
    pop = pd.read_csv(ROOT / "hydraulics" / "greenway" / "node_loading.csv", index_col="node")["population"]
    pop = pop.reindex(list(G)).fillna(0.0)
    P = net.full_data.set_index("pipe_id").to_crs(METRIC_CRS)
    geoms: dict[str, list] = {}
    for u, _, k in G.edges(keys=True):
        geoms.setdefault(zones.get(u, "rest"), []).append(P.geometry[k])
    # Closing (grow, then shrink) smooths each zone's area into one outline around its streets.
    hulls = {z: unary_union(g).buffer(ZONE_HULL_M + ZONE_CLOSE_M).buffer(-ZONE_CLOSE_M) for z, g in geoms.items()}
    colour = zone_colours(hulls)
    N = net.nodes.to_crs(METRIC_CRS)
    # The population upstream of each pipe sets its width: shared equally at flow splits, so that it
    # adds up to the catchment population at the outlet (swmmbuilder's accumulate; loops solved exactly).
    up = sub.accumulate(pop).pipes
    total = pop.sum()

    fig, ax = plt.subplots(figsize=figsize)
    draw_basemap(ax, load_basemap(), minor_roads=False, scale=0.5)
    lines, cols, widths = [], [], []
    for u, _, k in G.edges(keys=True):
        geom = P.geometry[k]
        w = 0.25 + 3.5 * np.sqrt(min(up[k] / total, 1.0))
        for part in getattr(geom, "geoms", [geom]):
            lines.append(np.asarray(part.coords))
            cols.append(colour.get(zones.get(u, "rest"), GREY))
            widths.append(w)
    # A faint outline and tint around each zone, so that zones of one colour that meet stay apart.
    for z, h in hulls.items():
        if z == "rest":
            continue
        for part in getattr(h, "geoms", [h]):
            x, y = part.exterior.xy
            ax.fill(x, y, color=colour[z], alpha=0.07, lw=0, zorder=3)
            ax.plot(x, y, color=colour[z], lw=0.7, alpha=0.8, zorder=4)
    idx = np.argsort(widths, kind="stable")
    ax.add_collection(LineCollection([lines[i] for i in idx], colors=[cols[i] for i in idx],
                                     linewidths=[widths[i] for i in idx], capstyle="round", zorder=5,
                                     rasterized=True))
    # Zone labels near the median of their nodes, placed later by place_labels clear of the sites.
    items = []
    x0, y0 = N.geometry[OUTLET].x, N.geometry[OUTLET].y
    items.append(dict(xy=(x0, y0), text="plant", leader=True, offsets=[(-16, -12)] + ring(centre=False),
                      kw=dict(fontsize=7, color=INK, zorder=11, ha="center", va="center")))
    for z in summary["zone"]:
        if z == "rest":
            continue
        pts = N.loc[[m for m in zones.index[zones == z] if m in N.index]].geometry
        items.append(dict(xy=(pts.x.median(), pts.y.median()), text=label(z) if label else z, leader=True,
                          offsets=ring(), kw=dict(fontsize=7.5, fontweight="bold", color=INK, zorder=9, ha="center",
                                                  va="center", linespacing=0.9,
                                                  bbox=dict(boxstyle="round,pad=0.15", facecolor="white",
                                                            edgecolor=colour[z], lw=1, alpha=0.9))))
    xmin, ymin, xmax, ymax = P.loc[[k for *_, k in G.edges(keys=True)]].total_bounds
    ax.set_xlim(xmin - 400, xmax + 400)
    ax.set_ylim(ymin - 400, ymax + 400)
    ax.plot([xmax - 2400, xmax - 400], [ymin - 100, ymin - 100], color=INK, lw=1.5, zorder=12)
    ax.text(xmax - 1400, ymin + 40, "2 km", ha="center", va="bottom", fontsize=7, zorder=12)
    for sp in ax.spines.values():
        sp.set_visible(False)
    width_legend = [Line2D([], [], color=MUTED, lw=0.25 + 3.5 * np.sqrt(f), label=f"{f:.0%} of population upstream")
                    for f in (0.01, 0.1, 0.5)]
    width_legend.append(Line2D([], [], color=GREY, lw=2.0, label="no zone (no population)"))
    return fig, ax, N, width_legend, items


def plan_sites(ax, N, sites, plan):
    """Candidate sites as open circles; sites in the plan filled. Returns the legend handles, the sites
    as obstacles for place_labels, and the day-count labels of the plan's sites. With an empty plan,
    every candidate site is filled and the legend has one entry."""
    if not plan:
        obstacles = []
        for s in sites:
            if s in N.index:
                x, y = N.geometry[s].x, N.geometry[s].y
                ax.scatter([x], [y], s=36, facecolor=INK, edgecolor="white", linewidths=1, zorder=10)
                obstacles.append((x, y, 3.5))
        return [Line2D([], [], marker="o", color="w", markerfacecolor=INK, markeredgecolor="white", markersize=6,
                       label="candidate site")], obstacles, []
    obstacles, items = [], []
    near = [(9, 6), (9, -6), (-9, 6), (-9, -6), (0, 9), (0, -9), (11, 0), (-11, 0)]
    for s in sites:
        if s not in N.index:
            continue
        x, y = N.geometry[s].x, N.geometry[s].y
        n = plan.get(s, 0)
        ax.scatter([x], [y], s=36, facecolor=INK if n else "white", edgecolor=INK, linewidths=1, zorder=10)
        obstacles.append((x, y, 3.5))
        if n:
            items.append(dict(xy=(x, y), text=f"×{n}", leader=True, offsets=near + ring((16, 22, 30), centre=False),
                              kw=dict(fontsize=7, color=INK, zorder=11, ha="center", va="center",
                                      bbox=dict(boxstyle="round,pad=0.1", facecolor="white", edgecolor="none",
                                                alpha=0.8))))
    handles = [Line2D([], [], marker="o", color="w", markeredgecolor=INK, markersize=5, label="candidate site"),
               Line2D([], [], marker="o", color="w", markerfacecolor=INK, markeredgecolor=INK, markersize=5,
                      label="site in the plan (× days)")]
    return handles, obstacles, items


def fig_zones_plan():
    zones = pd.read_csv(ROOT / "scenarios" / "zones" / "zones_proposed.csv", index_col="node")["zone"]
    summary = pd.read_csv(ROOT / "scenarios" / "zones" / "zones_summary.csv")
    sites = [str(s) for s in np.load(ROOT / "scenarios" / "greenway" / "sensitivities.npz")["sites"]]
    fig, ax, N, wl, zl = zone_map(zones, summary)
    handles, obstacles, dl = plan_sites(ax, N, sites, {})
    ax.legend(handles=wl + handles,
              loc="lower left", fontsize=6.5, frameon=True, facecolor="white", edgecolor="none", framealpha=0.9)
    place_labels(ax, dl + zl, obstacles)
    fig.savefig(OUT / "fig_zones_plan.pdf")
    plt.close(fig)


def fig_zones_onmarg():
    """The ON-Marg alternative zoning (scenarios/equity/zoning_onm_material/), as fig_zones_plan:
    zones labelled with their material resources score, and its candidate sites."""
    Z = ROOT / "scenarios" / "equity" / "zoning_onm_material"
    zones = pd.read_csv(Z / "zones_proposed.csv", index_col="node")["zone"]
    summary = pd.read_csv(Z / "zones_summary.csv")
    score = summary.set_index("zone")["onm_material"]
    sites = [str(s) for s in np.load(Z / "greenway" / "sensitivities.npz")["sites"]]
    fig, ax, N, wl, zl = zone_map(zones, summary, label=lambda z: f"{z}\n{score[z]:+.2f}".replace("-", "\u2212"))  # true minus sign
    handles, obstacles, dl = plan_sites(ax, N, sites, {})
    ax.legend(handles=wl + handles,
              loc="lower left", fontsize=6.5, frameon=True, facecolor="white", edgecolor="none", framealpha=0.9)
    place_labels(ax, dl + zl, obstacles)
    fig.savefig(OUT / "fig_zones_onmarg.pdf")
    plt.close(fig)


def fig_candidates():
    """The wider pool of candidate sites on the main zoning (scenarios/equity/pool_min5000_flow/sites.csv:
    candidates_min5000.csv plus the best site of equity_trunk_sites.py, kept if at least 5,000 people by modelled flow), by kind, with the sites the best fractional minimax plan of 100 site-days uses
    (scenarios/equity/alternatives_relaxed.csv, at least half a day) filled."""
    zones = pd.read_csv(ROOT / "scenarios" / "zones" / "zones_proposed.csv", index_col="node")["zone"]
    summary = pd.read_csv(ROOT / "scenarios" / "zones" / "zones_summary.csv")
    E = ROOT / "scenarios" / "equity"
    k = pd.read_csv(E / "pool_min5000_flow" / "sites.csv")
    c = k[k["kept"].astype(bool)].set_index("node")["kind"]
    rel = pd.read_csv(E / "alternatives_relaxed.csv")
    r = rel[(rel["case"] == "pool") & (rel["site_days"] == POOL_FIG_SITE_DAYS)].iloc[0]["plan"]
    used = dict(re.findall(r"(\w+) ([\d.]+)", r))
    fig, ax, N, wl, zl = zone_map(zones, summary)
    # Trunk maintenance holes come from the targeted search of equity_trunk_sites.py; each is labelled
    # with the zone it was found for (trunk_sites.csv), whatever the zoning.
    ts = E / "trunk_sites.csv"
    target = (pd.read_csv(ts).sort_values("worst_sd").drop_duplicates("node").set_index("node")["target"]
              if ts.exists() else pd.Series(dtype=str))
    trunk = [f"for {target[n]} ({n})" if n in target.index else f"({n})" for n in c.index[c == "trunk maintenance hole"]]
    marks = {"current": ("o", 20, "current site"), "pump station": ("s", 20, "pumping station"),
             "flow monitor": ("D", 15, "flow-monitoring maintenance hole"), "off-road maintenance hole": ("^", 14, "off-road public maintenance hole"),
             "trunk maintenance hole": ("P", 24, " ".join(["trunk maintenance hole"] + trunk))}
    handles, obstacles = [], []
    for kind, (m, size, lab) in marks.items():
        nodes = [n for n in c.index[c == kind] if n in N.index]
        for filled in (False, True):
            sel = [n for n in nodes if (n in used) == filled]
            if sel:
                g = N.geometry[sel]
                ax.scatter(g.x, g.y, s=size, marker=m, facecolor=INK if filled else "white", edgecolor=INK,
                           linewidths=0.7, zorder=10 + filled)
                obstacles += [(x, y, np.sqrt(size) / 2 + 0.5) for x, y in zip(g.x, g.y)]
        if nodes:  # a kind with no site in the pool (e.g. a trunk site below the floor) gets no legend entry
            handles.append(Line2D([], [], marker=m, color="w", markeredgecolor=INK, markersize=5, label=lab))
    handles.append(Line2D([], [], marker="o", color="w", markerfacecolor=INK, markeredgecolor=INK, markersize=5,
                          label="used by the best fair plan, 100 site-days"))
    # Upper right, where the map is empty: the sites along the south trunk reach down to the lower left.
    leg = ax.legend(handles=wl + handles, loc="upper right", fontsize=6.0, frameon=True, facecolor="white",
                    edgecolor="none", framealpha=0.9)
    place_labels(ax, zl, obstacles, avoid=[leg])
    fig.savefig(OUT / "fig_candidates.pdf")
    plt.close(fig)


# ---------------------------------------------------------------------------------------------
def fig_representation():
    d = np.load(ROOT / "scenarios" / "greenway" / "sensitivities.npz")
    sites = [str(s) for s in d["sites"]]
    zones = [str(z) for z in d["zones"]]
    W = pd.DataFrame(d[f"W_{COMPOSITE}"], index=sites, columns=zones).drop(columns="rest")
    share = pd.read_csv(ROOT / "scenarios" / "zones" / "zones_summary.csv").set_index("zone")["share"]
    streams = STREAMS[[s for s in STREAMS.index if s in W.index]]
    # Zones grouped by the stream that carries most of each zone's sewage (share times mean flow), in the order
    # of STREAMS, top to bottom
    q = pd.Series(d["Q_mean"], index=sites)
    main = W.loc[streams.index].mul(q[streams.index], axis=0).idxmax()
    z = sorted(W.columns, key=lambda zz: (list(streams.index).index(main[zz]), zz))[::-1]
    y = np.arange(len(z))
    fig, ax = plt.subplots(figsize=(HALF_W * 1.25, 3.0))
    grid(ax, "x")
    for i, zz in enumerate(z):
        ax.plot([0, max(W.loc[streams.index, zz].max(), share[zz]) * 100], [i, i], color="#efeeea", lw=0.6,
                zorder=1)
    for i in range(1, len(z)):  # a rule between the groups
        if main[z[i]] != main[z[i - 1]]:
            ax.axhline(i - 0.5, color=GREY, lw=0.4, ls=(0, (2, 2)), zorder=1)
    ax.scatter(share[z] * 100, y, s=42, facecolor="white", edgecolor=MUTED, linewidths=1.2, zorder=3,
               label="Population share")
    ax.scatter(W.loc[PLANT, z] * 100, y, s=14, color=BLUE, zorder=4, label=f"Plant ({PLANT})")
    for s, (label, marker, colour) in streams.items():
        w = W.loc[s, z]
        keep = w > 0.005  # a stream gets a marker only for the zones it carries
        ax.scatter(w[keep] * 100, y[keep.to_numpy()], s=18, marker=marker, color=colour, edgecolor="white",
                   linewidths=0.4, zorder=4, label=label)  # the white edge parts overlapping markers
    ax.set_yticks(y, z)
    ax.set_xlabel("Share of the 24 h composite or of the population (%)")
    ax.set_xlim(-0.8, None)  # the 0 % markers clear the axis
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.15), ncol=2, fontsize=6.5, handletextpad=0.3)
    fig.savefig(OUT / "fig_representation.pdf")
    plt.close(fig)


# ---------------------------------------------------------------------------------------------
def fig_design():
    plans = pd.read_csv(ROOT / "scenarios" / "greenway" / "plans.csv")
    greedy = pd.read_csv(ROOT / "scenarios" / "greenway" / "greedy.csv")
    hot = pd.read_csv(ROOT / "scenarios" / "greenway" / "greedy_hotspot.csv")
    plant = plans[plans["plan"].str.match(r"^(WWTP|inlets)") & ~plans["plan"].str.contains("-prop.", regex=False)]
    n_sites = count_sites()
    upstream = plans[plans["plan"].eq(f"all {n_sites} sites, 1 day")]  # the 7-day plan lies beyond the axis
    ncontr = int(plans["rank"].max())

    def greedy_path(ax, df, y, scale=1.0):
        """Greedy plan as a line, with a filled dot where a step adds a new site and an open dot where it
        adds a repeat day at a site already in the plan. The plan starts from one day at the plant."""
        d = pd.concat([pd.DataFrame({"site_days": [1], "distinct_sites": [1], y: [0.0]}),
                       df[["site_days", "distinct_sites", y]]], ignore_index=True)
        new = d["distinct_sites"].diff().fillna(1) > 0
        ax.plot(d["site_days"], d[y] * scale, color=BLUE, lw=1.0, zorder=3)
        ax.scatter(d.loc[new, "site_days"], d.loc[new, y] * scale, s=11, color=BLUE, zorder=4)
        ax.scatter(d.loc[~new, "site_days"], d.loc[~new, y] * scale, s=11, facecolor="white", edgecolor=BLUE,
                   linewidths=0.8, zorder=4)

    def legend(fig, extra, **kw):
        fig.legend(handles=[Line2D([], [], color=BLUE, marker="o", ms=3.3, label="New site"),
                           Line2D([], [], color=BLUE, marker="o", ms=3.3, mfc="white", mew=0.8,
                                  label="Repeat day")] + extra, fontsize=6.5, **kw)

    plant_h = Line2D([], [], ls="", marker="D", ms=4.5, color=ORANGE, label="Plant and arriving sewers only")
    fig, (a, b) = plt.subplots(1, 2, figsize=(FULL_W, 2.4))
    for ax in (a, b):
        grid(ax)
    # (a) contrasts identified, greedy plan for precision
    greedy_path(a, greedy, "rank")
    a.scatter(plant["site_days"], plant["rank"], s=30, marker="D", color=ORANGE, zorder=5)
    a.axhline(ncontr, color=MUTED, lw=0.5, ls=":")
    a.text(0.5, ncontr + 0.25, f"all {ncontr} contrasts", fontsize=6.5, color=MUTED)
    a.set_xlabel("Site-days")
    a.set_ylabel("Zone contrasts identified (rank)")
    a.set_ylim(-0.5, ncontr + 1.5)
    panel(a, "a")
    # (b) hot-spot discrimination, greedy plan for separation
    greedy_path(b, hot, "pairs_separable", 100)
    b.scatter(plant["site_days"], plant["pairs_separable"] * 100, s=30, marker="D", color=ORANGE, zorder=5)
    b.scatter(upstream["site_days"], upstream["pairs_separable"] * 100, s=30, marker="s", color=AQUA, zorder=5)
    b.set_xlabel("Site-days")
    b.set_ylabel("Zone pairs separable (%)")
    b.set_ylim(-3, 105)
    b.set_xlim(0, max(hot["site_days"].max(), 25) + 1)
    panel(b, "b")
    a.set_xlim(0, plant["site_days"].max() + 2)
    fig.tight_layout(w_pad=2)
    # One legend for both panels (the same marks), above them.
    legend(fig, [plant_h, Line2D([], [], ls="", marker="s", ms=4.5, color=AQUA,
                                 label=f"All {n_sites} sites, 1 day each (b)")],
           loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=4, frameon=False, handlelength=1.8, columnspacing=1.2)
    fig.savefig(OUT / "fig_design.pdf", bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------------------------
def fig_noise():
    # Bars: after the April 2023 extraction switch; ticks: the whole record (both from the same
    # estimator, scenarios/odm_noise.py components()).
    def load(fname):
        n = pd.read_csv(ROOT / "scenarios" / "odm" / fname)
        return n[(n.method == "robust") & (n.subset == "all")]
    post, pooled = load("noise_components_postswitch.csv"), load("noise_components.csv")
    comps = [("sd_qpcr", "qPCR replicate"), ("sd_biorep", "Biological replicate"), ("sd_day", "Day to day"),
             ("sigma_mean_two_reps", "Mean of two\nreplicates, total")]
    fig, axes = plt.subplots(1, 2, figsize=(FULL_W, 2.2), sharey=True)
    for ax, (target, title), letter in zip(axes, (("covN1", "SARS-CoV-2 N1"), ("covN1/PMMoV", "N1 / PMMoV")), "ab"):
        grid(ax, "x")
        y = np.arange(len(comps))[::-1]
        for off, (site, lab, col) in zip((0.17, -0.17), (("GRWY", "Plant", BLUE), ("VICT", "Hospital sewershed", ORANGE))):
            r = post[(post.site == site) & (post.target == target)].iloc[0]
            q = pooled[(pooled.site == site) & (pooled.target == target)].iloc[0]
            v = [r[c] for c, _ in comps]
            ax.barh(y + off, v, height=0.32, color=col, label=lab, zorder=3)
            ax.scatter([q[c] for c, _ in comps], y + off, marker="|", s=60, color=INK, linewidths=1.2, zorder=4,
                       label="Whole record" if site == "GRWY" else None)
            for yy, vv, qq in zip(y + off, v, [q[c] for c, _ in comps]):
                ax.text(max(vv, qq) + 0.02, yy, f"{vv:.2f}", va="center", fontsize=6, color=MUTED)
        ax.set_yticks(y, [lab for _, lab in comps])
        ax.set_xlabel("Standard deviation of ln concentration")
        ax.set_title(title, loc="left", color=INK)
        panel(ax, letter)
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(color=BLUE, label="Plant, after the April 2023 switch"),
                        Patch(color=ORANGE, label="Hospital sewershed, after the switch"),
                        Line2D([], [], marker="|", ls="none", color=INK, markersize=8, markeredgewidth=1.2,
                               label="Whole record")],
               loc="upper center", bbox_to_anchor=(0.5, 1.08), ncol=3, fontsize=7)
    xmax = max(ax.get_xlim()[1] for ax in axes) * 1.06
    for ax in axes:
        ax.set_xlim(0, xmax)
    fig.tight_layout(w_pad=2)
    fig.savefig(OUT / "fig_noise.pdf")
    plt.close(fig)


# ---------------------------------------------------------------------------------------------
# Zone maps: one network drawing, coloured by a per-zone value, as small multiples over plans.
SEQ_BLUE = ["#86b6ef", "#5598e7", "#2a78d6", "#1c5cab", "#104281", "#0d366b"]  # light to dark, one hue (the lightest still visible on white)
NOT_IDENT = "#d9d8d4"


class ZoneMap:
    def __init__(self):
        from hydraulics.greenway_data import OUTLET, load_network
        net = load_network(lambda msg: None)
        sub = net.catchment(OUTLET)
        self.G = G = sub.graph
        self.outlet = OUTLET
        self.zones = pd.read_csv(ROOT / "scenarios" / "zones" / "zones_proposed.csv", index_col="node")["zone"]
        pop = pd.read_csv(ROOT / "hydraulics" / "greenway" / "node_loading.csv", index_col="node")["population"]
        pop = pop.reindex(list(G)).fillna(0.0)
        P = net.full_data.set_index("pipe_id").to_crs(METRIC_CRS)
        self.N = net.nodes.to_crs(METRIC_CRS)
        # Population upstream of each pipe, shared equally at flow splits (see zone_map).
        up = sub.accumulate(pop).pipes
        total = pop.sum()
        self.segs, self.seg_zone, self.width = [], [], []
        for u, _, k in G.edges(keys=True):
            geom = P.geometry[k]
            for part in getattr(geom, "geoms", [geom]):
                self.segs.append(np.asarray(part.coords))
                self.seg_zone.append(self.zones.get(u, "rest"))
                self.width.append(0.45 + 2.6 * np.sqrt(min(up[k] / total, 1.0)))
        self.order = np.argsort(self.width, kind="stable")
        self.bounds = P.loc[[k for *_, k in G.edges(keys=True)]].total_bounds
        self.layers = load_basemap()
        self.summary = pd.read_csv(ROOT / "scenarios" / "zones" / "zones_summary.csv")

    def draw(self, ax, value: dict, cmap, norm, sites: dict[str, int], title: str):
        draw_basemap(ax, self.layers, minor_roads=False, scale=0.25)
        cols = []
        for z in self.seg_zone:
            v = value.get(z, np.nan)
            cols.append(NOT_IDENT if not np.isfinite(v) else cmap(norm(v)))
        o = self.order
        ax.add_collection(LineCollection([self.segs[i] for i in o], colors=[cols[i] for i in o],
                                         linewidths=[self.width[i] for i in o], capstyle="round", zorder=5,
                                         rasterized=True))
        items, obstacles = [], []
        for z in self.summary["zone"]:
            if z == "rest":
                continue
            pts = self.N.loc[[m for m in self.zones.index[self.zones == z] if m in self.N.index]].geometry
            items.append(dict(xy=(pts.x.median(), pts.y.median()), text=z[1:], leader=True,
                              offsets=ring((7, 11, 16, 22, 30)),
                              kw=dict(fontsize=5.5, color=INK, zorder=9, ha="center", va="center",
                                      bbox=dict(boxstyle="round,pad=0.1", facecolor="white", edgecolor="none",
                                                alpha=0.75))))
        for sname, n in sites.items():
            if sname in self.N.index:
                x, y = self.N.geometry[sname].x, self.N.geometry[sname].y
                ax.scatter([x], [y], s=8 + 1.5 * n, facecolor=ORANGE, edgecolor="white", linewidths=0.6, zorder=10)
                obstacles.append((x, y, np.sqrt(8 + 1.5 * n) / 2 + 0.3))
        xmin, ymin, xmax, ymax = self.bounds
        ax.set_xlim(xmin - 300, xmax + 300)
        ax.set_ylim(ymin - 300, ymax + 300)
        ax.set_title(title, fontsize=7.5, color=INK, loc="left")
        for sp in ax.spines.values():
            sp.set_visible(False)
        return items, obstacles


def fig_noise_tails():
    # The observed post-switch residuals about the leave-one-out trend against what the fitted Student-t
    # and a normal with the same median absolute deviation predict for them after the same trend removal
    # (scenarios/noise_scaling.py: noise_tails*.csv).
    R = ROOT / "scenarios" / "odm"
    res = pd.read_csv(R / "noise_tails_residuals.csv")
    ref = pd.read_csv(R / "noise_tails_reference.csv")
    fits = pd.read_csv(R / "noise_tails.csv")
    fig, axes = plt.subplots(2, 2, figsize=(FULL_W, 4.2))
    for j, (site, title) in enumerate((("GRWY", "Plant"), ("VICT", "Hospital sewershed"))):
        r = res[res.site == site].residual.to_numpy()
        h = fits[(fits.site == site) & (fits.statistic == "loo")].iloc[0]
        d = ref[(ref.site == site) & (ref.kind == "density")]
        e = ref[(ref.site == site) & (ref.kind == "exceedance")]
        lab_t = f"Student-$t$, $\\nu$ = {h.nu:.1f}"
        ax = axes[0, j]
        grid(ax)
        bins = np.arange(-4.0, 4.0001, 0.25)
        ax.hist(r, bins=bins, density=True, color="#d9d8d3", edgecolor="white", linewidth=0.4, zorder=2)
        ax.plot(d.x, d.t, color=BLUE, zorder=3)
        ax.plot(d.x, d.normal, color=ORANGE, ls=(0, (4, 2)), zorder=3)
        ax.text(0.02, 0.97, f"{len(r)} days\n{lab_t}\n90 % range {h.nu_lo90:.1f}–{h.nu_hi90:.1f}",
                transform=ax.transAxes, ha="left", va="top", fontsize=6.5, color=MUTED)
        ax.set_yscale("log"); ax.set_ylim(2e-3, 12); ax.set_xlim(-4, 4)
        ax.set_yticks([1e-2, 1e-1, 1])  # headroom above 1 keeps the note clear of the bars
        ax.set_xlabel("Residual (ln concentration)"); ax.set_ylabel("Density" if j == 0 else "")
        ax.set_title(title, loc="left", color=INK)
        panel(ax, "ab"[j])
        ax = axes[1, j]
        grid(ax)
        a = np.sort(np.abs(r))
        x = np.r_[0, a]
        ax.step(x, 1 - np.arange(len(x)) / len(a), where="post", color=INK, lw=1.0)
        ax.plot(e.x, e.t, color=BLUE)
        ax.plot(e.x, e.normal, color=ORANGE, ls=(0, (4, 2)))
        ax.set_yscale("log"); ax.set_ylim(5e-3, 1.1); ax.set_xlim(0, 4)
        ax.set_xlabel("Size of residual, $|r|$"); ax.set_ylabel("Share of days beyond $|r|$" if j == 0 else "")
        panel(ax, "cd"[j])
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(color="#d9d8d3", label="Measured, histogram (a, b)"),
                        Line2D([], [], color=INK, lw=1.0, label="Measured (c, d)"),
                        Line2D([], [], color=BLUE, label="Fitted Student-$t$"),
                        Line2D([], [], color=ORANGE, ls=(0, (4, 2)), label="Normal, same typical spread")],
               loc="upper center", bbox_to_anchor=(0.5, 1.05), ncol=4, fontsize=7)
    fig.tight_layout(h_pad=1.2, w_pad=2)
    fig.savefig(OUT / "fig_noise_tails.pdf")
    plt.close(fig)


def fig_zone_maps():
    from matplotlib.colors import BoundaryNorm, LinearSegmentedColormap, Normalize
    from matplotlib.cm import ScalarMappable
    zm = ZoneMap()
    hot_plan = final_plan()
    npz = np.load(ROOT / "scenarios" / "greenway" / "sensitivities.npz")
    sites = [str(s) for s, ok in zip(npz["sites"], np.isfinite(npz[f"W_{COMPOSITE}"]).all(axis=1)) if ok]
    from scenarios.greenway_design import SEPARATION as sep

    # Map 1: separability of a single hot spot in each zone.
    panels = [("WWTP_7_days", "(a) Plant only,\n7 days", {"WT6011": 7}),
              ("inlets_7_days_each", "(b) Arriving sewers,\n7 days each", {"WT2203": 7, "WT1420": 7, "OS2272": 7}),
              ("greedy_hotspot", f"(c) Separation plan,\n{sum(hot_plan.values())} site-days", hot_plan)]
    nz = len(zm.summary) - 1
    cmap = LinearSegmentedColormap.from_list("seqblue", SEQ_BLUE)
    norm = BoundaryNorm(np.arange(-0.5, nz), cmap.N)
    fig, axes = plt.subplots(1, 3, figsize=(FULL_W, 3.6))
    labels = []
    for ax, (fname, title, plan) in zip(axes, panels):
        D = pd.read_csv(ROOT / "scenarios" / "greenway" / f"discrimination_{fname}.csv", index_col=0)
        D = D.loc[[z for z in D.index if z != "rest"], [z for z in D.columns if z != "rest"]]
        count = ((D >= sep).sum(axis=1)).astype(float).to_dict()
        labels.append((ax, *zm.draw(ax, count, cmap, norm, plan, title)))
    cb = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), ax=axes, orientation="horizontal", fraction=0.05,
                      pad=0.02, aspect=50, ticks=range(0, nz, 2))
    cb.set_label(f"Other zones from which a hot spot in this zone is separable (of {nz - 1})", fontsize=7)
    cb.outline.set_visible(False)
    for ax, items, obstacles in labels:
        place_labels(ax, items, obstacles, pad=0.8)
    fig.savefig(OUT / "fig_map_separability.pdf")
    plt.close(fig)

    # Map 2: standard deviation of each zone's log shedding factor.
    sd = pd.read_csv(ROOT / "scenarios" / "greenway" / "zone_sd.csv", index_col="zone")
    full = [c for c in sd.columns if c.startswith("greedy, full rank")][0]
    gr = pd.read_csv(ROOT / "scenarios" / "greenway" / "greedy.csv")
    first_full = gr[gr["rank"] == gr["rank"].max()].index[0]
    full_sites = {"WT6011": 1} | {r.plan.split("+")[1]: 1 for r in gr.iloc[:first_full + 1].itertuples()}
    panels = [("WWTP + inlets, 7 days", "(a) Plant and arriving sewers,\n7 days each",
               {"WT6011": 7, "WT2203": 7, "WT1420": 7, "OS2272": 7}),
              (full, f"(b) {len(full_sites)} sites,\n1 day each", full_sites),
              (f"all {len(sites)} sites, 7 days", f"(c) All {len(sites)} sites,\n7 days each", {s: 7 for s in sites})]
    vmax = float(np.nanmax(sd.to_numpy()))
    cmap2 = LinearSegmentedColormap.from_list("seqblue", SEQ_BLUE)
    norm2 = Normalize(0, vmax)
    fig, axes = plt.subplots(1, 3, figsize=(FULL_W, 3.6))
    labels = [(ax, *zm.draw(ax, sd[col].to_dict(), cmap2, norm2, plan, title)) for ax, (col, title, plan) in zip(axes, panels)]
    cb = fig.colorbar(ScalarMappable(norm=norm2, cmap=cmap2), ax=axes, orientation="horizontal", fraction=0.05,
                      pad=0.02, aspect=50)
    cb.set_label("Standard deviation of the zone's log shedding factor (natural-log units); grey: not identifiable",
                 fontsize=7)
    cb.outline.set_visible(False)
    for ax, items, obstacles in labels:
        place_labels(ax, items, obstacles, pad=0.8)
    fig.savefig(OUT / "fig_map_uncertainty.pdf")
    plt.close(fig)


SPLIT_SHARE_MIN = 0.01  # fig_zone_tree draws a split flow into another zone's outlet from this share of its composite


def fig_zone_tree():
    """(a) Which zone drains into which on the drainage tree, with the plant at the bottom, and the flow that a
    split (or a pipe flowing against its drawn direction) sends into another zone's outlet. (b) The zone the
    best guess names when each zone is hot, for the separation plan, with normal errors, no background, and
    kappa known (localization_confusion_<plan>.csv; rows sum to one)."""
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.patches import FancyArrowPatch
    from scenarios.propose_zones import zone_parents
    parent = zone_parents()
    d = np.load(ROOT / "scenarios" / "greenway" / "sensitivities.npz")
    W = pd.DataFrame(d[f"W_{COMPOSITE}"], index=[str(s) for s in d["sites"]], columns=[str(z) for z in d["zones"]])
    cut = pd.read_csv(ROOT / "scenarios" / "zones" / "zones_summary.csv", index_col="zone")["cut_node"]
    through = {z: not W.loc[cut[z], z] > OWN_SHARE for z in parent}
    kids: dict[str, list] = {}
    for z, p in parent.items():
        kids.setdefault(p, []).append(z)

    def ancestors(z):
        out = []
        while z in parent:
            z = parent[z]; out.append(z)
        return out

    # Leaves left to right; zone Z01 goes on the right of Z07's branches, next to Z12, so that the split
    # arrows between Z07, Z01, and Z12 are short.
    child_order = {"Z07": ["Z06", "Z03", "Z01"]}
    roots = ["Z11", "Z07", "Z12", "Z14"]
    assert sorted(roots) == sorted(kids["plant"])
    pos, leaf = {}, [0]

    def place(z, depth):
        ch = child_order.get(z, sorted(kids.get(z, [])))
        for c in ch:
            place(c, depth + 1)
        x = np.mean([pos[c][0] for c in ch]) if ch else leaf[0]
        if not ch:
            leaf[0] += 1
        pos[z] = (x, depth)

    for z in roots:
        place(z, 1)
    pos["plant"] = (np.mean([pos[z][0] for z in roots]), 0)

    fig, (a, b) = plt.subplots(1, 2, figsize=(FULL_W, 2.9), gridspec_kw=dict(width_ratios=[1.25, 1]))
    a.axis("off")
    for z, p in parent.items():
        a.add_patch(FancyArrowPatch(pos[z], pos[p], arrowstyle="-|>", mutation_scale=7, color=MUTED, lw=0.9,
                                    shrinkA=9, shrinkB=9, zorder=2))
    for z in parent:
        for y in parent:
            if y != z and parent[y] != z and z not in ancestors(y) and W.loc[cut[z], y] >= SPLIT_SHARE_MIN:
                a.add_patch(FancyArrowPatch(pos[y], pos[z], arrowstyle="-|>", mutation_scale=6, color=GREY, lw=0.7,
                                            ls=(0, (3, 2)), shrinkA=9, shrinkB=9, connectionstyle="arc3,rad=-0.3",
                                            zorder=1))
    for z, (x, y) in pos.items():
        if z == "plant":
            a.scatter([x], [y], s=70, marker="*", color=INK, zorder=4)
            a.text(x + 0.3, y, "plant", va="center", fontsize=7, color=INK)
            continue
        a.text(x, y, z, fontsize=6.5, color=INK, ha="center", va="center", zorder=4,
               bbox=dict(boxstyle="round,pad=0.25", facecolor="#eef3fb" if through[z] else "white",
                         edgecolor=BLUE if through[z] else MUTED, lw=0.7, ls="--" if through[z] else "-"))
    xs = [p[0] for p in pos.values()]; ys = [p[1] for p in pos.values()]
    a.set_xlim(min(xs) - 0.6, max(xs) + 0.6); a.set_ylim(-0.4, max(ys) + 0.4)
    a.legend(handles=[Line2D([], [], color=MUTED, lw=0.9, label="drains into (largest flow at each split)"),
                      Line2D([], [], color=GREY, lw=0.7, ls=(0, (3, 2)), label="smaller branch of a split, or a reversed pipe"),
                      Line2D([], [], ls="", marker="s", ms=6, mfc="#eef3fb", mec=BLUE, label="pass-through zone")],
             loc="upper center", bbox_to_anchor=(0.5, -0.02), fontsize=6, ncol=1, handlelength=2)
    panel(a, "a")

    fx = pd.read_csv(ROOT / "scenarios" / "greenway" / "localization_fixed.csv")
    sep = fx[fx.plan.str.startswith("greedy hot-spot")].iloc[-1].plan
    c = pd.read_csv(ROOT / "scenarios" / "greenway" / f"localization_confusion_{sep.replace(' ', '_').replace(',', '')}.csv",
                    index_col=0)
    cmap = LinearSegmentedColormap.from_list("share", ["#ffffff"] + SEQ_BLUE)
    im = b.imshow(c.to_numpy(), cmap=cmap, vmin=0, vmax=1)
    b.set_xticks(range(len(c)), list(c.columns), rotation=90, fontsize=6)
    b.set_yticks(range(len(c)), list(c.index), fontsize=6)
    b.tick_params(length=0)
    for sp in b.spines.values():
        sp.set_visible(False)
    for i, z in enumerate(c.index):  # outline the zones next to the hot one on the tree
        for j, y in enumerate(c.columns):
            if parent.get(z) == y or parent.get(y) == z:
                b.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, ec=ORANGE, lw=0.6))
    b.set_xlabel("Zone named (best guess)")
    b.set_ylabel("Zone that is hot")
    cb = fig.colorbar(im, ax=b, fraction=0.046, pad=0.03)
    cb.set_label("Share of runs", fontsize=7); cb.outline.set_visible(False)
    panel(b, "b")
    fig.tight_layout(w_pad=1.5)
    fig.savefig(OUT / "fig_zone_tree.pdf")
    plt.close(fig)


# ---------------------------------------------------------------------------------------------
def fig_localization():
    g_ = ROOT / "scenarios" / "greenway"
    fx = pd.read_csv(g_ / "localization_fixed.csv")
    ad = pd.read_csv(g_ / "localization_adaptive.csv").sort_values("K")  # same-day results, K up to every upstream site
    lg = pd.read_csv(g_ / "localization_adaptive_lag.csv")
    held = lg[(lg["mode"] == "held") & (lg.case == "realistic")].sort_values("K")
    sw = pd.read_csv(g_ / "localization_sigma_sweep.csv")
    g = fx[fx.plan.str.startswith("greedy hot-spot")]
    al = fx[fx.plan.str.startswith("all ")]
    pl = fx[fx.plan.str.startswith(("plant", "inlets"))]
    fig = plt.figure(figsize=(FULL_W, 4.6))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.25, 1])
    a = fig.add_subplot(gs[0, :]); b = fig.add_subplot(gs[1, 0]); c = fig.add_subplot(gs[1, 1])
    for ax in (a, b, c):
        grid(ax)
    a.plot(g.site_days, 100 * g.correct_mean, color=BLUE, marker="o", ms=2.5, label="Separation plan, Gaussian")
    a.plot(al.site_days, 100 * al.correct_mean, color=AQUA, marker="s", ms=4, label="All sites 1–14 d, Gaussian")
    a.scatter(pl.site_days, 100 * pl.correct_mean, s=28, marker="D", color=ORANGE, zorder=5, label="Plant or arriving sewers, 7 d")
    fr = pd.read_csv(g_ / "localization_fixed_robust.csv")
    fr = fr[fr.analysis == "robust"]
    a.scatter(fr.site_days, 100 * fr.correct, s=26, marker="o", facecolor="none", edgecolor=BLUE, lw=1, zorder=7,
              label="Fixed, heavy tails + background")
    a.plot(ad.site_days_median, 100 * ad.correct, color=INK, marker="*", ms=6, lw=1.1, zorder=8,
           label="Adaptive, same-day results")
    a.plot(held.site_days_median, 100 * held.correct, color=ORANGE, marker="*", ms=6, mfc="white", lw=1.1, zorder=8,
           label="Adaptive, held samples,\n2-day turnaround")
    # K labels set away from the curves, with a thin leader line to each point: same-day above-left, held below-right.
    kmax = int(ad.K.max())
    labels = ((ad, INK, {1: (-34, -10), 2: (-36, 4), 4: (-30, 16), kmax: (-14, 20)}),
              (held, ORANGE, {1: (26, -14), 2: (30, -12), 4: (34, -16), kmax: (14, -20)}))
    for d, col, offs in labels:
        for k, (dx, dy) in offs.items():
            r = d[d.K == k].iloc[0]
            a.annotate(f"K = {k}", (r.site_days_median, 100 * r.correct), xytext=(dx, dy), textcoords="offset points",
                       fontsize=6, color=col, ha="center", va="center",
                       arrowprops=dict(arrowstyle="-", color=col, lw=0.5, shrinkA=1, shrinkB=2.5))
    chance = 100 / n_hypothesis_zones()  # one hypothesis per zone
    a.axhline(chance, color=MUTED, lw=0.5, ls=":")
    a.text(200, chance + 1.5, "chance", fontsize=6.5, color=MUTED, ha="right")
    a.set_xscale("log")
    a.set_xticks([1, 3, 10, 30, 100, 200], ["1", "3", "10", "30", "100", "200"])
    a.set_xlabel("Site-days")
    a.set_ylabel("Hot zone named correctly (%)")
    a.set_ylim(0, 102)
    a.legend(loc="upper left", fontsize=6.5, frameon=False, handlelength=1.8)
    panel(a, "a")
    up = sw[sw.noise.str.startswith("upstream")]
    b.plot(up.sigma_upstream, up.greedy_all_pairs_site_days, color=BLUE, marker="o", ms=3, label="Separation plan")
    b.plot(up.sigma_upstream, up.adaptive_K2_site_days_median, color=INK, marker="*", ms=7, label="Adaptive, same-day, K = 2")
    b.axvline(float(yaml.safe_load(open(ROOT / "config" / "params.yaml"))["noise"]["sigma_ln_upstream"]), color=MUTED,
              lw=0.6, ls=":")
    b.set_xlabel("Upstream σ (plant at the measured ratio)")
    b.set_ylabel("Site-days")
    b.set_ylim(0, None)
    b.legend(loc="upper left", fontsize=5.5, frameon=False)
    panel(b, "b")
    ks = sorted(ad.K.unique())
    c.plot(ad.K, ad.days_median, color=INK, marker="*", ms=6, lw=1.1)
    c.plot(held.K, held.days_median, color=ORANGE, marker="*", ms=6, mfc="white", lw=1.1)
    c.set_xscale("log")
    c.set_xticks(ks, [f"{k:g}" for k in ks])
    c.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    c.set_xlabel("Upstream composites a day, K")
    c.set_ylabel("Campaign length,\ndays (median)")
    c.set_ylim(0, None)
    panel(c, "c")
    fig.tight_layout(h_pad=1.5, w_pad=2)
    fig.savefig(OUT / "fig_localization.pdf")
    plt.close(fig)

def fig_equity():
    E = ROOT / "scenarios" / "equity"
    zs = pd.read_csv(E / "minimax_zone_sd.csv", index_col="zone")
    start_col, start = first_full_rank(zs.columns)
    zs = zs[start_col]
    zi = pd.read_csv(E / "zone_indices.csv", index_col=0)
    d = np.load(ROOT / "scenarios" / "greenway" / "sensitivities.npz")
    W = pd.DataFrame(d[f"W_{COMPOSITE}"], index=d["sites"], columns=d["zones"])
    cut = pd.read_csv(ROOT / "scenarios" / "zones" / "zones_summary.csv", index_col="zone")["cut_node"]
    own = pd.Series({z: W.loc[cut[z], z] > OWN_SHARE for z in zs.index})
    st = pd.read_csv(E / "minimax_steps.csv")
    rx = pd.read_csv(E / "minimax_relaxed.csv")
    c2 = pd.read_csv(E / "constrained_steps_r2.csv")
    fig, (a, b) = plt.subplots(1, 2, figsize=(FULL_W, 2.5))
    for ax in (a, b):
        grid(ax)
    for m, col, lab in ((own, AQUA, "Zone with its own site"), (~own, BLUE, "Pass-through zone")):
        z = zs.index[m.to_numpy()]
        a.scatter(zi.loc[z, "onm_material"], zs[z], s=22, color=col, label=lab, zorder=3)
    zone_labels = [dict(xy=(zi.loc[z, "onm_material"], zs[z]), text=z, leader=True,
                        offsets=[(9, 5), (-9, 5), (0, 8), (11, -6), (-11, -6)] + ring((12, 16), centre=False),
                        kw=dict(fontsize=6, color=MUTED, ha="center", va="center")) for z in zs.index]
    zone_points = [(zi.loc[z, "onm_material"], zs[z], 3.4) for z in zs.index]
    a.set_yscale("log")
    a.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    a.set_yticks([1, 2, 4, 8], ["1", "2", "4", "8"])
    a.set_ylim(0.8, None)  # room for the labels of the zones near 1
    a.set_xlabel("Zone ON-Marg material resources score")
    a.set_ylabel("Zone SD, first full-rank plan")
    panel(a, "a")
    for plan, col, lab in (("Ds", BLUE, "Precision"), ("minimax", AQUA, "Fair")):
        q = st[st.plan == plan]
        b.plot(q.site_days, q.max_sd, color=col, label=f"{lab}, worst zone")
        b.plot(q.site_days, q.min_sd, color=col, lw=0.8, ls="--", label=f"{lab}, best zone")
    b.plot(c2.site_days, c2.max_sd, color=MUTED, lw=0.8, ls=":", label="Worst ≤ 2 × best, worst zone")
    b.scatter(rx.site_days, rx.relaxed_max_sd, s=12, marker="D", color=INK, zorder=5, label="Best possible worst zone")
    for fac in yaml.safe_load(open(ROOT / "config" / "params.yaml"))["design"]["equity_factors"]:
        b.axhline(np.log(fac), color=MUTED, lw=0.5, ls=":")
        b.text(st.site_days.max() * 1.05, np.log(fac), f"factor {fac}", fontsize=5.5, color=MUTED, ha="left", va="center")
    b.set_yscale("log")
    b.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    b.set_yticks([0.25, 0.5, 1, 2, 4, 8], ["0.25", "0.5", "1", "2", "4", "8"])
    b.set_xscale("log")
    ticks = [start] + [t for t in (30, 100, 300, 1000) if t > start]
    b.set_xticks(ticks, [f"{t:,}" for t in ticks])
    b.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    b.set_xlabel("Site-days")
    b.set_ylabel("Zone SD")
    panel(b, "b")
    fig.tight_layout(w_pad=2)
    fig.legend(*a.get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(0.27, 0.0), ncol=1, fontsize=6)
    fig.legend(*b.get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(0.73, 0.0), ncol=2, fontsize=6)
    place_labels(a, zone_labels, zone_points, pad=0.5)
    fig.savefig(OUT / "fig_equity.pdf")
    plt.close(fig)


def fig_limits():
    """Hot zone named with 95 % confidence against the hot-spot factor (greenway_adaptive_lag.py --kappa),
    fig_kappa.pdf in the main text; and the same against the plant concentration, with the laboratory's
    limits (greenway_detection.py), fig_si_limits.pdf in the SI."""
    G = ROOT / "scenarios" / "greenway"
    k = pd.read_csv(G / "localization_kappa.csv")
    d = pd.read_csv(G / "detection.csv")
    d["plant_conc"] = d.plant_conc.astype(float)
    lq = G / "detection_loq_only.csv"
    lv = pd.read_csv(ROOT / "scenarios" / "odm" / "n1_levels.csv").set_index("site")
    det = yaml.safe_load(open(ROOT / "config" / "params.yaml"))["detection"]
    n_sites = count_sites()
    greedy = plan_named(d.plan, r"greedy hot-spot, \d+ site-days")
    plans = (("adaptive, held, K=2", INK, "*", 8, "Adaptive, held samples, 2 a day"),
             (f"all {n_sites} sites, 7 days", AQUA, "s", 4, f"All {n_sites} sites, 7 days"),
             (greedy, BLUE, "o", 3.5, "Separation plan, " + greedy.split(", ")[1]))
    fa, a = plt.subplots(figsize=(HALF_W + 0.4, 2.6))
    fb, b = plt.subplots(figsize=(HALF_W + 0.4, 2.6))
    for ax in (a, b):
        grid(ax)
    for plan, col, mk, ms, lab in plans:
        for tau, ls, l2 in ((0.3, "-", ""), (0.5, "--", None)):
            x = k[(k.plan == plan) & np.isclose(k.tau, tau)].sort_values("kappa")
            a.plot(x.kappa, 100 * x.correct, color=col, ls=ls, marker=mk, ms=ms if tau == 0.3 else 0,
                   lw=1.2 if tau == 0.3 else 0.8, label=lab if tau == 0.3 else None)
    a.plot([], [], color=MUTED, ls="--", lw=0.8, label="Background 0.5 (solid: 0.3)")
    a.set_xscale("log")
    a.set_xticks([2, 3, 5, 7, 10], ["2", "3", "5", "7", "10"])
    a.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    a.set_xlabel("Hot-spot factor κ")
    a.set_ylabel("Named correctly, 95 % confidence (%)")
    a.set_ylim(0, 102)
    a.legend(loc="upper left", fontsize=5.5, handlelength=2)
    gr = lv.loc["GRWY"]
    xmax, xnl = 16000, 32000  # last finite level; position of the no-limit points
    b.axvspan(gr.q05, xmax * 1.25, color=GREY, alpha=0.15, lw=0)
    b.text(gr.q05 * 1.1, 97, "Greenway plant:\n95 % of dates\nabove this", fontsize=5.5, color=MUTED, ha="left",
           va="top")
    b.axvline(xmax * 1.25, color=MUTED, lw=0.6)
    for v, t in ((det["slod_gc_L"], "sLOD"), (det["sloq_gc_L"], "sLOQ")):
        b.axvline(v, color=MUTED, lw=0.5, ls=":")
        b.text(v, 101, t, fontsize=5.5, color=MUTED, ha="center", va="bottom")
    for plan, col, mk, ms, lab in plans:
        x = d[d.plan == plan].set_index("plant_conc").sort_index()
        fin = x[np.isfinite(x.index)]
        b.plot(fin.index, 100 * fin.confident, color=col, marker=mk, ms=ms, lw=1.2)
        b.plot([xnl], [100 * x.loc[np.inf, "confident"]], color=col, marker=mk, ms=ms, mfc="white", ls="none")
        if lq.exists():
            q = pd.read_csv(lq)
            q = q[q.plan == plan].sort_values("plant_conc")
            b.plot(q.plant_conc.astype(float), 100 * q.confident, color=col, lw=0.8, ls="--")
    if lq.exists():
        b.plot([], [], color=MUTED, ls="--", lw=0.8, label="sLOQ only")
        b.legend(loc="center right", bbox_to_anchor=(1.0, 0.52), fontsize=5.5, frameon=False)
    b.set_xscale("log")
    b.set_xlim(240, xnl * 1.3)
    b.set_xticks([300, 1000, 3000, 10000, xnl], ["300", "1,000", "3,000", "10,000", "no\nlimits"])
    b.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    b.set_xlabel("Plant N1 concentration under\nuniform shedding (gc/L)")
    b.set_ylim(0, 102)
    for f in (fa, fb):
        f.tight_layout()
    fa.savefig(OUT / "fig_kappa.pdf")
    fb.savefig(OUT / "fig_si_limits.pdf")
    plt.close(fa)
    plt.close(fb)


def fig_example_campaign(tag: str = ""):
    """One held-composite campaign with K = 2 (greenway_adaptive_lag.py --example; with tag "_multi", the
    two-zone analysis of greenway_two_hot.py --example, where (a) is each zone's probability of being hot
    summed over the sets that hold it)."""
    probs = pd.read_csv(ROOT / "scenarios" / "greenway" / f"example_campaign_probs{tag}.csv")
    an = pd.read_csv(ROOT / "scenarios" / "greenway" / f"example_campaign_analyses{tag}.csv")
    share_col = next(c for c in an.columns if c.startswith("share_from_"))
    hot = share_col.removeprefix("share_from_")
    zones = [c for c in probs.columns if c != "morning"]
    days = probs["morning"].to_numpy()
    P = probs[zones].to_numpy()
    zi = zones.index(hot)
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(FULL_W, 4.6), sharex=True, gridspec_kw=dict(height_ratios=[1.3, 1]))
    rivals = [z for z in np.argsort(-P.max(axis=0)) if z != zi][:2]
    for z in range(len(zones)):
        if z != zi and z not in rivals:
            a1.plot(days, P[:, z], color=GREY, lw=0.7, alpha=0.6, drawstyle="steps-post")
    peaks = [int(P[:, z].argmax()) for z in rivals]
    close = len(peaks) == 2 and abs(days[peaks[0]] - days[peaks[1]]) <= 2  # labels would overlap
    for z, c, k in zip(rivals, ["#5f97da", "#2a5ea8"], peaks):
        a1.plot(days, P[:, z], color=c, lw=1.1, drawstyle="steps-post")
        left = close and days[k] == min(days[q] for q in peaks) and k != max(peaks, key=lambda q: days[q])
        a1.annotate(zones[z].replace("rest", "residual"), (days[k], P[k, z]), xytext=(-2 if left else 2, 3),
                    textcoords="offset points", fontsize=6.5, color=c, ha="right" if left else "left")
    a1.plot(days, P[:, zi], color=ORANGE, lw=1.8, drawstyle="steps-post")
    a1.annotate(f"{hot} (hot zone)", (days[-1], P[-1, zi]), xytext=(-4, 4), textcoords="offset points",
                ha="right", fontsize=7, color=ORANGE, fontweight="bold")
    a1.axhline(0.95, color=INK, lw=0.6, ls=(0, (4, 2)))
    a1.text(days[0], 0.97, "95 %: the zone is named" if tag else "95 %: the campaign names a zone", fontsize=6.5,
            color=MUTED)
    a1.axhline(1 / len(zones), color=GREY, lw=0.5, ls=":")
    a1.text(days[-1], 1 / len(zones) + 0.02, "equal odds", fontsize=6.5, color=MUTED, ha="right")
    a1.set_ylim(0, 1.05)
    a1.set_ylabel("Probability that the zone is hot\n(each morning)")
    panel(a1, "a")
    plant = "WT6011"
    arriving = {"WT2203", "WT1420", "OS2272"}  # the arriving sewers (the fourth stream is the WT6005 force main)
    first = an.groupby("site").lab_day.min()
    used = [plant] + [s for s in first.sort_values(kind="stable").index if s != plant]
    used = [plant] + sorted(used[1:], key=lambda s: (an.loc[an.site == s, share_col].iloc[0] > 0.01, first[s]))
    row = {s: i for i, s in enumerate(used)}
    for t, b in an.groupby("lab_day", sort=True):
        sites = list(b.site)
        for j, s in enumerate(sites):
            dx = 0.18 * (sites.count(s) > 1) * (1 if sites.index(s) != j else -1)
            share = b[share_col].iloc[j]
            col = GREY if s == plant else (ORANGE if share > 0.01 else BLUE)
            a2.scatter(t + dx, row[s], s=14, color=col, zorder=3, linewidths=0)
    for s in used[1:]:
        share = an.loc[an.site == s, share_col].iloc[0]
        a2.text(1.01, row[s], f"{100 * share:.0f} %", transform=a2.get_yaxis_transform(), va="center",
                fontsize=6.5, color=ORANGE if share > 0.01 else MUTED)
    a2.text(1.01, -0.9, f"from {hot}", transform=a2.get_yaxis_transform(), va="center", fontsize=6.5, color=MUTED)
    a2.set_yticks(range(len(used)), [f"{s} (plant)" if s == plant else f"{s} (arriving sewer)" if s in arriving else s
                                     for s in used])
    a2.invert_yaxis()
    a2.set_xlabel("Day of campaign")
    a2.set_ylabel("Composites analyzed")
    a2.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    panel(a2, "b")
    for ax in (a1, a2):
        grid(ax, "x")
    fig.align_ylabels()
    fig.savefig(OUT / f"fig_example_campaign{tag}.pdf")
    plt.close(fig)


def fig_mismatch():
    # Held campaigns with K = 2 when the simulated truth departs from the analysis model
    # (scenarios/greenway_adaptive_lag.py --mismatch and --mismatch-cautious).
    g = ROOT / "scenarios" / "greenway"
    d = pd.read_csv(g / "localization_mismatch.csv")
    c = pd.read_csv(g / "localization_mismatch_cautious.csv")
    src = (ROOT / "scenarios" / "greenway_adaptive.py").read_text()
    tau_a = float(re.search(r"^TAU_A = ([\d.]+)", src, re.M).group(1))
    tau_c = float(re.search(r"^TAU_CAUTIOUS = ([\d.]+)", src, re.M).group(1))
    kappas = sorted(d.kappa.unique())
    cols = dict(zip(kappas, ["#86b6ef", "#3987e5", "#1c5cab", "#0d366b"]))
    fig, axes = plt.subplots(1, 3, figsize=(FULL_W, 2.4))
    for ax, metric, ylab, letter in ((axes[0], "correct_given_localized", "Names that are right (%)", "a"),
                                     (axes[1], "correct", "Campaigns that name\nthe right zone (%)", "b")):
        grid(ax)
        for k in kappas:
            for m, ls in ((d, "-"), (c, (0, (3, 2)))):
                q = m[(m.kappa == k) & (m.bias == 0)].sort_values("tau")
                ax.plot(q.tau, 100 * q[metric], color=cols[k], ls=ls, marker="o", ms=2.5, lw=1.2)
        ax.axvline(tau_a, color=MUTED, lw=0.6, ls=":")
        ax.set_xlabel("True background between zones, $\\tau$"); ax.set_ylabel(ylab)
        ax.set_ylim(0, 102); ax.set_xticks(sorted(d.tau.unique()))
        panel(ax, letter)
    ax = axes[2]
    grid(ax)
    for k in kappas:
        q = d[(d.kappa == k) & (d.tau == tau_a)].sort_values("bias")
        ax.plot(q.bias, 100 * q.correct_given_localized, color=cols[k], marker="o", ms=2.5, lw=1.2)
    ax.set_xlabel("Site bias (log standard deviation)"); ax.set_ylabel("Names that are right (%)")
    ax.set_ylim(0, 102); ax.set_xticks(sorted(d.bias.unique()))
    panel(ax, "c")
    handles = [Line2D([], [], color=cols[k], lw=1.5, label=f"$\\kappa$ = {k:g}") for k in kappas]
    handles += [Line2D([], [], color=INK, lw=1.2, label=f"Analysis assumes $\\tau$ = {tau_a:g}"),
                Line2D([], [], color=INK, lw=1.2, ls=(0, (3, 2)), label=f"Analysis assumes $\\tau$ = {tau_c:g}")]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.1), ncol=6, fontsize=6.5,
               handlelength=2.2, columnspacing=1.2)
    fig.tight_layout(w_pad=1.5)
    fig.savefig(OUT / "fig_mismatch.pdf")
    plt.close(fig)


# The two-zone analysis (scenarios/greenway_two_hot.py), for the SI. A campaign names a set of hot zones,
# one zone or a pair. "First zone named" is the first zone whose probability of being hot reaches the
# stopping level; "set named right" is a named set equal to the true set of hot zones.
def wilson(p, n, z=1.96):
    """Wilson score interval (95 % by default) for a proportion p from n independent trials."""
    p = np.asarray(p, dtype=float)
    centre = (p + z**2 / (2 * n)) / (1 + z**2 / n)
    half = z / (1 + z**2 / n) * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2))
    return centre - half, centre + half


def fig_two_zone_kappa():
    """Hot zones named against the hot-spot factor, with one and two hot zones in the truth (--kappa)."""
    from scenarios.greenway_localization import N_REP_ADAPT
    d = pd.read_csv(ROOT / "scenarios" / "greenway" / "localization_kappa_multi.csv")
    # Campaigns per point: N_REP_ADAPT for each true zone, for every plan (greenway_adaptive_lag.kappa_sweep).
    nz = (pd.read_csv(ROOT / "scenarios" / "zones" / "zones_summary.csv", index_col="zone").index != "rest").sum()
    n = N_REP_ADAPT * nz
    plans = [("adaptive", INK, "*", 6, "Adaptive, held samples"), ("all ", AQUA, "s", 3, "All sites, 7 d"),
             ("greedy", BLUE, "o", 3, "Separation plan")]
    taus = sorted(d.tau.unique())
    styles = dict(zip(taus, ["-", (0, (3, 2))]))
    fig, axes = plt.subplots(2, 2, figsize=(FULL_W, 4.2), sharex=True, sharey=True)
    for i, h in enumerate((1, 2)):
        for j, (metric, title) in enumerate((("first_correct", "First zone named is a hot zone"),
                                              ("correct", "Set named is the true set"))):
            ax = axes[i, j]
            grid(ax)
            for key, col, mk, ms, _ in plans:
                for t in taus:
                    q = d[d.plan.str.startswith(key) & (d.hot_zones == h) & (d.tau == t)].sort_values("kappa")
                    ax.plot(q.kappa, 100 * q[metric], color=col, marker=mk, ms=ms, lw=1.1, ls=styles[t])
                    # 95 % Wilson interval of the Monte Carlo proportion.
                    lo, hi = wilson(q[metric], n)
                    ax.errorbar(q.kappa, 100 * q[metric], yerr=[100 * (q[metric] - lo), 100 * (hi - q[metric])],
                                fmt="none", ecolor=col, elinewidth=0.8, capsize=3, capthick=0.8)
            ax.set_xscale("log")
            ax.set_xticks(sorted(d.kappa.unique()), [f"{k:g}" for k in sorted(d.kappa.unique())])
            ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
            ax.set_ylim(0, 102)
            ax.set_title(f"{title}, {'one hot zone' if h == 1 else 'two hot zones'}", fontsize=7.5)
            if i == 1:
                ax.set_xlabel("Hot-spot factor, $\\kappa$")
            if j == 0:
                ax.set_ylabel("Campaigns (%)")
            panel(ax, "abcd"[2 * i + j])
    handles = [Line2D([], [], color=c, marker=mk, ms=ms, lw=1.1, label=lab) for _, c, mk, ms, lab in plans]
    handles += [Line2D([], [], color=MUTED, lw=1.1, ls=styles[t], label=f"True background $\\tau$ = {t:g}")
                for t in taus]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.06), ncol=5, fontsize=6.5,
               handlelength=2.2, columnspacing=1.2)
    fig.tight_layout(h_pad=1.2, w_pad=1.5)
    fig.savefig(OUT / "fig_two_zone_kappa.pdf", bbox_inches="tight")
    plt.close(fig)


def fig_two_zone_stress():
    """Held-out stress tests of the same-day adaptive campaign with K = 2 (--stress)."""
    s = pd.read_csv(ROOT / "scenarios" / "greenway" / "localization_adaptive_stress_multi.csv")
    a = pd.read_csv(ROOT / "scenarios" / "greenway" / "localization_adaptive_multi.csv")
    s = pd.concat([a[a.K == 2], s], ignore_index=True)
    s = s[s.case != "no hot spot"]
    labels = [c[0].upper() + c[1:] for c in s.case]
    y = np.arange(len(s))
    fig, ax = plt.subplots(figsize=(FULL_W, 3.0))
    grid(ax, "x")
    h = 0.27
    ax.barh(y - h, 100 * s.first_correct, h, color=BLUE, label="First zone named is a hot zone")
    ax.barh(y, 100 * s.first_named, h, color="#a9c8ee", label="A first zone is named")
    ax.barh(y + h, 100 * s.correct, h, color=ORANGE, label="Set named is the true set")
    ax.set_yticks(y, labels, fontsize=7)
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("Campaigns (%)")
    null = pd.read_csv(ROOT / "scenarios" / "greenway" / "localization_adaptive_stress_multi.csv")
    null = null[null.case == "no hot spot"].iloc[0]
    ax.text(1.0, -0.25, f"With no hot spot, {100 * null.false_localization:.1f} % of campaigns name a set",
            transform=ax.transAxes, ha="right", va="top", fontsize=6.5, color=MUTED)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, fontsize=6.5, frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "fig_two_zone_stress.pdf")
    plt.close(fig)


def fig_two_zone_mismatch():
    """Held campaigns with K = 2 and one hot zone when the truth departs from the analysis model (--mismatch)."""
    d = pd.read_csv(ROOT / "scenarios" / "greenway" / "localization_mismatch_multi.csv")
    src = (ROOT / "scenarios" / "greenway_adaptive.py").read_text()
    tau_a = float(re.search(r"^TAU_A = ([\d.]+)", src, re.M).group(1))
    kappas = sorted(d.kappa.unique())
    cols = dict(zip(kappas, ["#86b6ef", "#3987e5", "#1c5cab", "#0d366b"]))
    fig, axes = plt.subplots(1, 3, figsize=(FULL_W, 2.4))
    for ax, metric, ylab, letter in ((axes[0], "first_correct_given_named", "First zones named\nthat are right (%)", "a"),
                                     (axes[1], "first_correct", "Campaigns whose first zone\nnamed is right (%)", "b")):
        grid(ax)
        for k in kappas:
            q = d[(d.kappa == k) & (d.bias == 0)].sort_values("tau")
            ax.plot(q.tau, 100 * q[metric], color=cols[k], marker="o", ms=2.5, lw=1.2)
        ax.axvline(tau_a, color=MUTED, lw=0.6, ls=":")
        ax.set_xlabel("True background between zones, $\\tau$"); ax.set_ylabel(ylab)
        ax.set_ylim(0, 102); ax.set_xticks(sorted(d.tau.unique()))
        panel(ax, letter)
    ax = axes[2]
    grid(ax)
    for k in kappas:
        q = d[(d.kappa == k) & (d.tau == tau_a)].sort_values("bias")
        ax.plot(q.bias, 100 * q.first_correct_given_named, color=cols[k], marker="o", ms=2.5, lw=1.2)
    ax.set_xlabel("Site bias (log standard deviation)"); ax.set_ylabel("First zones named\nthat are right (%)")
    ax.set_ylim(0, 102); ax.set_xticks(sorted(d.bias.unique()))
    panel(ax, "c")
    handles = [Line2D([], [], color=cols[k], lw=1.5, label=f"$\\kappa$ = {k:g}") for k in kappas]
    handles += [Line2D([], [], color=MUTED, lw=0.6, ls=":", label=f"Analysis assumes $\\tau$ = {tau_a:g}")]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.1), ncol=5, fontsize=6.5,
               handlelength=2.2, columnspacing=1.2)
    fig.tight_layout(w_pad=1.5)
    fig.savefig(OUT / "fig_two_zone_mismatch.pdf", bbox_inches="tight")
    plt.close(fig)


def fig_example_campaign_multi():
    fig_example_campaign("_multi")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    figs = (fig_hydraulics, fig_representation, fig_design, fig_noise, fig_noise_tails, fig_zones_plan, fig_zone_maps, fig_zone_tree, fig_localization,
            fig_example_campaign, fig_mismatch, fig_equity, fig_zones_onmarg, fig_candidates, fig_limits,
            fig_two_zone_kappa, fig_two_zone_stress, fig_example_campaign_multi, fig_two_zone_mismatch)
    only = set(sys.argv[1:])
    for f in figs:
        if only and f.__name__ not in only:
            continue
        f()
        print("wrote", f.__name__)


if __name__ == "__main__":
    main()
