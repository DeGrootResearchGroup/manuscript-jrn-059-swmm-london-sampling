"""Build the SWMM model of the full Greenway (WT6011) catchment with swmmbuilder.

Method (parameters in config/params.yaml):
- Network: City export, Built SAN pipes, overflow pipes dropped, node layers read, and nodes within
  0.5 m merged unless their inverts differ by > 1 m. Before the merge, node IDs reused for structures more than
  `network.split_tolerance_m` apart are split into one node per structure (FH207a, FH207b, ...), each listed in
  `reused_ids.csv`. Pipe 144019's node IDs are swapped to match its drawing and inverts. GIS gaps filled by swmmbuilder's rules
  (every fill flagged in `data_gaps.csv`).
- Loop fixes, provisional pending confirmation from the City: Dingman Creek P.S.
  passes flow by gravity (force main 112216 dropped); the 2020 Dingman Dr force main 299074
  dropped; the two self-loop pipes dropped. Pond Mills keeps its force main to PM171.
- The two Ridout St N pipes still marked Proposed in the GIS are taken as built (the Ridout St
  work is assumed complete, pending confirmation from the City).
- Pump stations: an ideal pump at each station with a force main; force mains kept as conduits
  with London's Hazen-Williams C by diameter. Stations fed from outside the data get no inflow.
- Population: swmmbuilder's `allocate_population` over every Built SAN gravity pipe in the city
  (force mains take no connections). Each 2021 Census dissemination block's people are shared
  among the pipes within `loading.block_pipe_distance_m` of the block (block edges follow the
  streets the sewers run under, so a pipe serves the blocks on both sides), in proportion to
  private drain connections (`PDC_Count`). Invalid or missing counts are imputed from the block's
  median connections per metre, or set to one connection where that median is 0, and every pipe
  of a block with no connections gets one. Each share is lumped at the pipe's upstream node. A
  block with no pipe that close goes to its nearest pipe if its zoning is mainly residential (a
  development on private sewers, say) and that pipe is within `loading.block_nearest_max_m`, and
  otherwise contributes nothing (rural, on septic systems). The catchment keeps the shares of its
  own pipes.
- Residential sanitary flow: 230 L/cap/d with the household diurnal pattern of params.yaml,
  written to [DWF]/[PATTERNS].
- Non-residential flow: every gravity pipe goes to the City zoning polygon containing its midpoint.
  Each commercial, institutional, or industrial polygon gets its area within the network footprint
  times the City's design allowance for its land use (relative weights only), shared over its
  pipes by length and lumped at their upstream nodes; the total is scaled to
  `loading.nonresidential.total_L_s`. Each land use has an hourly pattern, written as a repeating
  [TIMESERIES] (one per land use, or one per node where land uses mix) and applied as the
  time-series part of the node's [INFLOWS] row. No biomarker.
- Infiltration: `loading.infiltration_L_s`, steady, shared over the gravity pipes by length and
  lumped at their upstream nodes, written as the baseline of the node's [INFLOWS] row (a node can
  carry only one hourly [DWF] pattern, so neither can share the sanitary row). The two totals are
  set by hydraulics/calibrate_loading.py.

Outputs (hydraulics/greenway/): greenway.inp, node_loading.csv, data_gaps.csv, reused_ids.csv, and build_log.txt.

Run: python hydraulics/build_greenway.py [--out DIR] [--infiltration L_S] [--nonresidential L_S]
"""

import dataclasses
import io
import logging
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
import yaml

from swmmbuilder import (
    LONDON_ON,
    Network,
    PopulationAllocation,
    PumpStation,
    allocate_population,
    dwf_from_population,
    strip_leading_zeros,
)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "hydraulics" / "greenway"
PARAMS = yaml.safe_load(open(ROOT / "config" / "params.yaml"))
OUTLET = PARAMS["hydraulics"]["outlet"]
# PR 36 sets this in london_on.toml; swmmbuilder at PR 41 doesn't have it yet.
SCHEMA = dataclasses.replace(LONDON_ON, crs="EPSG:2958")
MAX_PLAUSIBLE_PDC = 100

# Provisional loop fixes, pending confirmation from the City, by OBJECTID.
DROPPED_PIPES = {
    112216: "Dingman Creek P.S. force main to WO893: station taken as gravity pass-through via the 2011 outlet",
    299074: "Dingman Dr force main WT7026 -> WT7025 (2020, no inverts): loops against the 2009 Wonderland main",
    144575: "self-loop CV364 -> CV364 (0.1 m)",
    144194: "self-loop WT2265 -> WT2265 (0.3 m)",
}
# Pipes the GIS still marks Proposed though taken as built (the Ridout St work is assumed
# complete, pending confirmation from the City), by OBJECTID. Without them ~590 maintenance holes upstream of
# DS1893, including the Victoria Hospital area, don't reach the plant.
IN_SERVICE_PIPES = {
    328065: "Ridout St N 900 mm DS1893 -> DS1894 (Proposed in GIS)",
    328066: "Ridout St N 900 mm DS1894 -> DS1895 (Proposed in GIS)",
}
# Pipes whose node IDs are recorded the wrong way round (drawing and inverts agree with each other, not with the
# IDs), by OBJECTID: their upstream and downstream IDs are swapped, and their inverts kept.
SWAPPED_IDS = {
    144019: "Heardcreek Trail, recorded FH212 -> FH213 but drawn and graded from FH213 (FH240 in the maintenance-hole "
            "layer) to FH212 (FH239), where 144025 leaves at its downstream invert, 269.93 m",
}
NOT_PUMPED = {"WO6001": "gravity pass-through (see DROPPED_PIPES)", OUTLET: "outlet"}
# Lift stations missing from the City's station layer: a force main
# leaves the node and climbs, so the flow must be pumped.
EXTRA_STATIONS = {"SH93": "force main 135454 climbs 20 m (232.2 -> 252.6 m) from SH93; no station in the layer"}


def load_network(log) -> Network:
    pipes = gpd.read_file(DATA / "Sewer_Pipes.geojson")
    dropped = pipes["OBJECTID"].isin(DROPPED_PIPES)
    for oid, why in DROPPED_PIPES.items():
        log(f"dropped pipe {oid}: {why}")
    in_service = pipes["OBJECTID"].isin(IN_SERVICE_PIPES)
    pipes.loc[in_service, "ConstructedStatus"] = "Built"
    for oid, why in IN_SERVICE_PIPES.items():
        log(f"pipe {oid} taken as built: {why}")
    swapped = pipes["OBJECTID"].isin(SWAPPED_IDS)
    pipes.loc[swapped, ["UpstreamID", "DownstreamID"]] = pipes.loc[swapped, ["DownstreamID", "UpstreamID"]].to_numpy()
    for oid, why in SWAPPED_IDS.items():
        log(f"pipe {oid}: node IDs swapped ({why})")
    # Pipe and drop-structure inverts outside the schema's plausible elevation range are data
    # errors (e.g. 25089.0 for 250.89, or drop heights in the invert column): treat as missing.
    lo, hi = SCHEMA.rim_range
    for col in ("UpstreamInvert", "DownstreamInvert", "DropStructureInvert"):
        x = pd.to_numeric(pipes[col], errors="coerce")
        bad = x.notna() & (x != 0) & ((x < lo) | (x > hi))
        for oid, val in zip(pipes.loc[bad, "OBJECTID"], x[bad]):
            log(f"pipe {oid}: {col} {val} outside {lo:g}-{hi:g} m, treated as missing")
        pipes.loc[bad, col] = np.nan
    return Network(
        pipes[~dropped],
        schema=SCHEMA,
        maintenance_holes=DATA / "Sewer_Manholes_SAN.geojson",
        pump_stations=DATA / "Pumping_Stations.geojson",
        outfalls=DATA / "Sewer_Outfalls.geojson",
        other_nodes=DATA / "Sewer_Other_Nodes.geojson",
        include_overflows=False,
        normalize_ids=strip_leading_zeros,
        snap_tolerance=0.5,
        max_invert_difference=1.0,
        split_tolerance=PARAMS["network"]["split_tolerance_m"],
    )


def blocks() -> gpd.GeoDataFrame:
    """The 2021 dissemination blocks of London (data/census/), indexed by block ID (rpid is the DA),
    with `residential`: True where most of the block's area is zoned residential (the City's
    GeneralizedLandUse)."""
    db = gpd.read_file(DATA / "census" / "db_2021_london.gpkg").set_index("id").to_crs(SCHEMA.crs)
    zoning = gpd.read_file(DATA / "Zoning_Areas.geojson").to_crs(db.crs)
    parts = gpd.overlay(db[["geometry"]].reset_index(), zoning[["GeneralizedLandUse", "geometry"]],
                        how="intersection", keep_geom_type=True)
    area = parts.assign(a=parts.area).pivot_table(index="id", columns="GeneralizedLandUse", values="a", aggfunc="sum")
    db["residential"] = (area.idxmax(axis=1) == "RESIDENTIAL").reindex(db.index, fill_value=False)
    return db


def allocate(net: Network, db: gpd.GeoDataFrame | None = None) -> PopulationAllocation:
    """The 2021 block population on the Built SAN pipes of the city and at their upstream nodes (see
    module docstring). The data are read here; the allocation is swmmbuilder's."""
    return allocate_population(net, blocks() if db is None else db, population="pop",
                               max_distance=PARAMS["loading"]["block_pipe_distance_m"], sewered="residential",
                               max_nearest_distance=PARAMS["loading"]["block_nearest_max_m"],
                               weight="PDC_Count", max_weight=MAX_PLAUSIBLE_PDC)


def pipe_population(net: Network) -> gpd.GeoDataFrame:
    """The allocation of `allocate` for the scenario scripts: one row per pipe and block it serves,
    indexed by pipe_id, with length, db (block), da (the block's DA), pdc (connections, imputed for
    that block), pdc_imputed, population, and the pipe's midpoint as geometry. A pipe's people are
    the sum of its rows."""
    db = blocks()
    pipes = allocate(net, db).pipes.rename(columns={"weight": "pdc", "weight_imputed": "pdc_imputed", "polygon": "db"})
    pipes["da"] = pipes["db"].map(db["rpid"].astype(str))
    mid = net.full_data.set_index("pipe_id").geometry.interpolate(0.5, normalized=True)
    cols = ["length", "db", "da", "pdc", "pdc_imputed", "population"]
    return gpd.GeoDataFrame(pipes[cols], geometry=mid.reindex(pipes.index).to_numpy(), crs=mid.crs)


def footprint(pipes: gpd.GeoDataFrame):
    """Network footprint of ``pipes``: within d of a pipe, gaps narrower than ~d filled in, with d
    twice the median pipe length capped at 5 % of the extent (the rule of swmmbuilder PR 36).
    Returns the footprint polygon and d."""
    xmin, ymin, xmax, ymax = pipes.total_bounds
    d = min(2.0 * float(np.median(pipes.geometry.length)), 0.05 * max(xmax - xmin, ymax - ymin))
    geom = shapely.union_all(shapely.buffer(pipes.geometry.to_numpy(), d + d / 3)).buffer(-d / 3)
    return geom, d


def footprint_area_ha(pipes: gpd.GeoDataFrame) -> tuple[float, float]:
    """Area (ha) of the network footprint of ``pipes``, and d (see ``footprint``)."""
    geom, d = footprint(pipes)
    return geom.area / 1e4, d


NONRES_USES = ("COMMERCIAL", "INSTITUTIONAL", "INDUSTRIAL")


def nonresidential_loading(grav: pd.DataFrame, pipes: gpd.GeoDataFrame, fp, total_L_s: float) -> pd.DataFrame:
    """Non-residential flow (L/s) at each upstream node, by land use (see module docstring).

    ``grav``: gravity pipes of the catchment (columns up, pipe, length); ``pipes``: their geometry,
    indexed by pipe id; ``fp``: the network footprint polygon. Returns a nodes x land-use frame
    whose values sum to ``total_L_s``, and the per-polygon table for the log."""
    cfg = PARAMS["loading"]["nonresidential"]
    zones = gpd.read_file(ROOT / cfg["zoning"]).to_crs(pipes.crs).reset_index(drop=True)
    mid = gpd.GeoDataFrame({"pipe": grav["pipe"].to_numpy(), "up": grav["up"].to_numpy(),
                            "length": grav["length"].to_numpy()},
                           geometry=pipes.loc[grav["pipe"]].geometry.interpolate(0.5, normalized=True).to_numpy(),
                           crs=pipes.crs)
    j = gpd.sjoin(mid, zones[["GeneralizedLandUse", "geometry"]], how="inner", predicate="within")
    j = j[~j.index.duplicated()]  # a midpoint on a shared edge goes to the first polygon
    j = j[j["GeneralizedLandUse"].isin(NONRES_USES)]
    polys = zones.loc[j["index_right"].unique()].copy()
    polys["area_ha"] = polys.geometry.intersection(fp).area / 1e4
    polys["weight_L_d"] = polys["area_ha"] * polys["GeneralizedLandUse"].map(cfg["weights_L_ha_day"])
    j["q"] = (j["length"] / j.groupby("index_right")["length"].transform("sum")
              * j["index_right"].map(polys["weight_L_d"]))
    j["q"] *= total_L_s / j["q"].sum()
    by_node = j.pivot_table(index="up", columns="GeneralizedLandUse", values="q", aggfunc="sum", fill_value=0.0)
    return by_node.reindex(columns=list(NONRES_USES), fill_value=0.0), polys


def _hourly_timeseries(name: str, pattern, n_days: int) -> str:
    """A [TIMESERIES] block (hours from the start) that holds each hourly multiplier for the whole
    hour, repeated for ``n_days``: SWMM interpolates time series linearly, so each hour has a point
    at its start and one a minute before its end. A closing point at the end of the run keeps the
    last report time inside the series (SWMM takes zero beyond its end)."""
    rows = []
    for day in range(n_days):
        for h, v in enumerate(pattern):
            t0 = 24 * day + h
            rows.append(f"{name:<16} {t0:.4f}     {v:.4f}\n")
            rows.append(f"{name:<16} {t0 + 59 / 60:.4f}     {v:.4f}\n")
    rows.append(f"{name:<16} {24 * n_days:.4f}     {pattern[0]:.4f}\n")
    return "".join(rows)


OUTFALL_SUFFIX = "_OUT"
DUMMY_LENGTH = 30.0  # m; a 1 m conduit set the DYNWAVE time step 97 % of the time


def _insert_rows(text: str, section: str, rows: str) -> str:
    """Insert ``rows`` after the comment header of ``[section]``."""
    i = text.index(f"[{section}]\n")
    j = i + len(section) + 3
    while text[j:].startswith(";;"):
        j = text.index("\n", j) + 1
    return text[:j] + rows + text[j:]


def _single_inlet_outfall(text: str, outlet: str) -> str:
    """Make ``outlet`` a junction and add a free outfall just below it, joined by a short, wide
    dummy conduit: under DYNWAVE an outfall may have only one inlet link (SWMM ERROR 141), and the
    Greenway inlet node has three. Transport ignores the dummy conduit (the sampler is ``outlet``)."""
    out = outlet + OUTFALL_SUFFIX
    i = text.index("[OUTFALLS]")
    end = text.index("\n[", i)
    row = next(r for r in text[i:end].splitlines() if r.split() and r.split()[0] == outlet)
    invert = float(row.split()[1])
    text = text[:i] + text[i:end].replace(row + "\n", f"{out:<16} {invert - 0.01 * DUMMY_LENGTH:<10.3f} FREE                         NO\n") + text[end:]
    text = _insert_rows(text, "JUNCTIONS", f"{outlet:<16} {invert:<10.3f} 0.0        0.0        0.0        0.0\n")
    link = f"{outlet}_DUMMY"
    text = _insert_rows(text, "CONDUITS", f"{link:<16} {outlet:<16} {out:<16} {DUMMY_LENGTH:<10} 0.01       0.0        0.0        0.0        0.0\n")
    text = _insert_rows(text, "XSECTIONS", f"{link:<16} CIRCULAR     3.0              0.0        0.0        0.0        1.0\n")
    c = text.index("[COORDINATES]")
    xy = next(r for r in text[c:].splitlines() if r.split() and r.split()[0] == outlet).split()[1:3]
    return _insert_rows(text, "COORDINATES", f"{out:<16} {float(xy[0]) + 1.0} {xy[1]}\n")


def main(out: Path = OUT, infiltration_L_s: float | None = None, nonresidential_L_s: float | None = None) -> None:
    """Build into ``out``; the two totals default to config/params.yaml (calibrate_loading.py overrides them)."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    q_inf = PARAMS["loading"]["infiltration_L_s"] if infiltration_L_s is None else infiltration_L_s
    q_nonres = PARAMS["loading"]["nonresidential"]["total_L_s"] if nonresidential_L_s is None else nonresidential_L_s
    lines = []

    def log(msg):
        lines.append(msg)
        print(msg)

    stream = io.StringIO()
    logging.basicConfig(level=logging.INFO, handlers=[logging.StreamHandler(stream)])

    net = load_network(log)
    sub = net.catchment(OUTLET)
    G = sub.graph
    report = sub.validate()
    log(f"catchment {OUTLET}: {G.number_of_nodes()} nodes, {G.number_of_edges()} pipes, "
        f"{len(report.splits)} splits, {len(report.cycles)} cycles, {len(report.force_mains)} force-main pipes")
    log(f"cycles: {report.cycles}")
    splits = net.split_report.assign(
        node=net.split_report["new_id"].map(net.resolve),
        in_catchment=lambda r: r["node"].isin(set(G.nodes)),
    )
    splits.to_csv(out / "reused_ids.csv", index=False)
    log(f"reused node IDs: {len(net.splits)} split into {len(splits)} nodes "
        f"({splits.groupby('node_id')['in_catchment'].any().sum()} IDs in the catchment)")
    for row in splits[splits.groupby("node_id")["in_catchment"].transform("any")].itertuples():
        merged = f", merged into {row.node}" if row.node != row.new_id else ""
        log(f"  {row.node_id} -> {row.new_id}: pipes {', '.join(map(str, row.pipes))}; {row.separation:,.0f} m from "
            f"the other structures; attributes from {'its pipes' if row.attributes == 'pipes' else row.layer}{merged}"
            f"{'' if row.in_catchment else '; not in the catchment'}")

    P = net.full_data.set_index("pipe_id")
    edges = pd.DataFrame([(u, v, k) for u, v, k in G.edges(keys=True)], columns=["up", "down", "pipe"])
    edges["length"] = P.loc[edges["pipe"], "length"].to_numpy()
    edges["force_main"] = (P.loc[edges["pipe"], "structure_type"] == "force_main").to_numpy()

    # Population at upstream nodes.
    alloc = allocate(net)
    population = pd.Series(alloc.within(sub)).sort_index()
    # A pipe serving two blocks may have a different imputed count in each: take the mean.
    pdc = alloc.pipes.groupby(level=0)["weight"].mean()
    connections = pdc.reindex(edges["pipe"]).sum()
    log(f"population: {population.sum():,.0f} ({(population > 0).sum()} nodes), "
        f"connections {connections:,.0f}; city {alloc.pipes['population'].sum():,.0f}; "
        f"blocks: {(alloc.polygons['pipes'] > 0).sum()} served by pipes within "
        f"{PARAMS['loading']['block_pipe_distance_m']} m; {len(alloc.nearest)} residential ones with none "
        f"given their nearest pipe ({alloc.polygons.loc[alloc.nearest.index, 'population'].sum():,.0f} people, "
        f"up to {alloc.nearest.max():,.0f} m); {len(alloc.no_pipes)} others with people and none "
        f"({alloc.polygons.loc[alloc.no_pipes, 'population'].sum():,.0f} people, not allocated); "
        f"{len(alloc.fallback)} given the one-connection fallback")

    # Infiltration by gravity-pipe length; the City design allowance over the footprint for comparison.
    grav = edges[~edges["force_main"]]
    fp, d = footprint(P.loc[grav["pipe"]])
    area_ha = fp.area / 1e4
    infiltration = (grav.groupby("up")["length"].sum() / grav["length"].sum()) * q_inf
    log(f"footprint {area_ha:,.0f} ha (d = {d:.0f} m); infiltration {q_inf:,.1f} L/s "
        f"({q_inf * 0.0864:,.1f} x 10^3 m3/d), {q_inf / area_ha:.4f} L/s/ha; City design allowance "
        f"{PARAMS['loading']['infiltration_L_s_ha'] * area_ha:,.1f} L/s")

    # Non-residential flow by zoning polygon, by gravity-pipe length within each polygon.
    nonres, polys = nonresidential_loading(grav, gpd.GeoDataFrame(P.loc[grav["pipe"].unique()], crs=P.crs), fp, q_nonres)
    for use in NONRES_USES:
        sel = polys["GeneralizedLandUse"] == use
        log(f"non-residential {use.lower()}: {sel.sum()} zoning polygons, {polys.loc[sel, 'area_ha'].sum():,.0f} ha "
            f"in the footprint, {nonres[use].sum():,.1f} L/s at {(nonres[use] > 0).sum()} nodes")
    log(f"non-residential total {nonres.to_numpy().sum():,.1f} L/s ({nonres.to_numpy().sum() * 0.0864:,.1f} x 10^3 m3/d)")

    per_capita = PARAMS["loading"]["litres_per_person_day"]
    dwf = dwf_from_population(population[population > 0].to_dict(), per_capita=per_capita, unit="L/d")
    log(f"sanitary {sum(dwf.values()):,.1f} L/s ({sum(dwf.values()) * 0.0864:,.1f} x 10^3 m3/d) at {per_capita} L/cap/d")

    stations = {}
    for n in G:
        if net.nodes.loc[n, "node_type"] != "pump_station" or n in NOT_PUMPED:
            continue
        if not any(P.loc[k, "structure_type"] == "force_main" for _, _, k in G.out_edges(n, keys=True)):
            log(f"pump station {n} ({net.nodes.loc[n, 'name']}) has no force main: junction")
            continue
        stations[n] = PumpStation(pump=dict(curve="*"))
    for n, why in EXTRA_STATIONS.items():
        stations[n] = PumpStation(pump=dict(curve="*"))
        log(f"ideal pump at {n}: {why}")
    log(f"ideal pumps at {len(stations)} stations: "
        + ", ".join(f"{n} ({net.nodes.loc[n, 'name']})" for n in sorted(stations)))

    # A station's wet well can't sit above the pipes arriving at it. Where an arriving pipe has no
    # downstream invert, the writer uses the station's invert, which then comes from the force
    # main alone (Medway: 3.66 m above the trunk). Extrapolate such pipes at the headwater slope.
    slope = PARAMS["network"]["gap_fills"]["headwater_slope"]
    height_correction = {}
    for n in stations:
        ends = [P.loc[k, "ds_invert"] if pd.notna(P.loc[k, "ds_invert"]) else P.loc[k, "us_invert"] - slope * P.loc[k, "length"]
                for _, _, k in G.in_edges(n, keys=True)]
        ends = [e for e in ends if pd.notna(e)]
        own = [P.loc[k, "us_invert"] for _, _, k in G.out_edges(n, keys=True)] + [net.nodes.loc[n, "invert"]]
        current = np.nanmin([x for x in own if pd.notna(x)]) if any(pd.notna(x) for x in own) else np.nan
        if ends and (np.isnan(current) or min(ends) < current):
            height_correction[n] = float(min(ends))
            log(f"station {n}: invert {current:.3f} -> {min(ends):.3f} (lowest arriving pipe)")

    # Junctions with no usable rim (none recorded, or rim <= invert) would get SWMM's default
    # depth, the crown of their highest pipe, and overflow as soon as a neighbouring trunk runs
    # above it. Give them the median recorded maintenance hole depth instead.
    nodes = net.nodes.loc[list(G)]
    depth = nodes["rim_elevation"] - nodes["invert"]
    default_depth = float(depth[depth > 0].median())
    log(f"junctions with no usable rim: {int((~(depth > 0)).sum())}, given the median recorded depth {default_depth:.2f} m")

    fills = dict(
        shape_codes={"": "CIRCULAR", "S": "CIRCULAR"},
        size_fill=PARAMS["network"]["gap_fills"]["size_fill"],
        invert_fill=PARAMS["network"]["gap_fills"]["invert_fill"],
        headwater_slope=PARAMS["network"]["gap_fills"]["headwater_slope"],
        force_main_discharge=SCHEMA.design["force_main_discharge"],
    )
    path = out / "greenway.inp"
    model = sub.to_inp(
        path,
        outfalls={OUTLET: "FREE"},
        template_path=ROOT / "config" / "greenway_template.inp",
        pump_stations=stations,
        force_main_roughness=SCHEMA.design["force_main_roughness"],
        manning_n=PARAMS["network"]["manning_n"],
        height_correction=height_correction,
        max_depth=default_depth,
        dwf=dwf,
        patterns={"diurnal": PARAMS["loading"]["diurnal_pattern"]},
        dwf_patterns="diurnal",
        **fills,
    )
    model.data_gaps.to_csv(out / "data_gaps.csv", index=False)
    filled = model.data_gaps["filled_from"].notna().sum()
    log(f"data gaps: {len(model.data_gaps)} ({filled} filled); see data_gaps.csv")

    text = path.read_text()
    # [INFLOWS]: infiltration as the constant baseline, non-residential flow as a time series of unit-mean
    # hourly multipliers scaled by the node's mean flow. One series per land use; a node where land uses
    # mix gets its own flow-weighted series.
    n_days = PARAMS["hydraulics"]["n_days"]
    patterns = {u: np.asarray(PARAMS["loading"]["nonresidential"]["patterns"][u], dtype=float) for u in NONRES_USES}
    for u, x in patterns.items():
        if len(x) != 24 or abs(x.mean() - 1.0) > 1e-3:
            raise ValueError(f"non-residential pattern {u}: 24 values with unit mean required")
    series = {f"NR_{u}": patterns[u] for u in NONRES_USES}
    rows, mixed = [], 0
    for n in sorted(set(infiltration.index[infiltration > 0]) | set(nonres.index[nonres.sum(axis=1) > 0])):
        base = float(infiltration.get(n, 0.0))
        q = nonres.loc[n] if n in nonres.index else pd.Series(0.0, index=list(NONRES_USES))
        total = float(q.sum())
        if total > 0:
            uses = q[q > 0]
            if len(uses) == 1:
                ts = f"NR_{uses.index[0]}"
            else:
                ts = f"NR_{n}"
                series[ts] = sum(uses[u] * patterns[u] for u in uses.index) / total
                mixed += 1
            rows.append(f'{n:<16} FLOW             {ts:<16} FLOW     1.0      {total:.6f} {base:.6f}\n')
        else:
            rows.append(f'{n:<16} FLOW             ""               FLOW     1.0      1.0      {base:.6f}\n')
    text = _insert_rows(text, "INFLOWS", "".join(rows))
    text = _insert_rows(text, "TIMESERIES", "".join(_hourly_timeseries(k, v, n_days) for k, v in series.items()))
    log(f"[INFLOWS] rows {len(rows)}; non-residential time series {len(series)} ({mixed} nodes with mixed land use)")
    text = _single_inlet_outfall(text, OUTLET)
    path.write_text(text)
    log(f"{OUTLET} written as a junction draining to the free outfall {OUTLET}{OUTFALL_SUFFIX} "
        f"through a {DUMMY_LENGTH} m dummy conduit (DYNWAVE allows one inlet link per outfall)")

    loading = pd.DataFrame({"population": population, "sanitary_L_s": pd.Series(dwf),
                            "infiltration_L_s": infiltration,
                            **{f"{u.lower()}_L_s": nonres[u] for u in NONRES_USES}}).fillna(0.0).rename_axis("node")
    loading.to_csv(out / "node_loading.csv", float_format="%.6f")
    lines.append("\n--- swmmbuilder log ---\n" + stream.getvalue())
    # Paths relative to the repository, so the log carries no local directory names.
    (out / "build_log.txt").write_text("\n".join(lines).replace(str(ROOT) + "/", ""))


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--infiltration", type=float, default=None, help="total infiltration, L/s")
    ap.add_argument("--nonresidential", type=float, default=None, help="total non-residential flow, L/s")
    a = ap.parse_args()
    main(a.out, a.infiltration, a.nonresidential)
