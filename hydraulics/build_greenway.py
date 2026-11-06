"""Build the SWMM model of the full Greenway (WT6011) catchment with swmmbuilder.

Method (parameters in config/params.yaml):
- Network: City export, Built SAN pipes, overflow pipes dropped, node layers read, and nodes within
  0.5 m merged unless their inverts differ by > 1 m. Before the merge, node IDs reused for structures more than
  `network.split_tolerance_m` apart are split into one node per structure (FH207a, FH207b, ...), each listed in
  `reused_ids.csv`. Pipe 144019's node IDs are swapped to match its drawing and inverts. GIS gaps filled by swmmbuilder's rules
  (every fill flagged in `data_gaps.csv`).
- Rims: the catchment's recorded rims are compared with the lidar ground (NRCan HRDEM 1 m, read by
  `hydraulics/elevation_fetch.py`) by swmmbuilder's `estimate_rims`, offset by the median recorded rim - ground. Missing
  rims, and rims recorded farther than `network.rims` allows above or below the ground, take the ground plus the
  offset; every one is flagged in `data_gaps.csv`.
- Loop fixes, provisional pending confirmation from the City: Dingman Creek P.S.
  passes flow by gravity (force main 112216 dropped); the 2020 Dingman Dr force main 299074
  dropped; the two self-loop pipes dropped. Pond Mills keeps its force main to PM171.
- The two Ridout St N pipes still marked Proposed in the GIS are taken as built (the Ridout St
  work is assumed complete, pending confirmation from the City).
- Pump stations: an ideal pump at each station with a force main; force mains kept as conduits
  with London's Hazen-Williams C by diameter. Stations fed from outside the data get no inflow.
- Population: swmmbuilder's `allocate_population` over every Built SAN gravity pipe in the city
  (force mains take no connections). The 2021 Census dissemination blocks of the City of London
  come from swmmbuilder's `census_polygons` (CensusMapper), read from the cache that
  `scenarios/census_fetch.py blocks` writes; the blocks kept are those within
  `loading.block_nearest_max_m` of the gravity pipes, since no farther block can be allocated.
  Each block's people are shared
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
- Non-residential flow (swmmbuilder's `allocate_land_use` and `pattern_inflows`): every gravity pipe goes to
  the City zoning polygon containing its midpoint.
  Each commercial, institutional, or industrial polygon gets its area within the network footprint
  times the City's design allowance for its land use (relative weights only), shared over its
  pipes by length and lumped at their upstream nodes. A polygon with no pipe midpoint in it, most
  likely a site on private sewers that the data do not show, sends its flow to its nearest gravity
  pipe. The total is scaled to
  `loading.nonresidential.total_L_s`. Each land use has an hourly pattern, written as a repeating
  [TIMESERIES] (one per land use, or one per node where land uses mix) and applied as the
  time-series part of the node's [INFLOWS] row. No biomarker.
- Infiltration (swmmbuilder's `distribute_flow`): `loading.infiltration_L_s`, steady, shared over the
  gravity pipes by length and lumped at their upstream nodes, written as the baseline of the node's
  [INFLOWS] row (a node can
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
import yaml

from swmmbuilder import (
    LONDON_ON,
    Network,
    PopulationAllocation,
    PumpStation,
    allocate_land_use,
    allocate_population,
    distribute_flow,
    dwf_from_population,
    pattern_inflows,
    strip_leading_zeros,
)
from swmmbuilder.census import CensusMapper, census_polygons
from swmmbuilder.maps import footprint_distance, network_footprint

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "hydraulics" / "greenway"
PARAMS = yaml.safe_load(open(ROOT / "config" / "params.yaml"))
OUTLET = PARAMS["hydraulics"]["outlet"]
# 2021 Census dissemination blocks of the City of London (census subdivision 3539036), from
# CensusMapper through swmmbuilder.census; written by `python scenarios/census_fetch.py blocks`.
BLOCK_REGIONS = {"CSD": ["3539036"]}
BLOCKS_CACHE = DATA / "census" / "blocks_2021_london.gpkg"
# London's schema (NAD83(CSRS) / MTM zone 10, EPSG:2958), with pipe and drop-structure inverts outside the
# plausible elevation range treated as missing: data errors such as 25089.0 for 250.89, or drop heights in the
# invert column.
SCHEMA = dataclasses.replace(LONDON_ON, invert_range=LONDON_ON.rim_range)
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
EXTRA_STATIONS = {
    "SH93": "force main 135454 climbs 20 m (232.2 -> 252.6 m) from SH93; no station in the layer",
    "OS6007": "force main 126757 climbs 2.6 m (234.2 -> 236.8 m) from OS6007 to OS950; no station in the "
              "layer, taken as a lift station (data issue D27)",
}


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
    net = Network(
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
    lo, hi = SCHEMA.invert_range
    for row in net.invert_report.itertuples():
        log(f"pipe {row.pipe_id}: {row.source_column} {row.value} outside {lo:g}-{hi:g} m, treated as missing")
    return net


def census_blocks(net: Network, refresh: bool = False, api_key: str | None = None) -> gpd.GeoDataFrame:
    """The 2021 dissemination blocks of London within `loading.block_nearest_max_m` of the gravity
    pipes of `net`, from swmmbuilder's `census_polygons`: indexed by block ID, with `population` and
    `parent` (the block's DA). Read from BLOCKS_CACHE; `refresh` fetches them again from CensusMapper
    (with `api_key`) and rewrites it."""
    if not refresh and not BLOCKS_CACHE.exists():
        raise FileNotFoundError(f"{BLOCKS_CACHE} is missing: run python scenarios/census_fetch.py blocks")
    return census_polygons(net, "DB", CensusMapper(api_key=api_key, regions=BLOCK_REGIONS), cache=BLOCKS_CACHE,
                           refresh=refresh, margin=PARAMS["loading"]["block_nearest_max_m"], crs=SCHEMA.crs)


def blocks(net: Network) -> gpd.GeoDataFrame:
    """The 2021 dissemination blocks of `census_blocks`, with `residential`: True where most of the
    block's area is zoned residential (the City's GeneralizedLandUse)."""
    db = census_blocks(net)
    zoning = gpd.read_file(DATA / "Zoning_Areas.geojson").to_crs(db.crs)
    parts = gpd.overlay(db[["geometry"]].reset_index(), zoning[["GeneralizedLandUse", "geometry"]],
                        how="intersection", keep_geom_type=True)
    area = parts.assign(a=parts.area).pivot_table(index="id", columns="GeneralizedLandUse", values="a", aggfunc="sum")
    db["residential"] = (area.idxmax(axis=1) == "RESIDENTIAL").reindex(db.index, fill_value=False)
    return db


def allocate(net: Network, db: gpd.GeoDataFrame | None = None) -> PopulationAllocation:
    """The 2021 block population on the Built SAN pipes of the city and at their upstream nodes (see
    module docstring). The data are read here; the allocation is swmmbuilder's."""
    return allocate_population(net, blocks(net) if db is None else db, population="population",
                               max_distance=PARAMS["loading"]["block_pipe_distance_m"], sewered="residential",
                               max_nearest_distance=PARAMS["loading"]["block_nearest_max_m"],
                               weight="PDC_Count", max_weight=MAX_PLAUSIBLE_PDC)


def pipe_population(net: Network) -> gpd.GeoDataFrame:
    """The allocation of `allocate` for the scenario scripts: one row per pipe and block it serves,
    indexed by pipe_id, with length, db (block), da (the block's DA), pdc (connections, imputed for
    that block), pdc_imputed, population, and the pipe's midpoint as geometry. A pipe's people are
    the sum of its rows."""
    db = blocks(net)
    pipes = allocate(net, db).pipes.rename(columns={"weight": "pdc", "weight_imputed": "pdc_imputed", "polygon": "db"})
    pipes["da"] = pipes["db"].map(db["parent"].astype(str))
    mid = net.full_data.set_index("pipe_id").geometry.interpolate(0.5, normalized=True)
    cols = ["length", "db", "da", "pdc", "pdc_imputed", "population"]
    return gpd.GeoDataFrame(pipes[cols], geometry=mid.reindex(pipes.index).to_numpy(), crs=mid.crs)


NONRES_USES = ("COMMERCIAL", "INSTITUTIONAL", "INDUSTRIAL")


def lidar_rims(net: Network, sub, log):
    """The catchment's rims from the lidar ground (`network.rims` of params.yaml), for the `rims`
    option of to_inp: missing rims, and recorded ones too far from the ground, replaced."""
    p = PARAMS["network"]["rims"]
    dem = ROOT / p["dem"]
    if not dem.exists():
        raise FileNotFoundError(f"{dem} is missing: run python hydraulics/elevation_fetch.py")
    est = net.estimate_rims(dem, offset=p["offset"], nodes=list(sub.nodes), flag=p["flag_m"],
                            replace_above=p["replace_above_m"], replace_below=p["replace_below_m"])
    v, r = est.validation, est.replaced
    log(f"rims from the lidar ground: {int(v['count'])} recorded compared, median recorded - ground "
        f"{v['median']:+.3f} m, IQR {v['iqr']:.3f} m, 5-95% {v['p05']:+.3f} to {v['p95']:+.3f} m; "
        f"{len(est.estimated)} missing filled; {len(est.implausible)} more than {p['flag_m']:g} m off flagged, "
        f"{len(r)} replaced ({(r['deviation'] > 0).sum()} above the ground, {(r['deviation'] < 0).sum()} below)")
    return est.rims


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

    rims = lidar_rims(net, sub, log)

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
    # Network footprint of the gravity pipes (swmmbuilder): within d of a pipe, gaps narrower than ~d
    # filled in, d twice the median pipe length capped at 5 % of the extent.
    d = footprint_distance(sub, pipes="gravity")
    fp = network_footprint(sub, d, pipes="gravity")
    area_ha = fp.area / 1e4
    infiltration = pd.Series(distribute_flow(sub, total=q_inf), dtype=float)
    log(f"footprint {area_ha:,.0f} ha (d = {d:.0f} m); infiltration {q_inf:,.1f} L/s "
        f"({q_inf * 0.0864:,.1f} x 10^3 m3/d), {q_inf / area_ha:.4f} L/s/ha; City design allowance "
        f"{PARAMS['loading']['infiltration_L_s_ha'] * area_ha:,.1f} L/s")

    # Non-residential flow by zoning polygon, by gravity-pipe length within each polygon.
    cfg = PARAMS["loading"]["nonresidential"]
    zones = gpd.read_file(ROOT / cfg["zoning"]).reset_index(drop=True)
    land = allocate_land_use(sub, zones, land_use="GeneralizedLandUse", rates=cfg["weights_L_ha_day"],
                             total=q_nonres, area_within=fp, to_nearest=True)
    nonres = land.nodes.reindex(columns=list(NONRES_USES), fill_value=0.0)
    polys = land.polygons[land.polygons["pipes"] > 0]
    log(f"non-residential zones with no pipe of their own given their nearest pipe: {len(land.nearest)} "
        f"(median {land.nearest.median():.0f} m, max {land.nearest.max():.0f} m away)")
    for use in NONRES_USES:
        sel = polys["land_use"] == use
        log(f"non-residential {use.lower()}: {sel.sum()} zoning polygons, {polys.loc[sel, 'area_ha'].sum():,.0f} ha "
            f"in the footprint, {nonres[use].sum():,.1f} L/s at {(nonres[use] > 0).sum()} nodes")
    log(f"non-residential total {nonres.to_numpy().sum():,.1f} L/s ({nonres.to_numpy().sum() * 0.0864:,.1f} x 10^3 m3/d)")

    per_capita = PARAMS["loading"]["litres_per_person_day"]
    dwf = dwf_from_population(population[population > 0].to_dict(), per_capita=per_capita, unit="L/d")
    log(f"sanitary {sum(dwf.values()):,.1f} L/s ({sum(dwf.values()) * 0.0864:,.1f} x 10^3 m3/d) at {per_capita} L/cap/d")

    # Stations with a force main get an ideal pump; swmmbuilder finds them, and the force mains that
    # climb from a node missing from the station layer.
    found = sub.find_pump_stations()
    for n in found.no_force_main:
        if n not in NOT_PUMPED:
            log(f"pump station {n} ({net.nodes.loc[n, 'name']}) has no force main: junction")
    stations = {n: PumpStation(pump=dict(curve="*")) for n in found.stations if n not in NOT_PUMPED}
    for row in found.unlisted.itertuples():
        handled = "ideal pump added (EXTRA_STATIONS)" if row.node in EXTRA_STATIONS else "NOT HANDLED"
        log(f"force main {', '.join(map(str, row.pipes))} climbs {row.rise:.1f} m from {row.node}, "
            f"not in the station layer: {handled}")
    for n, why in EXTRA_STATIONS.items():
        stations[n] = PumpStation(pump=dict(curve="*"))
        log(f"ideal pump at {n}: {why}")
    log(f"ideal pumps at {len(stations)} stations: "
        + ", ".join(f"{n} ({net.nodes.loc[n, 'name']})" for n in sorted(stations)))

    fills = dict(
        shape_codes={"": "CIRCULAR", "S": "CIRCULAR"},
        size_fill=PARAMS["network"]["gap_fills"]["size_fill"],
        invert_fill=PARAMS["network"]["gap_fills"]["invert_fill"],
        headwater_slope=PARAMS["network"]["gap_fills"]["headwater_slope"],
        force_main_discharge=SCHEMA.design["force_main_discharge"],
    )
    # [INFLOWS]: infiltration as the constant baseline, non-residential flow as a time series of unit-mean
    # hourly multipliers scaled by the node's mean flow. One series per land use; a node where land uses
    # mix gets its own flow-weighted series.
    n_days = PARAMS["hydraulics"]["n_days"]
    patterns = {u: np.asarray(PARAMS["loading"]["nonresidential"]["patterns"][u], dtype=float) for u in NONRES_USES}
    for u, x in patterns.items():
        if len(x) != 24 or abs(x.mean() - 1.0) > 1e-3:
            raise ValueError(f"non-residential pattern {u}: 24 values with unit mean required")
    inflows, series = pattern_inflows(nonres, patterns, n_days, prefix="NR_",
                                      baseline=infiltration[infiltration > 0].to_dict())
    mixed = len(series) - len(NONRES_USES)
    log(f"[INFLOWS] rows {len(inflows)}; non-residential time series {len(series)} ({mixed} nodes with mixed land use)")

    path = out / "greenway.inp"
    model = sub.to_inp(
        path,
        outfalls={OUTLET: "FREE"},
        template_path=ROOT / "config" / "greenway_template.inp",
        pump_stations=stations,
        force_main_roughness=SCHEMA.design["force_main_roughness"],
        manning_n=PARAMS["network"]["manning_n"],
        station_invert="lowest_inlet",
        max_depth="median",
        dwf=dwf,
        patterns={"diurnal": PARAMS["loading"]["diurnal_pattern"]},
        dwf_patterns="diurnal",
        inflows=inflows,
        timeseries=series,
        outfall_link=True,
        rims=rims,
        **fills,
    )
    model.data_gaps.to_csv(out / "data_gaps.csv", index=False)
    # Junctions with no usable rim (none recorded, or rim <= invert) would get SWMM's default
    # depth, the crown of their highest pipe, and overflow as soon as a neighbouring trunk runs
    # above it. They take the median depth (rim - invert) of the junctions that have one.
    # A station's wet well can't sit above the pipes arriving at it. Where an arriving pipe has no
    # downstream invert, the station's invert would come from the force main alone (Medway: 3.66 m
    # above the trunk); swmmbuilder's station_invert rule extrapolates such pipes at the headwater slope.
    derived = model.derived_report()
    for row in derived[derived["element"] == "station"].itertuples():
        log(f"station {row.id}: invert -> {row.value:.3f} (lowest arriving pipe; {row.basis})")
    no_rim = derived.query("element == 'junction' and attribute == 'max_depth'")
    depth = f"{no_rim['value'].iloc[0]:.2f}" if len(no_rim) else "nan"
    log(f"junctions with no usable rim: {len(no_rim)}, given the median recorded depth {depth} m")
    filled = model.data_gaps["filled_from"].notna().sum()
    log(f"data gaps: {len(model.data_gaps)} ({filled} filled); see data_gaps.csv")

    log(f"{OUTLET} written as a junction draining to the free outfall {OUTLET}_OUT through the dummy conduit "
        f"{OUTLET}_DUMMY (swmmbuilder's outfall_link; DYNWAVE allows one link per outfall)")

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
