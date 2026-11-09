"""The Greenway data: London's network with this study's corrections, and the 2021 census blocks.

Shared by hydraulics/build_greenway.py (the SWMM model) and the scenario and figure scripts, so
that every script reads the same network and the same population allocation. The corrections to
the City's data are listed here with their reasons; each is tracked in data/london_data_issues.csv.
Parameters are in config/params.yaml.
"""

import dataclasses
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import yaml
from shapely.geometry import LineString, Point

from swmmbuilder import (
    LONDON_ON,
    Network,
    PipeCorrections,
    PopulationAllocation,
    allocate_population,
    dominant_category,
    strip_leading_zeros,
)
from swmmbuilder.census import CensusMapper, census_polygons

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
PARAMS = yaml.safe_load(open(ROOT / "config" / "params.yaml"))
OUTLET = PARAMS["hydraulics"]["outlet"]
NONRES_USES = ("COMMERCIAL", "INSTITUTIONAL", "INDUSTRIAL")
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
    299074: "Dingman P.S. force main on Dingman Dr (2020, no inverts; drawn from the station, but its ends recorded as "
            "WT7026 -> WT7025 on the Wonderland main, which makes a loop): station taken to send its flow by gravity "
            "to the Wonderland Rd P.S. instead, whose main reaches the same Wharncliffe Rd trunk (data issue D13)",
    144575: "self-loop CV364 -> CV364 (0.1 m)",
    144194: "self-loop WT2265 -> WT2265 (0.3 m)",
    279038: "self-loop DN897 -> DN897 (0.2 m): a stub inside maintenance hole DN897 on Fullarton St (2016) bridging "
            "its point and the drawn start of its outlet 279040; flow arrives by 279041 and leaves by 279040 without "
            "it (data issue D15)",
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
# Pipe ends recorded under the wrong node ID, by OBJECTID: (end, node ID it is drawn at, why), the end being
# from_node (upstream) or to_node (downstream). The downtown flow reaches OS1048, where the 1,200 mm Horton St
# trunk (OS1048 -> OS1501 -> OS7014 -> OS1051 -> OS1052 -> OS1437) begins. Its second pipe is recorded from
# OS1050, 104 m away, and its last ends at OS1437, at the point where the 1,200 mm OS2272 trunk into the plant
# starts from OS7035; with neither joined, the downtown flow takes 450 and 300 mm pipes to OS1079 and floods
# there. Both ends are taken to be at the structures they are drawn at (data issue D24). PROVISIONAL, asked of
# the City.
RELABELLED_ENDS = {
    131564: ("from_node", "OS1501", "Horton St 1,200 mm trunk, recorded from OS1050 but drawn from maintenance hole "
                                    "OS1501, 104 m from OS1050, where the 1,200 mm pipe 136667 from OS1048 ends at the "
                                    "same invert, 235.337 m"),
    128103: ("to_node", "OS7035", "Horton St 1,200 mm trunk, recorded to OS1437 but drawn to the point where the "
                                  "1,200 mm OS2272 trunk into the plant starts from OS7035"),
}
# The corrections above, applied by swmmbuilder when the network is read (Network.corrections_report).
CORRECTIONS = PipeCorrections(
    drop=DROPPED_PIPES,
    set={**{oid: {"status": "built", "reason": why} for oid, why in IN_SERVICE_PIPES.items()},
         **{oid: {end: node, "reason": why} for oid, (end, node, why) in RELABELLED_ENDS.items()}},
    swap_nodes=SWAPPED_IDS,
)
# Links added to the City's data, by a synthetic OBJECTID: (upstream node, downstream node, diameter (mm), why).
# The plant has two inlets: the low-level station WT6011 and WT1560, where force main 112045 (600 mm, 1,164 m,
# from WT7021) discharges; the plant summaries report this second inlet as WIB. Both mix in the combined
# influent that the plant flow (TOTAL, the ODM wwFlow) and the monitoring composites measure, so WT1560 is
# joined to WT6011 and WT6011 stands for the combined influent. Neither WT1560 nor the force main has a recorded
# invert, so the link runs from 0.025 m above WT6011's invert down to it (slope 0.001 over 25 m).
# The 790 mm downtown trunk on Ridout St (1897, DN454 -> DN457) ends at DN457, which is not in the
# maintenance-hole layer. DN921, 12 m away at almost the same invert, starts the 1,050 mm trunk built in 2023
# that runs down Ridout St and King St into the catchment; no pipe arrives at DN921. DN457 is taken to drain
# to DN921, which brings the downtown network (about 14,100 people) into the catchment (data issue D32).
# PROVISIONAL, asked of the City.
ADDED_PIPES = {
    900001: ("WT1560", OUTLET, 1200, "joins the plant's second inlet WT1560 (force main 112045 from WT7021; WIB in "
                                     "the plant summaries) to WT6011, so that WT6011 carries the combined influent"),
    900002: ("DN457", "DN921", 790, "joins the end of the 790 mm downtown trunk on Ridout St (DN457, not in the "
                                    "maintenance-hole layer) to DN921, the head of the 1,050 mm trunk built in 2023 "
                                    "(data issue D32)"),
}
# Cross-sections the City's data lack and the fill rules cannot supply, by OBJECTID: swmmbuilder's
# size_overrides, each flagged in data_gaps.csv. PLACEHOLDER pending the City's records.
SIZE_OVERRIDES = {
    207149: ({"shape": "CIRCULAR", "diameter": 0.3}, "rectangular (REC) with no height or width, WT2359 -> 5C7016; "
                                                      "taken as 300 mm round, the size of 5C7016's other outlet 207151"),
}
# Medway P.S. (WM6002) can pump to Greenway (400 mm force main 139920) or to Adelaide (600 mm force main 138271)
# (City of London, report to the Planning and Environment Committee on Arva servicing, 18 March 2025). Which it
# does in dry weather is not known, so all of its flow is taken to go to Greenway: the catchment keeps the 400 mm
# main, and the 600 mm main, which leaves the catchment, is left out (data issue D29). PROVISIONAL.
MEDWAY = ("WM6002", 139920, 138271)
# Stations not pumped (swmmbuilder's pump_stations_exclude).
NOT_PUMPED = {"WO6001": "gravity pass-through (see DROPPED_PIPES)", OUTLET: "outlet"}
# Lift stations missing from the City's station layer: a force main leaves the node and climbs, so the flow
# must be pumped (swmmbuilder's pump_stations_extra).
EXTRA_STATIONS = {
    "SH93": "force main 135454 climbs 20 m (232.2 -> 252.6 m) from SH93; no station in the layer",
    "OS6007": "force main 126757 climbs 2.6 m (234.2 -> 236.8 m) from OS6007 to OS950; no station in the "
              "layer, taken as a lift station (data issue D27)",
    "WT7021": "force main 112045 (600 mm, 1,164 m) leaves the chamber WT7021 for the plant's second inlet WT1560; "
              "no station in the layer",
}


def add_pipes(pipes: gpd.GeoDataFrame, log) -> gpd.GeoDataFrame:
    """`pipes` with the links of ADDED_PIPES, drawn straight between their nodes' points, as built gravity
    sanitary pipes with no connections at a slope of 0.001. A node's point is its maintenance hole or pumping
    station, or, for a node in neither layer, the end of a pipe that arrives at it or the start of one that
    leaves it. The link is anchored at the lowest invert of the pipes arriving at its downstream node, or, where
    none arrives there, at the lowest invert of the pipes arriving at its upstream node."""
    points = pd.concat([gpd.read_file(DATA / f).to_crs(pipes.crs).set_index("GIS_FeatureKey").geometry
                        for f in ("Sewer_Manholes_SAN.geojson", "Pumping_Stations.geojson")])

    def point(node):
        if node in points.index:
            p = points[node]
            return p.iloc[0] if isinstance(p, gpd.GeoSeries) else p
        arriving = pipes.loc[pipes["DownstreamID"] == node, "geometry"]
        if len(arriving):
            line = arriving.iloc[0]
            line = line.geoms[-1] if line.geom_type == "MultiLineString" else line
            return Point(line.coords[-1])
        line = pipes.loc[pipes["UpstreamID"] == node, "geometry"].iloc[0]
        line = line.geoms[0] if line.geom_type == "MultiLineString" else line
        return Point(line.coords[0])

    def lowest_arriving(node):
        return pipes.loc[pipes["DownstreamID"] == node, "DownstreamInvert"].replace(0, np.nan).min()

    rows = []
    for oid, (up, down, diameter, why) in ADDED_PIPES.items():
        a, b = point(up), point(down)
        row = dict.fromkeys(pipes.columns)
        ends = gpd.GeoSeries([a, b], crs=pipes.crs).to_crs(SCHEMA.crs)
        length = round(float(ends.iloc[0].distance(ends.iloc[1])), 1)
        down_inv = lowest_arriving(down)
        if np.isnan(down_inv):
            up_inv = lowest_arriving(up)
            down_inv = round(up_inv - 0.001 * length, 3)
        else:
            up_inv = round(down_inv + 0.001 * length, 3)
        row.update(OBJECTID=oid, FlowType="SAN", StructureType="SL", ConstructedStatus="Built", UpstreamID=up,
                   DownstreamID=down, Length=length, PipeShape="R", Diameter=float(diameter), Height=float(diameter),
                   Width=float(diameter), UpstreamInvert=up_inv, DownstreamInvert=down_inv,
                   DropStructureInvert=0.0, PDC_Count=0.0, geometry=LineString([a, b]))
        rows.append(row)
        log(f"added pipe {oid}: {up} -> {down}, {diameter} mm, {length:g} m, inverts {up_inv:.3f} -> "
            f"{down_inv:.3f} m: {why}")
    if not rows:
        return pipes
    return pd.concat([pipes, gpd.GeoDataFrame(rows, crs=pipes.crs)], ignore_index=True)


def load_network(log) -> Network:
    """London's Built SAN network with the links of ADDED_PIPES and the CORRECTIONS, each logged with its
    reason through `log`."""
    net = Network(
        add_pipes(gpd.read_file(DATA / "Sewer_Pipes.geojson"), log),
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
        corrections=CORRECTIONS,
    )
    for row in net.corrections_report.itertuples():
        if row.action == "drop":
            log(f"dropped pipe {row.pipe_id}: {row.reason}")
        elif row.action == "swap_nodes":
            log(f"pipe {row.pipe_id}: node IDs swapped ({row.reason})")
        elif row.column == "status":
            log(f"pipe {row.pipe_id} taken as built: {row.reason}")
        else:
            log(f"pipe {row.pipe_id}: {row.column} {row.old} -> {row.new} ({row.reason})")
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
    zoning = gpd.read_file(ROOT / PARAMS["loading"]["nonresidential"]["zoning"])
    db["residential"] = dominant_category(db, zoning, "GeneralizedLandUse")["category"].eq("RESIDENTIAL")
    return db


def allocate(net: Network, db: gpd.GeoDataFrame | None = None) -> PopulationAllocation:
    """The 2021 block population on the Built SAN pipes of the city and at their upstream nodes (see
    hydraulics/build_greenway.py). The data are read here; the allocation is swmmbuilder's."""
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
