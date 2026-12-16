"""The Greenway data: London's network with this study's corrections, and the 2021 census blocks.

A module, not run on its own. Shared by hydraulics/build_greenway.py (the SWMM model) and the scenario
and figure scripts, so that every script reads the same network and the same population allocation.
Reads the City of London open-data layers in data/ (Sewer_Pipes, Sewer_Manholes_SAN, Pumping_Stations,
Sewer_Outfalls, Sewer_Other_Nodes, and Zoning_Areas, all .geojson; see data/README.md), the census
blocks data/census/blocks_2021_london.gpkg, and config/params.yaml; writes nothing. Loading the network
takes about a minute. The corrections to the City's open data are listed here with their reasons; each
is tracked by its number in data/london_data_issues.csv. Facts that come from the City and not from the
open data are cited there as London (2026), personal communication.
"""

import dataclasses
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import yaml
from shapely.geometry import LineString, Point
from shapely.ops import linemerge, substring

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
# Node IDs whose points lie within SNAP_TOLERANCE_M are merged unless their recorded inverts differ by more than
# MAX_INVERT_DIFFERENCE_M (pipes crossing rather than joining).
SNAP_TOLERANCE_M = 0.5
MAX_INVERT_DIFFERENCE_M = 1.0

# Pipes removed from the City's data, by OBJECTID. Dingman Creek P.S. (WO6001) pumps by the 750 mm force main
# 299074 on Dingman Dr; the 600 mm force main 112216 is abandoned, and the 1,200 mm outlet 141130 to WO864 is a
# gravity bypass (data issues D12 and D13).
DROPPED_PIPES = {
    112216: "Dingman Creek P.S. 600 mm force main to WO893 (2005): abandoned, replaced by the 750 mm force main "
            "299074 (data issue D12)",
    141130: "Dingman Creek P.S. 1,200 mm gravity outlet to WO864 (2011): a bypass; the station pumps by the 750 mm "
            "force main 299074 (data issue D13)",
    142943: "69 Waterloo St station force main to DS1758 (150 mm): a small station serving one house, too small "
            "to model, and with no inflow in the data (data issue D20)",
    144575: "self-loop CV364 -> CV364 (0.1 m)",
    144194: "self-loop WT2265 -> WT2265 (0.3 m)",
    279038: "self-loop DN897 -> DN897 (0.2 m): a stub inside maintenance hole DN897 on Fullarton St (2016) bridging "
            "its point and the drawn start of its outlet 279040; flow arrives by 279041 and leaves by 279040 without "
            "it (data issue D15)",
}
# Pipes the GIS still marks Proposed that are in service (data issue D08), by OBJECTID. Without them about 590
# maintenance holes upstream of DS1893, including the Victoria Hospital area, do not reach the plant.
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
# Pipe ends recorded under the wrong node ID, by OBJECTID: ({end: node ID it is drawn at or joins}, why), the end
# being from_node (upstream) or to_node (downstream).
# The downtown flow reaches OS1048, where the 1,200 mm Horton St trunk (OS1048 -> OS1501 -> OS7014 -> OS1051 ->
# OS1052 -> OS1437) begins. Its second pipe is recorded from OS1050, 104 m away, and its last ends at OS1437, at
# the point where the 1,200 mm OS2272 trunk into the plant starts from OS7035; with neither joined, the downtown
# flow takes 450 and 300 mm pipes to OS1079 and floods there. Both ends are taken to be at the structures they are
# drawn at (data issue D24, provisional).
# The 750 mm force main 299074 (2020) is the Dingman Creek P.S. force main (data issue D13), but
# its ends are recorded as WT7026 -> WT7025, on the Wonderland Rd main. It is drawn along Dingman Dr over the
# route of the abandoned 1968 Dingman force main 128207, from a point about 110 m along that main from the
# station, to the start of 299075 (WO7026 -> WT2366), which carries it on to the Wharncliffe Rd trunk. It is
# taken to run from the station to WO7026 (data issue D13).
RELABELLED_ENDS = {
    131564: ({"from_node": "OS1501"}, "Horton St 1,200 mm trunk, recorded from OS1050 but drawn from maintenance hole "
                                      "OS1501, 104 m from OS1050, where the 1,200 mm pipe 136667 from OS1048 ends at "
                                      "the same invert, 235.337 m"),
    128103: ({"to_node": "OS7035"}, "Horton St 1,200 mm trunk, recorded to OS1437 but drawn to the point where the "
                                    "1,200 mm OS2272 trunk into the plant starts from OS7035"),
    299074: ({"from_node": "WO6001", "to_node": "WO7026"},
             "Dingman Creek P.S. 750 mm force main on Dingman Dr (2020), recorded as WT7026 -> WT7025 on the "
             "Wonderland Rd main; drawn over the route of the abandoned 1968 Dingman main from the station to WO7026, "
             "the start of 299075 to WT2366 (data issue D13)"),
}
# Pipe inverts the GIS lacks or has wrong, given by the City (data issues D04 and D05), by OBJECTID:
# ({invert end: m}, why). The 1,200 mm trunk from OS7035 to the plant has no inverts recorded;
# the City gives those of maintenance holes OS2270, OS2271, and OS2272, which replace the length-interpolated fills.
# The last pipe into the plant keeps the trunk's slope and drops into the wet well at its end.
CITY_INVERTS = {
    283435: ({"ds_invert": 233.945}, "1,200 mm trunk OS7035 -> OS2270; OS2270 invert from the City (data issue D04)"),
    128725: ({"us_invert": 233.945, "ds_invert": 233.582},
             "1,200 mm trunk OS2270 -> OS2271; inverts from the City (data issue D04)"),
    283434: ({"us_invert": 233.582, "ds_invert": 233.116},
             "1,200 mm trunk OS2271 -> OS2272; inverts from the City (data issue D04)"),
    283433: ({"us_invert": 233.116, "ds_invert": 232.683},
             "1,200 mm trunk OS2272 -> WT6011; OS2272 invert from the City (data issue D04); the downstream end "
             "continues the trunk's slope from OS2270 to OS2272 (0.0012), arriving 8.3 m above the low-level wet well WT6011 "
             "and dropping into it, as the south (Westminster) inlet pipe 131179 does (recorded at 232.937 m)"),
    142170: ({"ds_invert": 250.89}, "900 mm Wonderland trunk SL178 -> SL179, recorded downstream invert 25,089.0 m; "
                                    "250.89 m from the City (data issue D05)"),
}
# Pipe sizes the GIS lacks, given by the City (data issue D06), by OBJECTID:
# (diameter in m, why). Without them each takes the size of the pipe downstream.
CITY_SIZES = {
    319968: (0.2, "WM1727 -> WM847, no size recorded; 200 mm from the City (data issue D06; size of the pipe "
                  "downstream: 250 mm)"),
    360080: (0.2, "private pipe OK913 -> OK7013, no size or shape recorded; 200 mm from the City (data issue D06; "
                  "size of the pipe downstream: 1,050 mm)"),
}
# The corrections above, applied by swmmbuilder when the network is read (Network.corrections_report).
CORRECTIONS = PipeCorrections(
    drop=DROPPED_PIPES,
    set={**{oid: {"status": "built", "reason": why} for oid, why in IN_SERVICE_PIPES.items()},
         **{oid: {**ends, "reason": why} for oid, (ends, why) in RELABELLED_ENDS.items()},
         **{oid: {**inverts, "reason": why} for oid, (inverts, why) in CITY_INVERTS.items()},
         **{oid: {"diameter": size, "reason": why} for oid, (size, why) in CITY_SIZES.items()}},
    swap_nodes=SWAPPED_IDS,
)
# Pipes drawn short of their upstream node, by OBJECTID: (pipe whose route they follow there, why). The pipe's line
# is extended back to its upstream node along the start of that pipe, and the length of the added stretch is added
# to its recorded length. Force main 299074 (Dingman Creek P.S., data issue D13) is drawn over the route of the
# abandoned 1968 Dingman main 128207, which starts at the station, from 142.6 m along it; drawn short, its start
# would be taken as a second structure with the station's ID (split_tolerance_m).
EXTENDED_PIPES = {
    299074: (128207, "Dingman Creek P.S. 750 mm force main, drawn from 142.6 m along the abandoned 1968 main 128207 "
                     "from the station; extended back to the station along 128207 (data issue D13)"),
}
# Links added to the City's data, by a synthetic OBJECTID: (upstream node, downstream node, diameter (mm), why).
# The data show two inlets: the low-level station WT6011 and WT1560, where the Berkshire Village P.S. force main
# 112045 (600 mm, 1,164 m, from WT7021) discharges to the main headworks (data issue D28). Both mix in the combined influent that the plant flow (TOTAL, the ODM wwFlow) and the monitoring
# composites measure, so WT1560 is joined to WT6011 and WT6011 stands for the combined influent. (WIB in the
# plant summaries meters the south inlet, the 1,350 mm sewer through WT2203, not this force main.) Neither WT1560
# nor the force main has a recorded invert, so the link runs from 0.025 m above WT6011's invert down to it (slope
# 0.001 over 25 m).
# The 790 mm downtown trunk on Ridout St (129376, 1897) is recorded from DN454 to DN457 but drawn to DN921, at
# almost the same invert, where the 1,050 mm trunk built in 2023 starts and runs down Ridout St and King St into
# the catchment; no pipe is recorded as arriving at DN921. DN457 is in none of the node layers, and the only
# other pipe recorded to it, the 250 mm pipe 115350 from DN456, is drawn to a point 12 m from DN921, where the
# build places DN457. DN457 is joined to DN921, which brings the downtown network (about 14,100 people) into the
# catchment (data issue D32, provisional).
ADDED_PIPES = {
    900001: ("WT1560", OUTLET, 1200, "joins WT1560, where the Berkshire Village P.S. force main 112045 from WT7021 "
                                     "discharges to the main headworks, to WT6011, so that WT6011 carries the "
                                     "combined influent"),
    900002: ("DN457", "DN921", 790, "joins DN457, the recorded end of the 790 mm downtown trunk on Ridout St and of "
                                    "the 250 mm pipe 115350, in no node layer, to DN921, where the 790 mm trunk is "
                                    "drawn and the 1,050 mm trunk built in 2023 starts "
                                    "(data issue D32)"),
}
# Cross-sections the City's data lack and the fill rules cannot supply, by OBJECTID: swmmbuilder's
# size_overrides, each flagged in data_gaps.csv. PLACEHOLDER: an assumed cross-section, standing in for a size
# the data do not record (data issue D30).
SIZE_OVERRIDES = {
    207149: ({"shape": "CIRCULAR", "diameter": 0.3}, "rectangular (REC) with no height or width, WT2359 -> 5C7016; "
                                                      "taken as 300 mm round, the size of 5C7016's other outlet 207151"),
}
# Medway P.S. (WM6002) can pump to Greenway (400 mm force main 139920) or to Adelaide (600 mm force main 138271)
# (City of London, report to the Planning and Environment Committee on Arva servicing, 18 March 2025). It sends
# its flow mainly to Greenway, up to about 350 to 400 L/s, and diverts the rest to Adelaide, so in
# dry weather all of its flow goes to Greenway: the catchment keeps the 400 mm main, and the
# 600 mm main, which leaves the catchment, is left out (data issue D29).
MEDWAY = ("WM6002", 139920, 138271)
# Stations not pumped (swmmbuilder's pump_stations_exclude).
NOT_PUMPED = {OUTLET: "outlet"}
# Lift stations missing from the City's station layer: a force main leaves the node and climbs, so the flow
# must be pumped (swmmbuilder's pump_stations_extra).
EXTRA_STATIONS = {
    "SH93": "Sunninghill P.S., 50 L/s (data issue D16): force main 135454 climbs "
            "20 m (232.2 -> 252.6 m) from SH93; no station in the layer",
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


def extend_pipes(pipes: gpd.GeoDataFrame, log) -> gpd.GeoDataFrame:
    """`pipes` with each pipe of EXTENDED_PIPES drawn back to its upstream node: its line is prefixed by the
    start of the pipe whose route it follows, up to the point of that pipe nearest the drawn start, and the length
    of that stretch (in the London projected coordinate system) is added to the pipe's recorded length."""
    pipes = pipes.copy()
    metric = pipes.geometry.to_crs(SCHEMA.crs)
    for oid, (route, why) in EXTENDED_PIPES.items():
        i = pipes.index[pipes["OBJECTID"] == oid][0]
        line, along = (metric[pipes.index[pipes["OBJECTID"] == o][0]] for o in (oid, route))
        line, along = (linemerge(g) if g.geom_type == "MultiLineString" else g for g in (line, along))
        start = Point(line.coords[0])
        stretch = substring(along, 0, along.project(start))
        joined = LineString(list(stretch.coords)[:-1] + list(line.coords))
        pipes.loc[i, "geometry"] = gpd.GeoSeries([joined], crs=SCHEMA.crs).to_crs(pipes.crs).iloc[0]
        pipes.loc[i, "Length"] = round(float(pipes.loc[i, "Length"]) + stretch.length, 1)
        log(f"pipe {oid}: drawn back {stretch.length:.1f} m along pipe {route} to its upstream end, length "
            f"{pipes.loc[i, 'Length']:g} m ({why})")
    return pipes


def load_network(log) -> Network:
    """London's Built SAN network with the links of ADDED_PIPES and the CORRECTIONS, each logged with its
    reason through `log`."""
    net = Network(
        add_pipes(extend_pipes(gpd.read_file(DATA / "Sewer_Pipes.geojson"), log), log),
        schema=SCHEMA,
        maintenance_holes=DATA / "Sewer_Manholes_SAN.geojson",
        pump_stations=DATA / "Pumping_Stations.geojson",
        outfalls=DATA / "Sewer_Outfalls.geojson",
        other_nodes=DATA / "Sewer_Other_Nodes.geojson",
        include_overflows=False,
        normalize_ids=strip_leading_zeros,
        snap_tolerance=SNAP_TOLERANCE_M,
        max_invert_difference=MAX_INVERT_DIFFERENCE_M,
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
