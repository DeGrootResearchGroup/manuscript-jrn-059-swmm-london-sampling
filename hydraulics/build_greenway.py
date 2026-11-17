"""Build the SWMM model of the full Greenway (WT6011) catchment with swmmbuilder.

Method (parameters in config/params.yaml):
- Network: City export, Built SAN pipes, overflow pipes dropped, node layers read, and nodes within
  0.5 m merged unless their recorded inverts differ by > 1 m; a missing invert does not prevent a merge (each pair
  listed in `node_merges.csv`; data issue D01). Before the merge, node IDs reused for structures more than
  `network.split_tolerance_m` apart are split into one node per structure (FH207a, FH207b, ...), each listed in
  `reused_ids.csv`. Pipe 144019's node IDs are swapped to match its drawing and inverts. GIS gaps filled by swmmbuilder's rules
  (every fill flagged in `data_gaps.csv`).
- Rims: the catchment's recorded rims are compared with the lidar ground (NRCan HRDEM 1 m, read by
  `hydraulics/elevation_fetch.py`) by swmmbuilder's `estimate_rims`, offset by the median recorded rim - ground. Missing
  rims, and rims recorded farther than `network.rims` allows above or below the ground, take the ground plus the
  offset; every one is flagged in `data_gaps.csv`.
- Dingman Creek P.S. pumps by its 2020 force main 299074 along Dingman Dr to WT2366 on the Wharncliffe Rd trunk,
  its ends relabelled and its line drawn back to the station; the abandoned force main 112216 and the gravity
  bypass 141130 are dropped (data issues D12 and D13). The three self-loop pipes are dropped (D15). Pond Mills
  keeps its force main to PM171 (D14). The 69 Waterloo St station's force main is dropped (D20).
- The two Ridout St N pipes still marked Proposed in the GIS are taken as built, since they are in service (D08).
  The issue numbers (Dnn) are those of data/london_data_issues.csv.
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
- Residential sanitary flow: `loading.litres_per_person_day` of params.yaml (184 L per person per day) with the
  household diurnal pattern of params.yaml, written to [DWF]/[PATTERNS].
- Non-residential flow (swmmbuilder's `allocate_land_use` and `pattern_inflows`): every gravity pipe goes to
  the City zoning polygon containing its midpoint.
  Each commercial, institutional, or industrial polygon gets its area within the network footprint
  times the City's design allowance for its land use (relative weights only), shared over its
  pipes by length and lumped at their upstream nodes. A polygon with no pipe midpoint in it, most
  likely a site on private sewers that the data do not show, sends its flow to its nearest gravity
  pipe. The total is scaled to
  the calibrated non-residential total. Each land use has an hourly pattern, written as a repeating
  [TIMESERIES] (one per land use, or one per node where land uses mix) and applied as the
  time-series part of the node's [INFLOWS] row. No biomarker.
- Infiltration (swmmbuilder's `distribute_flow`): the calibrated infiltration total, steady, shared over the
  gravity pipes by length and lumped at their upstream nodes, written as the baseline of the node's
  [INFLOWS] row (a node can
  carry only one hourly [DWF] pattern, so neither can share the sanitary row). The two totals are
  set by hydraulics/calibrate_loading.py and read from hydraulics/greenway/calibration.json.

The corrections to the City's data, the census blocks, and the population allocation are in
hydraulics/greenway_data.py, shared with the scenario and figure scripts.

Reads: the City layers and census blocks that hydraulics/greenway_data.py reads, the lidar ground
data/elevation/greenway_dtm.tif, config/params.yaml, config/greenway_template.inp, and the calibrated totals in
hydraulics/greenway/calibration.json.

Outputs (hydraulics/greenway/, or the folder given by --out): greenway.inp, node_loading.csv, data_gaps.csv,
reused_ids.csv, node_merges.csv, boundary_pipes.csv, and build_log.txt.

Run: python hydraulics/build_greenway.py [--out DIR] [--infiltration L_S] [--nonresidential L_S]
(about 2 minutes). The model is then run by hydraulics/run_swmm.py.
"""

import argparse
import json
import sys
from pathlib import Path

import geopandas as gpd

from swmmbuilder import NodeLoading, Network, allocate_land_use, capture_log, distribute_flow
from swmmbuilder.maps import footprint_distance, network_footprint

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hydraulics.greenway_data import (  # noqa: E402
    EXTRA_STATIONS,
    MEDWAY,
    NONRES_USES,
    NOT_PUMPED,
    OUTLET,
    PARAMS,
    ROOT,
    SIZE_OVERRIDES,
    allocate,
    load_network,
)

OUT = ROOT / "hydraulics" / "greenway"
CALIBRATION = OUT / "calibration.json"  # written by hydraulics/calibrate_loading.py --save


def calibrated_totals() -> tuple[float, float]:
    """Infiltration and non-residential totals (L/s) of the saved calibration."""
    c = json.loads(CALIBRATION.read_text())
    return c["infiltration_L_s"], c["nonresidential_L_s"]


# The schema's design rules applied: the force-main discharge height, the Hazen-Williams C by diameter, and
# an ideal pump at each station (City of London Design Specifications & Requirements Manual).
DESIGN_RULES = ["force_main_discharge", "force_main_roughness", "default_pump"]
# Columns of node_loading.csv, from NodeLoading.table().
LOADING_COLUMNS = {"sanitary": "sanitary_L_s", "steady": "infiltration_L_s",
                   **{u: f"{u.lower()}_L_s" for u in NONRES_USES}}


def lidar_rims(net: Network, sub, log):
    """The catchment's rims from the lidar ground (`network.rims` of params.yaml), for the `rims`
    option of to_inp: missing rims, and recorded ones too far from the ground, replaced."""
    p = PARAMS["network"]["rims"]
    dem = ROOT / p["dem"]
    if not dem.exists():
        raise FileNotFoundError(f"{dem} is missing: run python hydraulics/elevation_fetch.py")
    est = net.estimate_rims(dem, offset=p["offset"], nodes=list(sub.nodes), flag=p["flag_m"],
                            replace_above=p["replace_above_m"], replace_below=p["replace_below_m"])
    s, r = est.summary(), est.replaced
    log(f"rims from the lidar ground: {s['compared']} recorded compared, median recorded - ground "
        f"{s['difference_median']:+.3f} m, IQR {s['difference_iqr']:.3f} m, 5-95% {s['difference_p05']:+.3f} to "
        f"{s['difference_p95']:+.3f} m; {s['estimated']} missing filled; {s['implausible']} more than "
        f"{p['flag_m']:g} m off flagged, {s['replaced']} replaced ({(r['deviation'] > 0).sum()} above the ground, "
        f"{(r['deviation'] < 0).sum()} below)")
    return est.rims


def log_topology(net: Network, sub, out: Path, log) -> None:
    """The catchment's topology, its merged and split node IDs, and the pipes leaving it: log lines, and
    reused_ids.csv, node_merges.csv, and boundary_pipes.csv."""
    report = sub.validate()
    t = report.summary()
    log(f"catchment {OUTLET}: {t['nodes']} nodes, {t['pipes']} pipes, {t['splits']} splits, {t['cycles']} cycles, "
        f"{t['force_mains']} force-main pipes")
    log(f"cycles: {report.cycles}")
    report.boundary.to_csv(out / "boundary_pipes.csv", index=False)
    log(f"pipes leaving the catchment: {t['boundary_outflows']} ({t['boundary_splits']} from nodes with area "
        f"upstream, whose flow the model sends down the nodes' other outlets); entering: {t['boundary_inflows']} "
        "(see boundary_pipes.csv)")

    nodes = set(sub.graph.nodes)
    snaps = net.snap_report.assign(
        in_catchment=lambda r: r["node_1"].map(net.resolve).isin(nodes) | r["node_2"].map(net.resolve).isin(nodes))
    snaps.to_csv(out / "node_merges.csv", index=False)
    unmerged = snaps[~snaps["snapped"] & snaps["in_catchment"]]
    log(f"node IDs within 0.5 m: {len(snaps)} pairs, {int(snaps['snapped'].sum())} merged; "
        f"{len(unmerged)} touching the catchment not merged (see node_merges.csv)")
    for row in unmerged.itertuples():
        log(f"  {row.node_1} / {row.node_2} ({row.distance:.2f} m, inverts {row.invert_1} / {row.invert_2}): "
            f"not merged, {row.reason}")

    splits = sub.split_report().rename(columns={"in_subnetwork": "in_catchment"})
    splits.to_csv(out / "reused_ids.csv", index=False)
    s = sub.split_summary()
    log(f"reused node IDs: {s['ids_split']} split into {s['nodes_made']} nodes "
        f"({s['ids_in_subnetwork']} IDs in the catchment)")
    for row in splits[splits.groupby("node_id")["in_catchment"].transform("any")].itertuples():
        merged = f", merged into {row.node}" if row.node != row.new_id else ""
        log(f"  {row.node_id} -> {row.new_id}: pipes {', '.join(map(str, row.pipes))}; {row.separation:,.0f} m from "
            f"the other structures; attributes from {'its pipes' if row.attributes == 'pipes' else row.layer}{merged}"
            f"{'' if row.in_catchment else '; not in the catchment'}")


def log_pump_stations(net: Network, found, log) -> None:
    """The stations of `found` (sub.find_pump_stations()) that are not pumped, and the lift stations added."""
    for n in found.no_force_main:
        if n not in NOT_PUMPED:
            log(f"pump station {n} ({net.nodes.loc[n, 'name']}) has no force main: junction")
    for row in found.unlisted.itertuples():
        handled = ("ideal pump added (EXTRA_STATIONS)" if row.node in EXTRA_STATIONS
                   else "not pumped (NOT_PUMPED)" if row.node in NOT_PUMPED else "NOT HANDLED")
        log(f"force main {', '.join(map(str, row.pipes))} climbs {row.rise:.1f} m from {row.node}, "
            f"not in the station layer: {handled}")
    for n, why in EXTRA_STATIONS.items():
        log(f"ideal pump at {n}: {why}")


def main(out: Path = OUT, infiltration_L_s: float | None = None, nonresidential_L_s: float | None = None) -> None:
    """Build into ``out``; the two totals default to the saved calibration (calibrate_loading.py overrides them)."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    L, N = PARAMS["loading"], PARAMS["network"]
    g_cal, n_cal = calibrated_totals() if infiltration_L_s is None or nonresidential_L_s is None else (None, None)
    q_inf = g_cal if infiltration_L_s is None else infiltration_L_s
    q_nonres = n_cal if nonresidential_L_s is None else nonresidential_L_s
    lines = []

    def log(msg):
        lines.append(msg)
        print(msg)

    with capture_log() as captured:
        net = load_network(log)
        sub = net.catchment(OUTLET)
        station, kept, left_out = MEDWAY
        log(f"Medway P.S. ({station}): all flow to Greenway by force main {kept}; force main {left_out} toward "
            "Adelaide left out (data issue D29)")
        log_topology(net, sub, out, log)
        rims = lidar_rims(net, sub, log)

        # Population at upstream nodes, allocated over the whole city and cut to the catchment.
        alloc = allocate(net)
        s = alloc.summary(sub)
        log(f"population: {s['total']:,.0f} ({s['nodes']} nodes), connections {s['weight']:,.0f}; "
            f"city {s['allocation_total']:,.0f}; blocks: {s['polygons_served']} served by pipes within "
            f"{L['block_pipe_distance_m']} m; {s['nearest']} residential ones with none given their nearest pipe "
            f"({s['nearest_population']:,.0f} people, up to {s['nearest_max_distance']:,.0f} m); {s['no_pipes']} "
            f"others with people and none ({s['no_pipes_population']:,.0f} people, not allocated); "
            f"{s['fallback']} given the one-connection fallback")

        # Infiltration by gravity-pipe length; the City design allowance over the footprint for comparison.
        # Network footprint of the gravity pipes (swmmbuilder): within d of a pipe, gaps narrower than ~d
        # filled in, d twice the median pipe length capped at 5 % of the extent.
        d = footprint_distance(sub, pipes="gravity")
        fp = network_footprint(sub, d, pipes="gravity")
        area_ha = fp.area / 1e4
        infiltration = distribute_flow(sub, total=q_inf)
        log(f"footprint {area_ha:,.0f} ha (d = {d:.0f} m); infiltration {q_inf:,.1f} L/s "
            f"({q_inf * 0.0864:,.1f} x 10^3 m3/d), {q_inf / area_ha:.4f} L/s/ha; City design allowance "
            f"{L['infiltration_L_s_ha'] * area_ha:,.1f} L/s")

        # Non-residential flow by zoning polygon, by gravity-pipe length within each polygon. Allocated over
        # the catchment, so that a polygon with no pipe of its own goes to the catchment's nearest pipe.
        cfg = L["nonresidential"]
        zones = gpd.read_file(ROOT / cfg["zoning"]).reset_index(drop=True)
        land = allocate_land_use(sub, zones, land_use="GeneralizedLandUse", rates=cfg["weights_L_ha_day"],
                                 total=q_nonres, area_within=fp, to_nearest=True)
        s = land.summary()
        log(f"non-residential zones with no pipe of their own given their nearest pipe: {s['nearest']} "
            f"(median {s['nearest_median_distance']:.0f} m, max {s['nearest_max_distance']:.0f} m away)")
        for use in NONRES_USES:
            log(f"non-residential {use.lower()}: {s[f'{use}_polygons']} zoning polygons, "
                f"{s[f'{use}_area_ha']:,.0f} ha in the footprint, {s[f'{use}_flow']:,.1f} L/s at "
                f"{s[f'{use}_nodes']} nodes")
        log(f"non-residential total {s['total']:,.1f} L/s ({s['total'] * 0.0864:,.1f} x 10^3 m3/d)")

        # The load: sanitary flow on [DWF] with the diurnal pattern; at each node an [INFLOWS] row with the
        # infiltration as its constant baseline and the non-residential flow as a time series of unit-mean
        # hourly multipliers (one series per land use; a node where land uses mix gets its own flow-weighted
        # series). A node can carry only one hourly [DWF] pattern, so neither can share the sanitary row.
        per_capita = L["litres_per_person_day"]
        loading = NodeLoading(
            population=alloc.within(sub), per_capita=per_capita, unit="L/d", pattern=L["diurnal_pattern"],
            patterned=land.nodes.reindex(columns=list(NONRES_USES), fill_value=0.0),
            patterns={u: cfg["patterns"][u] for u in NONRES_USES}, days=PARAMS["hydraulics"]["n_days"],
            prefix="NR_", steady=infiltration)
        s, options = loading.summary(), loading.options()
        log(f"sanitary {s['sanitary_flow']:,.1f} L/s ({s['sanitary_flow'] * 0.0864:,.1f} x 10^3 m3/d) at "
            f"{per_capita} L/cap/d")
        series = options["timeseries"]
        log(f"[INFLOWS] rows {len(options['inflows'])}; non-residential time series {len(series)} "
            f"({len(series) - len(NONRES_USES)} nodes with mixed land use)")

        # Stations with a force main get an ideal pump; swmmbuilder finds them, and the force mains that
        # climb from a node missing from the station layer.
        found = sub.find_pump_stations()
        log_pump_stations(net, found, log)
        for oid, (_, why) in SIZE_OVERRIDES.items():
            log(f"pipe {oid}: size set by hand: {why}")

        model = sub.to_inp(
            out / "greenway.inp",
            outfalls={OUTLET: "FREE"},
            template_path=ROOT / "config" / "greenway_template.inp",
            design=DESIGN_RULES,
            pump_stations=found,
            pump_stations_exclude=NOT_PUMPED,
            pump_stations_extra=EXTRA_STATIONS,
            pump_stations_unlisted="raise",
            manning_n=N["manning_n"],
            station_invert="lowest_inlet",
            max_depth="median",
            outfall_link=True,
            rims=rims,
            size_overrides={oid: section for oid, (section, _) in SIZE_OVERRIDES.items()},
            **{k: N["gap_fills"][k] for k in ("invert_fill", "headwater_slope", "size_fill", "shape_codes")},
            **options,
        )
        log(f"ideal pumps at {len(model.stations)} stations: "
            + ", ".join(f"{n} ({net.nodes.loc[n, 'name']})" for n in sorted(model.stations)))
        model.data_gaps.to_csv(out / "data_gaps.csv", index=False)
        # Junctions with no usable rim (none recorded, or rim <= invert) would get SWMM's default
        # depth, the crown of their highest pipe, and overflow as soon as a neighbouring trunk runs
        # above it. They take the median depth (rim - invert) of the junctions that have one.
        # A station's wet well cannot sit above the pipes arriving at it. Where an arriving pipe has no
        # downstream invert, the station's invert would come from the force main alone (Medway: 3.66 m
        # above the trunk); swmmbuilder's station_invert rule extrapolates such pipes at the headwater slope.
        derived = model.derived_report()
        for row in derived[derived["element"] == "station"].itertuples():
            log(f"station {row.id}: invert -> {row.value:.3f} (lowest arriving pipe; {row.basis})")
        s = model.summary()
        log(f"junctions with no usable rim: {s['default_depth_junctions']}, given the median recorded depth "
            f"{s['default_depth']:.2f} m")
        log(f"data gaps: {s['data_gaps']} ({s['data_gaps_filled']} filled); see data_gaps.csv")
        log(f"{OUTLET} written as a junction draining to the free outfall {OUTLET}_OUT through the dummy conduit "
            f"{OUTLET}_DUMMY (swmmbuilder's outfall_link; DYNWAVE allows one link per outfall)")

    table = loading.table(columns=LOADING_COLUMNS)
    table[["population", *LOADING_COLUMNS.values()]].to_csv(out / "node_loading.csv", float_format="%.6f")
    lines.append("\n--- swmmbuilder log ---\n" + captured.text)
    # Paths relative to the repository, so the log carries no local directory names.
    (out / "build_log.txt").write_text("\n".join(lines).replace(str(ROOT) + "/", ""))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--infiltration", type=float, default=None, help="total infiltration, L/s")
    ap.add_argument("--nonresidential", type=float, default=None, help="total non-residential flow, L/s")
    a = ap.parse_args()
    main(a.out, a.infiltration, a.nonresidential)
