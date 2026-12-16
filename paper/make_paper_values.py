"""Aggregate the project's result files into paper/generated_values.tex.

Emits a \\newcommand for every number the manuscript quotes. This is the single source of truth
for the paper's numbers: no value is typed by hand. To
change a number, rerun the analysis that writes it, then this script, then rebuild.

Sources (all under the project root):
- config/params.yaml                          parameters (LIT / PLACEHOLDER status in comments)
- hydraulics/greenway/build_log.txt           network build
- hydraulics/greenway/run_summary.json        SWMM run (hydraulics/run_summary.py)
- hydraulics/greenway/calibration.json        loading calibration (hydraulics/calibrate_loading.py)
- scenarios/zones/zones_summary.csv           zones
- scenarios/greenway/sensitivities.npz        representation fractions, decay sensitivity
- scenarios/greenway/operator_summary.txt     transport operator
- scenarios/greenway/plans.csv, greedy_hotspot.csv   design
- scenarios/odm/noise_components.csv          measurement noise (whole record)
- scenarios/odm/noise_components_postswitch.csv   measurement noise after the April 2023 extraction switch
- scenarios/odm/crosssite_correlation.csv, hospital_dilution.csv   cross-site checks
- scenarios/odm/dry_weather_summary.csv       dry-weather reference flow and its seasons
- scenarios/greenway/localization_*.csv      localization simulation, adaptive design, and noise sweep
- scenarios/odm/batch_time_eras.csv, batch_time_era_sd.csv   shared lab error by extraction era
- data/plant/greenway_daily_mps.csv          plant daily max/min on dry days (hydraulics/plant_flows.py)
- scenarios/robustness/*.csv                   robustness analyses of the SI
- data/london_data_issues.csv                 data-issue register (also writes generated_data_issues.tex)

Run: python paper/make_paper_values.py
"""

import json
import math
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT, ROOT / "hydraulics", ROOT / "scenarios", ROOT / "scenarios" / "equity", ROOT / "scenarios" / "robustness"):
    sys.path.insert(0, str(_p))
# Settings are read from the scripts that use them, by import, so the paper always quotes the values run.
import equity_alternatives as eq_alt  # noqa: E402
import equity_candidates  # noqa: E402
import equity_students  # noqa: E402
import noise_scaling  # noqa: E402
import obs_panels  # noqa: E402
import obs_population  # noqa: E402
import obs_site_bias  # noqa: E402
import figures.paper_figures as paper_figures  # noqa: E402
import scenarios.greenway_detection as greenway_detection  # noqa: E402
import scenarios.odm_noise as odm_noise  # noqa: E402
import calibrate_loading  # noqa: E402
import scenarios.greenway_adaptive as ga  # noqa: E402
import scenarios.greenway_adaptive_lag as gal  # noqa: E402
import scenarios.greenway_design as gd  # noqa: E402
import scenarios.greenway_localization as gl  # noqa: E402
import scenarios.propose_zones as propose_zones  # noqa: E402
from scenarios.common import OWN_SHARE, REST_MIN, PLANT as PLANT_NODE, STREAM_VALUES, generator  # noqa: E402

COMPOSITE = yaml.safe_load((ROOT / "config" / "params.yaml").read_text())["design"]["composite"]  # 24 h composite type
OUT = ROOT / "paper" / "generated_values.tex"
REF_BUDGET = 45  # site-days: the reference budget at which the SI compares the equity designs (\EqRefBudget)
macros: dict[str, str] = {}


def put(name: str, value) -> None:
    if not re.fullmatch(r"[A-Za-z]+", name):
        raise ValueError(f"macro names must be letters only: {name}")
    value = str(value)
    if name.endswith(("Zone", "Zones")):  # zone labels in prose: the residual zone is "rest" in the result files
        value = re.sub(r"\brest\b", "the residual zone", value)
    macros[name] = value


def signed(s: str) -> str:
    """A formatted number with a true minus sign, in text or math, and no sign on a value that rounds to zero."""
    if not s.startswith("-"):
        return s
    return s[1:] if float(s) == 0 else r"\ensuremath{-}" + s[1:]


def f(x, nd=2) -> str:
    return signed(f"{float(x):.{nd}f}")


def thou(x) -> str:
    return f"{int(round(float(x))):,}".replace(",", "{,}")


def pct(x, nd=1) -> str:
    return signed(f"{100 * float(x):.{nd}f}")


# Counts that depend on the zoning are read from the results, never typed: the hypothesis zones are
# the index of greenway_design.py's zone_sd.csv (rest included when it is not negligible), and the
# sites are those of sensitivities.npz that receive flow (greenway_design.load).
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


def first_full_rank(columns, plan: str = "Ds") -> str:
    """Column of minimax_zone_sd.csv for the first full-rank plan (equity_minimax.py names its
    snapshots "<plan>, <n> site-days"; the shared start is the one with the fewest site-days)."""
    cols = [c for c in columns if re.fullmatch(rf"{plan}, \d+ site-days", c)]
    return min(cols, key=lambda c: int(re.search(r"(\d+) site-days", c).group(1)))


def fixed_plans(names) -> dict[str, str]:
    """The adaptive, all-sites, and greedy hot-spot plans of the detection and hot-spot-factor runs."""
    return {"adaptive, held, K=2": "Adapt", plan_named(names, rf"all {count_sites()} sites, 7 days"): "All",
            plan_named(names, r"greedy hot-spot, \d+ site-days"): "Greedy"}


def params() -> None:
    p = yaml.safe_load(open(ROOT / "config" / "params.yaml"))
    put("LitresPerCapita", p["loading"]["litres_per_person_day"])
    put("InfiltrationRate", p["loading"]["infiltration_L_s_ha"])
    put("ManningN", p["network"]["manning_n"])
    put("SewerTemp", f(p["kinetics"]["sewer_temperature_C"], 0))
    put("RefTemp", f(p["kinetics"]["ref_temperature_C"], 0))
    put("KRefRNA", p["kinetics"]["RNA"]["k_ref_per_day"])
    put("ThetaRNA", p["kinetics"]["RNA"]["theta"])
    put("SigmaPlant", f(p["noise"]["sigma_ln_plant"])); put("SigmaUpstream", f(p["noise"]["sigma_ln_upstream"]))
    put("KPriorSigmaLn", f(p["design"]["k_prior_sigma_ln"], 2))
    put("KPriorFactor", f(np.exp(p["design"]["k_prior_sigma_ln"]), 0))
    put("HotSpotFactor", f(p["design"]["hot_spot_factor"], 0))
    put("MinVelocity", f"$10^{{{int(np.log10(p['hydraulics']['min_velocity_m_s']))}}}$")
    put("ReportStep", p["hydraulics"]["report_step_s"])
    d = np.array(p["loading"]["diurnal_pattern"])
    put("DiurnalMax", f(d.max())); put("DiurnalMin", f(d.min()))
    put("DiurnalPeakHour", f"{int(d.argmax()):02d}:00")
    # Table body for the SI: hour, multiplier, in three column pairs of eight rows.
    rows = [" & ".join(f"{h:02d}:00 & {d[h]:.3f}" for h in (r, r + 8, r + 16)) + r" \\" for r in range(8)]
    put("DiurnalTableRows", "\n".join(rows))


def network_settings() -> None:
    """Settings of the network build, read from the scripts and the swmmbuilder defaults they rely on, and the
    nodes that reach the plant only through the two Ridout St N pipes taken as built (data issue D08)."""
    import inspect
    from swmmbuilder.maps.crs import FOOTPRINT_EXTENT
    from swmmbuilder.swmm.build import OUTFALL_LINK_DEFAULTS, build_model
    import elevation_fetch
    import greenway_data as gwd
    lo, hi = gwd.SCHEMA.rim_range
    assert gwd.SCHEMA.invert_range == gwd.SCHEMA.rim_range
    put("NetSnapTol", f(gwd.SNAP_TOLERANCE_M, 1)); put("NetMaxInvertDiff", f(gwd.MAX_INVERT_DIFFERENCE_M, 0))
    put("NetElevRange", f"{lo:g}--{hi:g}")
    put("NetHeadwaterSlope", f"{gwd.PARAMS['network']['gap_fills']['headwater_slope']:g}")
    put("DemMargin", f(elevation_fetch.MARGIN_M, 0))
    put("NetFmSurcharge", f(inspect.signature(build_model).parameters["force_main_surcharge_depth"].default, 0))
    put("NetFootprintCapPct", f(100 * FOOTPRINT_EXTENT, 0))
    put("NetDummyLength", f(OUTFALL_LINK_DEFAULTS["length"], 0)); put("NetDummySlopePct", f(100 * OUTFALL_LINK_DEFAULTS["slope"], 0))
    # Nodes cut off from the plant if the two Ridout St N pipes were left out as proposed.
    links, sec = [], None
    for line in (ROOT / "hydraulics" / "greenway" / "greenway.inp").read_text().splitlines():
        t = line.split()
        if not t or t[0].startswith(";"):
            continue
        if t[0].startswith("["):
            sec = t[0]
        elif sec in ("[CONDUITS]", "[PUMPS]"):
            links.append(t[:3])
    def reaching(drop):
        up = {}
        for name, a, b in links:
            if name not in drop:
                up.setdefault(b, []).append(a)
        seen, stack = set(), [PLANT_NODE]
        while stack:
            v = stack.pop()
            if v not in seen:
                seen.add(v); stack += up.get(v, [])
        return seen
    put("RidoutCutNodes", thou(len(reaching(set()) - reaching({"328065", "328066"}))))


def network() -> None:
    log = (ROOT / "hydraulics" / "greenway" / "build_log.txt").read_text()
    m = re.search(r"catchment \S+: (\d+) nodes, (\d+) pipes, (\d+) splits, (\d+) cycles, (\d+) force-main", log)
    put("NetNodes", thou(m[1])); put("NetPipes", thou(m[2])); put("NetSplits", m[3])
    put("NetCycles", m[4]); put("NetForceMainPipes", m[5])
    m = re.search(r"population: ([\d,]+) \((\d+) nodes\), connections ([\d,]+); city ([\d,]+)", log)
    put("NetPopulation", thou(m[1].replace(",", "")))
    import geopandas as gpd
    da = gpd.read_file(ROOT / "data" / "census" / "da_2021_cd3539.gpkg", ignore_geometry=True)
    put("DAMedianPop", f(pd.to_numeric(da["pop"], errors="coerce").median(), 0)); put("DACount", len(da)); put("NetLoadedNodes", thou(m[2]))
    # Every block of the City fetched (the census_polygons cache's "polygons" layer), not only those kept.
    db = gpd.read_file(ROOT / "data" / "census" / "blocks_2021_london.gpkg", layer="polygons", ignore_geometry=True)
    put("DBCount", thou(len(db))); put("DBMedianPop", f(pd.to_numeric(db["population"], errors="coerce").median(), 0))
    lp = yaml.safe_load((ROOT / "config" / "params.yaml").read_text())["loading"]
    put("BlockPipeDistance", f(lp["block_pipe_distance_m"], 0)); put("BlockNearestMax", f(lp["block_nearest_max_m"], 0))
    put("NetConnections", thou(m[3].replace(",", ""))); put("CityPopulation", thou(m[4].replace(",", "")))
    m = re.search(r"footprint ([\d,]+) ha \(d = (\d+) m\); infiltration ([\d.]+) L/s", log)
    put("NetFootprintHa", thou(m[1].replace(",", ""))); put("NetFootprintD", m[2]); put("NetInfiltrationLs", f(m[3], 0))
    network_settings()
    m = re.search(r"sanitary ([\d.]+) L/s", log)
    put("NetSanitaryLs", f(m[1], 0))
    m = re.search(r"City design allowance ([\d.]+) L/s", log)
    put("NetDesignInfiltrationLs", f(m[1], 0))
    m = re.search(r"non-residential total ([\d.]+) L/s", log)
    put("NonresLs", f(m[1], 0))
    # Calibration of infiltration and non-residential flow (hydraulics/calibrate_loading.py).
    rec = json.loads((ROOT / "hydraulics" / "greenway" / "calibration.json").read_text())
    target = rec["target_mean_L_s"]
    put("PlantMinOverMean", f(rec["target_min_over_mean"]))
    put("InfiltrationSharePct", pct(rec["infiltration_L_s"] / target, 0))
    # The calibration stops when G and N change by less than TOL_L_S, the run-to-run noise of the day-3
    # mean. The paper reports the saved G and N, not the runs that reached them; the residual a quoted is
    # that of the run analyzed (run_summary.json, built with the saved G and N), a = (min - G) / (mean - G).
    put("CalTolLs", f"{calibrate_loading.TOL_L_S:g}")
    put("CalMaxIter", calibrate_loading.MAX_ITER)
    rs = json.loads((ROOT / "hydraulics" / "greenway" / "run_summary.json").read_text())
    q_mean = rs["day3_mean_1e3m3d"] * 1000 / 86.4
    G0 = rec["infiltration_L_s"]
    put("CalResidual", f((rs["day3_min_over_mean"] * q_mean - G0) / (q_mean - G0)))
    m = re.search(r"ideal pumps at (\d+) stations", log)
    put("NetPumps", m[1])
    m = re.search(r"junctions with no usable rim: (\d+), given the median recorded depth ([\d.]+) m", log)
    put("NetNoRim", m[1]); put("NetMedianDepth", m[2])
    m = re.search(r"rims from the lidar ground: (\d+) recorded compared, median recorded - ground ([+-][\d.]+) m, "
                  r"IQR ([\d.]+) m, 5-95% ([+-][\d.]+) to ([+-][\d.]+) m; (\d+) missing filled; (\d+) more than "
                  r"[\d.]+ m off flagged, (\d+) replaced \((\d+) above the ground, (\d+) below\)", log)
    rim_names = ("RimCompared", "RimOffset", "RimIQR", "RimPfive", "RimPninetyfive", "RimFilled", "RimFlagged",
                 "RimReplaced", "RimReplacedAbove", "RimReplacedBelow")
    if m is None:  # a build log from before the lidar rims: mark the values as missing (a bold ?)
        for name in rim_names:
            put(name, r"\textbf{?}")
    else:
        put("RimCompared", thou(m[1])); put("RimOffset", f(m[2], 2)); put("RimIQR", f(m[3], 2))
        put("RimPfive", f(m[4], 2)); put("RimPninetyfive", f(m[5], 2)); put("RimFilled", m[6])
        put("RimFlagged", m[7]); put("RimReplaced", m[8]); put("RimReplacedAbove", m[9]); put("RimReplacedBelow", m[10])
    rp = yaml.safe_load((ROOT / "config" / "params.yaml").read_text())["network"]["rims"]
    put("RimFlag", f(rp["flag_m"], 0)); put("RimReplaceAbove", f(rp["replace_above_m"], 0))
    put("RimReplaceBelow", f(rp["replace_below_m"], 0))
    m = re.search(r"data gaps: (\d+) \((\d+) filled\)", log)
    put("NetGaps", m[1]); put("NetGapsFilled", m[2])
    put("NetDroppedPipes", len(re.findall(r"^dropped pipe", log, re.M)))
    # Node IDs reused for structures far apart, split into one node per structure (reused_ids.csv).
    m = re.search(r"reused node IDs: (\d+) split into (\d+) nodes \((\d+) IDs in the catchment\)", log)
    put("NetReusedIDs", m[1]); put("NetReusedNodes", m[2]); put("NetReusedIDsCatchment", m[3])
    put("SplitTolerance", f(yaml.safe_load((ROOT / "config" / "params.yaml").read_text())["network"]["split_tolerance_m"], 0))
    ru = pd.read_csv(ROOT / "hydraulics" / "greenway" / "reused_ids.csv")
    put("NetReusedMaxSep", thou(ru.separation.max()))
    put("NetInServicePipes", len(re.findall(r"taken as built", log)))


def hydraulics() -> None:
    # SWMM options of the analyzed model (hydraulics/greenway/greenway.inp).
    inp = (ROOT / "hydraulics" / "greenway" / "greenway.inp").read_text()
    opt = dict(re.findall(r"^([A-Z_]+)\s+(\S+)", inp.split("[OPTIONS]")[1].split("\n[")[0], re.M))
    for key, name in (("ROUTING_STEP", "SwmmRoutingStep"), ("MINIMUM_STEP", "SwmmMinStep"),
                      ("VARIABLE_STEP", "SwmmVariableStep"), ("LENGTHENING_STEP", "SwmmLengthening"),
                      ("HEAD_TOLERANCE", "SwmmHeadTol"), ("MAX_TRIALS", "SwmmMaxTrials"),
                      ("SYS_FLOW_TOL", "SwmmSysFlowTol"), ("LAT_FLOW_TOL", "SwmmLatFlowTol"), ("THREADS", "SwmmThreads")):
        put(name, f"{float(opt[key]):g}")
    assert opt["INERTIAL_DAMPING"] == "NONE" and opt["NORMAL_FLOW_LIMITED"] == "BOTH" and opt["MIN_SURFAREA"] == "0" \
        and opt["FORCE_MAIN_EQUATION"] == "H-W" and opt["SKIP_STEADY_STATE"] == "NO", "SWMM options changed; update the SI text"
    s = json.loads((ROOT / "hydraulics" / "greenway" / "run_summary.json").read_text())
    put("HydDayThreeFlow", f(s["day3_mean_1e3m3d"], 1))
    put("HydMaxOverMean", f(s["day3_max_over_mean"])); put("HydMinOverMean", f(s["day3_min_over_mean"]))
    put("HydDayAgreeMaxPct", pct(s["day2_day3_max_diff_over_mean"], 1))
    put("HydDayAgreeMeanPct", pct(s["day2_day3_mean_diff_over_mean"], 2))
    put("HydDayAgreeTolPct", f"{100 * s['day_agreement_tol']:g}")
    put("HydDayAgreeMinutes", s["day2_day3_minutes_over_tol"]); put("HydDayAgreeHourlyPct", pct(s["day2_day3_max_hourly_diff_over_mean"], 1))
    # Clause on the minute-by-minute day 2-3 difference; when no minute exceeds the tolerance, say so.
    tol, mx, mins = f"{100 * s['day_agreement_tol']:g}", pct(s["day2_day3_max_diff_over_mean"], 1), s["day2_day3_minutes_over_tol"]
    put("HydDayAgreeText", f"It differs by at most {mx}\\,\\% of the daily mean, within {tol}\\,\\% at every time of day" if mins == 0
        else f"It differs by more than {tol}\\,\\% of the daily mean for {mins} minutes of the day, in short spells at night and in the morning, by up to {mx}\\,\\%")
    # Two decimals; a value that rounds to zero is stated as below 0.01 %.
    fl = s["flooding_pct_of_inflow"]
    put("HydFloodingText", "less than 0.01" if round(fl, 2) == 0 else f(fl))
    put("HydContinuityPct", f(s["continuity_error_pct"], 1))
    # Dry-weather reference: median flow of the dry sampling days, all seasons,
    # under the 4-day < 1 mm rule (scenarios/dry_weather_flow.py).
    dw = pd.read_csv(ROOT / "scenarios" / "odm" / "dry_weather_summary.csv")
    ref = dw[(dw.rule == "4d_1mm") & (dw.season == "all")].iloc[0]
    put("HydPlantFlow", f(ref["median"], 1)); put("HydPlantRefDays", int(ref["days"]))
    put("HydPlantFlowLo", f(ref["q25"], 1)); put("HydPlantFlowHi", f(ref["q75"], 1))
    put("HydModelOverPlantPct", pct(s["day3_mean_1e3m3d"] / ref["median"], 0))
    put("DryRuleDays", RULE_DAYS); put("DryRuleMm", RULE_MM)
    m = dw[(dw.rule == "4d_1mm") & dw.season.str.startswith("month")].copy()
    m["month"] = m.season.str[-2:].astype(int)
    summer = m[m.month.isin([7, 8, 9, 10])]["median"]; spring = m[m.month.isin([2, 3, 4])]["median"]
    put("DrySummerLo", f(summer.min(), 0)); put("DrySummerHi", f(summer.max(), 0))
    put("DrySpringLo", f(spring.min(), 0)); put("DrySpringHi", f(spring.max(), 0))
    # Peaking on dry days from the plant summaries (hydraulics/plant_flows.py).
    p = pd.read_csv(ROOT / "data" / "plant" / "greenway_daily_mps.csv", parse_dates=["date"]).set_index("date")
    dd = p[p["dry"].astype(bool)]
    put("HydPlantPeakDays", len(dd))
    put("HydPlantFirstMonth", p.index.min().strftime("%B %Y")); put("HydPlantLastMonth", p.index.max().strftime("%B %Y"))
    put("HydPlantSummaryDays", len(p))
    assert len(p) == len(pd.date_range(p.index.min(), p.index.max())), "plant summaries have missing days; update SI Section si:dryweather"
    # Monitoring flow record, and the other dry-day rules of scenarios/dry_weather_flow.py.
    dwd = pd.read_csv(ROOT / "scenarios" / "odm" / "dry_weather_days.csv", index_col=0, parse_dates=True).dropna(subset=["flow_1e3m3d"])
    put("DryFlowFirstMonth", dwd.index.min().strftime("%B %Y")); put("DryFlowLastMonth", dwd.index.max().strftime("%B %Y"))
    allr = dw[dw.season == "all"].set_index("rule")
    put("DryStrictDays", int(allr.loc["iwem_14d_0.25mm", "days"]))
    ALT_RULE = "2d_1mm"
    alt = re.fullmatch(r"(\d+)d_([\d.]+)mm", ALT_RULE)
    put("DryAltRuleDays", alt[1]); put("DryAltRuleMm", alt[2])
    put("DryAltRuleDiffPct", pct(abs(allr.loc[ALT_RULE, "median"] / allr.loc["4d_1mm", "median"] - 1), 1))
    # Spikes in the daily maximum rate on dry days (probably meter or pumping artefacts).
    SPIKE = 2
    put("HydPlantSpikeRatio", "twice" if SPIKE == 2 else f"{SPIKE:g} times")
    put("HydPlantSpikeDays", int((dd["max_over_total"] > SPIKE).sum())); put("HydPlantSpikeMax", f(dd["max_over_total"].max(), 1))
    for col, tag in (("max_over_total", "Max"), ("min_over_total", "Min")):
        put(f"HydPlant{tag}OverMean", f(dd[col].median()))
        put(f"HydPlant{tag}OverMeanLo", f(dd[col].quantile(0.25))); put(f"HydPlant{tag}OverMeanHi", f(dd[col].quantile(0.75)))
    # SI table: by month, dry sampling days and median flow (monitoring data), and dry plant days with
    # median flow and peaking ratios (plant summaries).
    pm = dd.groupby(dd.index.month).agg(n=("total", "size"), q=("total", "median"),
                                        mx=("max_over_total", "median"), mn=("min_over_total", "median"))
    rows = []
    for mo in range(1, 13):
        a = m[m.month == mo]
        a_txt = f"{int(a.days.iloc[0])} & {a['median'].iloc[0]:.1f}" if len(a) else "0 & --"
        b_txt = (f"{int(pm.loc[mo, 'n'])} & {pm.loc[mo, 'q']:.1f} & {pm.loc[mo, 'mx']:.2f} & {pm.loc[mo, 'mn']:.2f}"
                 if mo in pm.index else "0 & -- & -- & --")
        rows.append(f"{pd.Timestamp(2000, mo, 1):%b} & {a_txt} & {b_txt} " + r"\\")
    put("DrySeasonRows", "\n".join(rows))
    # Missing snow records (scenarios/dry_weather_snow_check.py).
    sc = pd.read_csv(ROOT / "scenarios" / "odm" / "dry_weather_snow_check.csv")
    base, alt = sc.iloc[0], sc.iloc[1]
    dd = pd.read_csv(ROOT / "scenarios" / "odm" / "dry_weather_days.csv", index_col=0, parse_dates=True)
    dd = dd[dd["4d_1mm"]]
    import sys
    sys.path.insert(0, str(ROOT))
    from scenarios.dry_weather_flow import load_weather
    snow = load_weather()["snow_cm"]
    put("SnowNoRecordDays", int(snow.reindex(dd.index).isna().sum())); put("SnowRefDays", len(dd))
    put("SnowNoRecordWinterDays", int((snow.reindex(dd.index).isna() & dd.index.month.isin((11, 12, 1, 2, 3, 4))).sum()))
    put("SnowAltDays", int(alt.sampling_days)); put("SnowAltFlow", f(alt.flow_1e3m3d, 1)); put("SnowBaseFlow", f(base.flow_1e3m3d, 1))
    put("SnowAltMin", f(alt.min_over_mean)); put("SnowBaseMin", f(base.min_over_mean))
    # Clause on the change in the calibration target; at two decimals the two values may be equal.
    put("SnowMinChangeText", f"leaves it at {f(base.min_over_mean)} to two decimals"
        if f(base.min_over_mean) == f(alt.min_over_mean) else f"changes it only from {f(base.min_over_mean)} to {f(alt.min_over_mean)}")
    put("SnowAltDeltaG", f(base.implied_G_L_s - alt.implied_G_L_s, 0)); put("SnowAltDeltaN", f(base.implied_N_L_s - alt.implied_N_L_s, 0))
    mo = pd.read_csv(ROOT / "scenarios" / "odm" / "dry_weather_snow_check_months.csv")
    fm = mo.pivot(index="month", columns="snow_record", values="flow_1e3m3d").dropna()
    for mth, tag in ((2, "Feb"), (3, "Mar"), (4, "Apr")):
        put(f"Snow{tag}NoRecord", f(fm.loc[mth, "no record"], 0)); put(f"Snow{tag}Recorded", f(fm.loc[mth, "recorded no snow"], 0))
    # The plant's minimum over mean on winter dry days by month and snow record, and its dry days in each.
    mm = mo.pivot(index="month", columns="snow_record", values="min_over_mean")
    md = mo.pivot(index="month", columns="snow_record", values="plant_days")
    for mth, tag in ((2, "Feb"), (4, "Apr"), (12, "Dec")):
        put(f"SnowMin{tag}NoRecord", f(mm.loc[mth, "no record"])); put(f"SnowMin{tag}Recorded", f(mm.loc[mth, "recorded no snow"]))
        put(f"SnowMin{tag}NoRecordDays", int(md.loc[mth, "no record"])); put(f"SnowMin{tag}RecordedDays", int(md.loc[mth, "recorded no snow"]))
    pl = pd.read_csv(ROOT / "data" / "plant" / "greenway_daily_mps.csv", index_col=0, parse_dates=True)
    pl = pl[pl["dry"].astype(bool) & pl.index.month.isin((11, 12, 1, 2, 3, 4))]
    miss = snow.reindex(pl.index).isna()
    put("SnowMinNoRecord", f(pl.loc[miss, "min_over_total"].median())); put("SnowMinRecorded", f(pl.loc[~miss, "min_over_total"].median()))


def zones() -> None:
    z = pd.read_csv(ROOT / "scenarios" / "zones" / "zones_summary.csv")
    zz = z[z["zone"] != "rest"]
    # Zones estimated: the cut zones, and the residual zone when it carries at least REST_MIN of the
    # plant composite (greenway_design.load); n_hypothesis_zones() reads the zones the design used.
    put("ZoneCutCount", len(zz)); put("ZoneCount", n_hypothesis_zones())
    put("RestMinPct", f"{100 * REST_MIN:g}")
    d = np.load(ROOT / "scenarios" / "greenway" / "sensitivities.npz")
    sites, zn = [str(x) for x in d["sites"]], [str(x) for x in d["zones"]]
    put("ZoneRestPlantShare", pct(d[f"W_{COMPOSITE}"][sites.index("WT6011"), zn.index("rest")], 1))
    put("ZoneShareMin", pct(zz["share"].min(), 1)); put("ZoneShareMax", pct(zz["share"].max(), 1))
    put("ZoneRestPopulation", thou(z.loc[z["zone"] == "rest", "population"].iloc[0]))


def transport() -> None:
    d = np.load(ROOT / "scenarios" / "greenway" / "sensitivities.npz")
    sites = list(d["sites"])
    W = d[f"W_{COMPOSITE}"]
    i = sites.index("WT6011")
    # Each zone's representation at the plant against its share of the catchment population.
    share = pd.read_csv(ROOT / "scenarios" / "zones" / "zones_summary.csv").set_index("zone")["share"]
    share = share.reindex(list(d["zones"])).to_numpy()
    put("TransWPlantMaxDiff", f(100 * np.nanmax(np.abs(W[i] - share)), 1))
    dk = d[f"dk_{COMPOSITE}"][np.isfinite(d[f"dk_{COMPOSITE}"])]
    put("TransDkMin", pct(-dk.max(), 1)); put("TransDkMax", pct(-dk.min(), 1))
    put("TransCandidateSites", int(np.isfinite(W).all(axis=1).sum()))
    zones = [str(z) for z in d["zones"]]
    Wd = pd.DataFrame(W, index=[str(s) for s in sites], columns=zones).drop(columns="rest")
    # The two plant inlets split the zones between them.
    one = [z for z in Wd.columns if Wd.loc["WT2203", z] > 0.01]
    put("InletOneZones", ", ".join(one[:-1]) + ", and " + one[-1] if len(one) > 2 else " and ".join(one)); put("InletOneZoneCount", len(one))
    put("InletTwoZoneCount", int((Wd.loc["WT1420"] > 0.01).sum()))
    # Plan (b) of fig_map_separability.pdf, seven days at each arriving sewer: from how many other zones a
    # hot spot is separable, by the stream that carries most of the zone's sewage.
    from scenarios.greenway_design import SEPARATION
    D = pd.read_csv(ROOT / "scenarios" / "greenway" / "discrimination_inlets_7_days_each.csv", index_col=0)
    D = D.loc[[z for z in D.index if z != "rest"], [z for z in D.columns if z != "rest"]]
    nsep = (D >= SEPARATION).sum(axis=1)
    q = pd.Series(d["Q_mean"], index=[str(s) for s in sites])
    streams = ["WT2203", "WT1420", "OS2272", "WT6005"]
    main = Wd.loc[streams].mul(q[streams], axis=0).idxmax()
    by = {s: sorted(main.index[main == s]) for s in streams}
    assert len(by["OS2272"]) == 1 and (nsep[by["OS2272"]] == len(nsep) - 1).all()
    assert nsep[by["WT2203"]].nunique() == 1 and nsep[by["WT1420"] + by["WT6005"]].nunique() == 1
    put("InletOneSepCount", int(nsep[by["WT2203"][0]]))
    put("InletThreeZone", by["OS2272"][0]); put("InletThreeZoneShare", f(Wd.loc["OS2272", by["OS2272"][0]], 2))
    put("ForceMainZoneCount", len(by["WT6005"]))
    # Pass-through zones: the zone's own outlet also carries other zones.
    cut = pd.read_csv(ROOT / "scenarios" / "zones" / "zones_summary.csv").set_index("zone")["cut_node"]
    through = [z for z in Wd.columns if Wd.loc[cut[z], z] <= OWN_SHARE]
    put("PassThroughZones", ", ".join(through)); put("PassThroughCount", len(through))
    log = (ROOT / "scenarios" / "greenway" / "operator_summary.txt").read_text()
    m = re.search(r"max travel time ([\d.]+) h", log)
    put("TransMaxTravelH", f(m[1], 1))
    # Release-window check (greenway_travel_check.py): shed mass taking more than a day to reach the plant.
    tc = pd.read_csv(ROOT / "scenarios" / "greenway" / "travel_check.csv", index_col="metric")["value"]
    put("TransLateMassPct", f(tc["mass_over_24h_pct"], 2)); put("TransMissedMassPct", f(tc["mass_missed_pct"], 2))
    put("TransLateZoneMaxPP", f(tc["zone_share_max_change_pp"], 2))


def design() -> None:
    plans = pd.read_csv(ROOT / "scenarios" / "greenway" / "plans.csv")
    plant = plans[plans["plan"].str.startswith(("WWTP", "inlets"))]
    put("DesignPlantMaxRank", int(plant["rank"].max()))
    # Sewers arriving at the plant that are candidate sites (params.yaml noise.plant_sites, less the plant).
    ps = yaml.safe_load((ROOT / "config" / "params.yaml").read_text())["noise"]["plant_sites"]
    put("PlantArrivingSewers", len(ps) - 1)
    put("DesignContrasts", int(plans["rank"].max()))
    inl = plans[plans["plan"] == "inlets, 7 days each"].iloc[0]
    put("DesignInletsSevenPairsPct", pct(inl["pairs_separable"], 0))
    allp = plans[plans["plan"].str.contains("sites, 7 days") & ~plans["plan"].str.contains("-prop.", regex=False)].iloc[0]
    put("DesignAllSevenMedianSd", f(allp["median_zone_sd"])); put("DesignAllSevenMaxSd", f(allp["max_zone_sd"]))
    g = pd.read_csv(ROOT / "scenarios" / "greenway" / "greedy.csv")
    fr = g[g["rank"] == g["rank"].max()].iloc[0]
    put("DesignFullRankSites", int(fr["distinct_sites"]))
    put("DesignGreedyFullRankMedianSd", f(fr["median_zone_sd"])); put("DesignGreedyFullRankMaxSd", f(fr["max_zone_sd"]))
    # The candidate site the full-rank greedy plan leaves out. The plant composite is the flow-weighted mix
    # of the sewers that arrive at it, so with the plant and all but one of them sampled, the last adds no
    # contrast. The zone that plan estimates worst, and its standard deviation with one day at every site.
    reps = pd.read_csv(ROOT / "scenarios" / "greenway" / "representation_flow.csv", index_col=0)
    used = {"WT6011"} | {p.split("+")[1] for p in g.loc[: fr.name, "plan"] if "+" in p}
    left = sorted(set(reps.index) - used)
    assert len(left) == 1, left
    put("DesignFullRankLeftOut", left[0])
    zsd = pd.read_csv(ROOT / "scenarios" / "greenway" / "zone_sd.csv", index_col="zone")
    fr_col = next(c for c in zsd.columns if c.startswith("greedy, full rank"))
    all_col = f"all {count_sites()} sites, 1 day"
    worst = zsd[fr_col].idxmax()
    assert reps.loc[left[0], worst] > 0, (left[0], worst)
    put("DesignFullRankWorstZone", worst)
    put("DesignAllOneWorstZoneSd", f(zsd.loc[worst, all_col]))
    put("DesignInletsSevenRank", int(plans.loc[plans["plan"] == "inlets, 7 days each", "rank"].iloc[0]))
    one = plans[plans["plan"] == f"all {count_sites()} sites, 1 day"].iloc[0]
    put("DesignAllOnePairsPct", pct(one["pairs_separable"], 0))
    h = pd.read_csv(ROOT / "scenarios" / "greenway" / "greedy_hotspot.csv")
    ten = 10
    put("DesignTenDays", ten)
    # Distinguishability threshold on the separation (greenway_design.SEPARATION) and the share of the time two
    # zones that sit exactly at it are still confused, Phi(-SEPARATION / 2).
    sep = gd.SEPARATION
    put("SepThreshold", f"{sep:g}")
    put("SepConfusePct", pct(0.5 * (1 + math.erf(-sep / 2 / math.sqrt(2))), 0))
    r10 = h[h["site_days"] == ten].iloc[0]
    put("DesignTenDaysPairsPct", pct(r10["pairs_separable"], 0)); put("DesignTenDaysSites", int(r10["distinct_sites"]))
    full = h[h["pairs_separable"] >= 1.0].iloc[0]
    put("DesignFullSiteDays", int(full["site_days"])); put("DesignFullSites", int(full["distinct_sites"]))
    # Where that plan's days go: the outlets of zones that carry only themselves, and the rest (the
    # greedy plan starts from one day at the plant).
    plan = {s: int(n) for s, n in re.findall(r"(\w+)x(\d+)", full["plan"])}
    cut = pd.read_csv(ROOT / "scenarios" / "zones" / "zones_summary.csv").set_index("zone")["cut_node"]
    through = macros["PassThroughZones"].split(", ")
    leaf = [plan.get(cut[z], 0) for z in cut.index if z != "rest" and z not in through]
    put("DesignLeafDays", f"{min(leaf)}" if min(leaf) == max(leaf) else f"{min(leaf)}--{max(leaf)}")
    outlets = {cut[z] for z in through}
    plant = cut["rest"]
    assert set(plan) <= outlets | {cut[z] for z in cut.index if z not in through} and plan.get(plant, 0) <= 1
    top = sorted(((n, s) for s, n in plan.items() if s in outlets), reverse=True)[:3]
    put("DesignTopSites", ", ".join(f"{s} ({n})" for n, s in top[:-1]) + f", and {top[-1][1]} ({top[-1][0]})")


def noise() -> None:
    # Whole record (scenarios/odm_noise.py) and the period after the extraction-method switch of
    # April 2023 (scenarios/odm_batch_time.py, same estimator); tag suffix "Post" for the latter.
    # A centred median of WINDOW dates that includes the date: how often it returns the date's own value,
    # and how much smaller the robust (MAD) residual SD is than the true SD, for iid normal errors.
    win = odm_noise.WINDOW
    x = generator(STREAM_VALUES, 0).standard_normal(400_000)
    med = np.median(np.lib.stride_tricks.sliding_window_view(x, win), axis=1)
    mid = x[win // 2: len(x) - win // 2]
    put("NoiseInclSelfPct", pct(np.mean(med == mid), 0))
    r = mid - med
    put("NoiseInclShrinkPct", pct(1 - 1.4826 * np.median(np.abs(r - np.median(r))), 0))
    put("NoiseTrendDates", odm_noise.WINDOW - 1)
    put("NoiseCLoo", f(odm_noise.C_LOO, 2))
    put("NoiseLagDays", odm_noise.MAX_LAG_DAYS)
    for fname, suf in (("noise_components.csv", ""), ("noise_components_postswitch.csv", "Post")):
        n = pd.read_csv(ROOT / "scenarios" / "odm" / fname)
        def row(site, target, method="robust", subset="all"):
            return n[(n.site == site) & (n.target == target) & (n.method == method) & (n.subset == subset)].iloc[0]
        for site, tag in (("GRWY", "Plant"), ("VICT", "Hosp")):
            r, c = row(site, "covN1"), row(site, "covN1", "classical")
            put(f"Noise{tag}SigmaTwo{suf}", f(r.sigma_mean_two_reps)); put(f"Noise{tag}SigmaOne{suf}", f(r.sigma_one_rep))
            put(f"Noise{tag}SigmaTwoClassical{suf}", f(c.sigma_mean_two_reps))
            put(f"Noise{tag}Qpcr{suf}", f(r.sd_qpcr)); put(f"Noise{tag}Biorep{suf}", f(r.sd_biorep))
            put(f"Noise{tag}Day{suf}", f(r.sd_day))
            put(f"Noise{tag}DayLag{suf}", f(r.sd_day_lag))
            put(f"Noise{tag}SigmaTwoPMMoV{suf}", f(row(site, "covN1/PMMoV").sigma_mean_two_reps))
            put(f"Noise{tag}Days{suf}", int(r.days))
    # Tails of the daily errors after the switch (scenarios/noise_scaling.py): Student-t fits to the
    # residuals about the leave-one-out trend ("loo") and to short differences ("diff"), calibrated by
    # simulation, and the share of days beyond NoiseTailCut times the site's typical spread (the scaled
    # median absolute deviation of its residuals) that the data, the fitted t, and a normal show.
    R = ROOT / "scenarios" / "odm"
    put("NoiseTailBoot", noise_scaling.N_BOOT)
    nus = noise_scaling.CAL_NUS
    put("NoiseTailCalReps", noise_scaling.CAL_REPS); put("NoiseTailCalLo", f"{min(nus):g}"); put("NoiseTailCalHi", f"{max(nus):g}")
    ht = pd.read_csv(R / "noise_tails.csv").set_index(["site", "statistic"])
    res = pd.read_csv(R / "noise_tails_residuals.csv")
    ref = pd.read_csv(R / "noise_tails_reference.csv")
    k_cut = 3.0
    put("NoiseTailCut", f"{k_cut:g}")
    for site, tag in (("GRWY", "Plant"), ("VICT", "Hosp")):
        h, d = ht.loc[(site, "loo")], ht.loc[(site, "diff")]
        put(f"NoiseTailNu{tag}", f(h.nu, 1)); put(f"NoiseTailNu{tag}Lo", f(h.nu_lo90, 1))
        put(f"NoiseTailNu{tag}Hi", f(h.nu_hi90, 1)); put(f"NoiseTailNu{tag}Raw", f(h.nu_raw, 1))
        put(f"NoiseTailNu{tag}Diff", f(d.nu, 1)); put(f"NoiseTailDays{tag}", int(h.n))
        put(f"NoiseTailDays{tag}Diff", int(d.n))
        r = res[res.site == site].residual
        cut = k_cut * 1.4826 * (r - r.median()).abs().median()
        r = r.abs()
        e = ref[(ref.site == site) & (ref.kind == "exceedance")]
        put(f"NoiseTailBeyond{tag}", pct((r > cut).mean()))
        put(f"NoiseTailBeyond{tag}T", pct(np.interp(cut, e.x, e.t)))
        put(f"NoiseTailBeyond{tag}Normal", pct(np.interp(cut, e.x, e.normal)))


def crosssite() -> None:
    c = pd.read_csv(ROOT / "scenarios" / "odm" / "crosssite_correlation.csv")
    def row(a, b, t, d="all"):
        return c[(c.site_a == a) & (c.site_b == b) & (c.target == t) & (c.dates == d)].iloc[0]
    r = row("GRWY", "VICT", "nPMMoV", "same batch")
    put("XPMMoVSameRho", f(r.spearman)); put("XPMMoVSameLo", f(r.spearman_lo)); put("XPMMoVSameHi", f(r.spearman_hi))
    put("XPMMoVDiffRho", f(row("GRWY", "VICT", "nPMMoV", "different batch").spearman))
    put("XNOneRho", f(row("GRWY", "VICT", "covN1").spearman))
    plants = c[(c.site_a == "GRWY") & c.site_b.isin(["ADEL", "OXFO", "POTT", "VXHL"]) & (c.target == "nPMMoV")]
    put("XPMMoVPlantsLo", f(plants.spearman.min())); put("XPMMoVPlantsHi", f(plants.spearman.max()))
    d = pd.read_csv(ROOT / "scenarios" / "odm" / "hospital_dilution.csv").set_index("quantity")["value"]
    put("DilPairedDates", int(d["paired dates"])); put("DilRatio", f(d["C_h/C_p median"]))
    # The assumed hospital flows (Q_H_ASSUMED of scenarios/odm_crosssite.py), read from the result's row names.
    qh = sorted(float(m.group(1)) for q in d.index if (m := re.fullmatch(r"w median, Q_h=([\d.]+) \(ASSUMED\)", q)))
    lo, hi = f"{qh[0]:g}", f"{qh[-1]:g}"
    put("DilQhLo", thou(qh[0])); put("DilQhHi", thou(qh[-1]))
    put("DilWLo", f(100 * d[f"w median, Q_h={lo} (ASSUMED)"])); put("DilWHi", f(100 * d[f"w median, Q_h={hi} (ASSUMED)"]))
    put("DilShiftLo", f(100 * d[f"plant shift for VICT 95th-pct excursion, Q_h={lo}"], 1))
    put("DilShiftHi", f(100 * d[f"plant shift for VICT 95th-pct excursion, Q_h={hi}"], 1))
    put("DilExcursionFactor", f(np.exp(d["VICT residual 95th pct"]), 1))
    put("DilSlope", f(d["slope GRWY resid on VICT resid"])); put("DilSlopeLo", f(d["slope 95% lower"])); put("DilSlopeHi", f(d["slope 95% upper"]))


RULE_DAYS, RULE_MM = 4, 1  # the 4d_1mm rule of scenarios/dry_weather_flow.py


def tex(s: str) -> str:
    return (str(s).replace("\\", r"\textbackslash{}").replace("&", r"\&").replace("%", r"\%")
            .replace("_", r"\_").replace("#", r"\#"))


def tex_cited(s: str) -> str:
    """tex(), with each [@key] citation in the register turned into \\citep{key}."""
    return re.sub(r"\[@([A-Za-z0-9:\\_-]+)\]", lambda k: r"\citep{" + k.group(1).replace(r"\_", "_") + "}", tex(s))


def data_issues() -> None:
    # The register of London open-data issues (data/london_data_issues.csv), edited by hand as issues
    # are resolved; written to its own file because the rows are long.
    d = pd.read_csv(ROOT / "data" / "london_data_issues.csv", dtype=str).fillna("")
    rows = [" & ".join([r.id, tex(r.area), tex_cited(r.issue), tex_cited(r.resolution), r.status]) + r" \\"
            for r in d.itertuples()]
    (ROOT / "paper" / "generated_data_issues.tex").write_text(
        "% Auto-generated by paper/make_paper_values.py from data/london_data_issues.csv.\n"
        + "\n".join(rows) + "\n")
    put("DataIssues", len(d))
    for status in ("open", "provisional", "resolved"):
        put(f"DataIssues{status.capitalize()}", int((d.status == status).sum()))


def batch_eras() -> None:
    # Shared lab error by extraction-method era (scenarios/odm_batch_time.py).
    e = pd.read_csv(ROOT / "scenarios" / "odm" / "batch_time_eras.csv")
    sd = pd.read_csv(ROOT / "scenarios" / "odm" / "batch_time_era_sd.csv")
    def r(era, b, t, col="spearman", batch="same"):
        return e[(e.era == era) & (e.site_b == b) & (e.target == t) & (e.batch == batch)].iloc[0][col]
    post = e[e.era == "post-switch"].iloc[0]; rne = e[e.era == "RNeasy"].iloc[0]
    put("BatchRNeasyEnd", pd.Timestamp(rne.end).strftime("%-d %B %Y"))
    put("BatchSwitchDate", pd.Timestamp(post.start).strftime("%-d %B %Y"))
    for era, tag in (("RNeasy", "Rne"), ("post-switch", "Post")):
        for b, bt in (("VXHL", "Vx"), ("VICT", "Vict")):
            for t, tt in (("nPMMoV", "Pm"), ("covN1", "None")):
                put(f"Batch{tag}{bt}{tt}", f(r(era, b, t)))
                put(f"Batch{tag}{bt}{tt}N", int(r(era, b, t, "n")))
    put("BatchPostVictPmLo", f(r("post-switch", "VICT", "nPMMoV", "spearman_lo")))
    put("BatchPostVictPmHi", f(r("post-switch", "VICT", "nPMMoV", "spearman_hi")))
    put("BatchPostVictPmDiff", f(r("post-switch", "VICT", "nPMMoV", batch="different")))
    def s_(era, site, col):
        return sd[(sd.era == era) & (sd.site == site)].iloc[0][col]
    put("BatchGrwyPmRepRne", f(s_("RNeasy", "GRWY", "sd_biorep"))); put("BatchGrwyPmRepPost", f(s_("post-switch", "GRWY", "sd_biorep")))
    put("BatchGrwyPmDayRne", f(s_("RNeasy", "GRWY", "sd_resid"))); put("BatchGrwyPmDayPost", f(s_("post-switch", "GRWY", "sd_resid")))
    put("BatchVictPmDay", f(s_("post-switch", "VICT", "sd_resid")))


def localization() -> None:
    # Monte Carlo localization, adaptive sampling, and the noise sweep (scenarios/greenway_localization.py).
    fx = pd.read_csv(ROOT / "scenarios" / "greenway" / "localization_fixed.csv")
    def row(name):
        return fx[fx.plan == name].iloc[0]
    g = fx[fx.plan.str.startswith("greedy hot-spot")]
    last = g.iloc[-1]
    put("LocGreedyFullCorrect", pct(last.correct_mean, 0)); put("LocGreedyFullWorst", pct(last.correct_min, 0))
    put("LocGreedyFullWorstZone", last.worst_zone)
    put("LocGreedyFullTthree", pct(last.correct_mean_t3, 0)); put("LocGreedyFullTau", pct(last.correct_mean_tau, 0))
    ten = g[g.site_days == 10].iloc[0]
    put("LocGreedyTenCorrect", pct(ten.correct_mean, 0))
    n_sites = int(fx[fx.plan.str.startswith("all ")].distinct_sites.iloc[0])
    for n, tag in ((1, "One"), (3, "Three"), (7, "Seven"), (14, "Fourteen")):
        r = row(f"all {n_sites} sites, {n} days")
        put(f"LocAll{tag}Correct", pct(r.correct_mean, 0)); put(f"LocAll{tag}Worst", pct(r.correct_min, 0))
    put("LocAllSevenTthree", pct(row(f"all {n_sites} sites, 7 days").correct_mean_t3, 0))
    put("LocAllSevenTau", pct(row(f"all {n_sites} sites, 7 days").correct_mean_tau, 0))
    put("LocPlantCorrect", pct(row("plant, 7 days").correct_mean, 0)); put("LocInletsCorrect", pct(row("inlets, 7 days each").correct_mean, 0))
    put("LocChance", pct(1 / n_hypothesis_zones(), 0))  # one hypothesis per zone
    # Where wrong best guesses fall (localization_confusion_<plan>.csv, rows the hot zone, columns the zone
    # named): the share that name a zone next to the hot one on the drainage tree, directly upstream or
    # downstream of it, and the share of zone pairs that are such neighbours, the share expected if the
    # wrong guesses were spread evenly over the other zones.
    parent = propose_zones.zone_parents()
    def neighbours(i, j):
        return parent.get(i) == j or parent.get(j) == i
    def neighbour_share(plan):
        c = pd.read_csv(ROOT / "scenarios" / "greenway" / f"localization_confusion_{plan.replace(' ', '_').replace(',', '')}.csv",
                        index_col=0)
        wrong = [(c.at[i, j], neighbours(i, j)) for i in c.index for j in c.columns if i != j]
        return sum(v for v, nb in wrong if nb) / sum(v for v, _ in wrong), np.mean([nb for _, nb in wrong])
    sep_share, chance = neighbour_share(last.plan)
    put("ConfSepNeighbourPct", pct(sep_share, 0)); put("ConfNeighbourChancePct", pct(chance, 0))
    put("ConfAllSevenNeighbourPct", pct(neighbour_share(f"all {n_sites} sites, 7 days")[0], 0))
    put("SplitShareMinPct", pct(paper_figures.SPLIT_SHARE_MIN, 0))  # split arrows of fig_zone_tree.pdf
    # Adaptive campaigns with the robust posterior under the realistic truth (scenarios/greenway_adaptive.py).
    a = pd.read_csv(ROOT / "scenarios" / "greenway" / "localization_adaptive.csv").set_index("K")
    for K, tag in ((1, "One"), (2, "Two"), (4, "Four")):
        put(f"AdaptK{tag}SiteDays", int(a.loc[K, "site_days_median"])); put(f"AdaptK{tag}Days", int(a.loc[K, "days_median"]))
        put(f"AdaptK{tag}Correct", pct(a.loc[K, "correct"], 0)); put(f"AdaptK{tag}PNinety", int(a.loc[K, "site_days_p90"]))
        put(f"AdaptK{tag}Mean", int(round(a.loc[K, "site_days_mean"])))
        put(f"AdaptK{tag}GivenLoc", pct(a.loc[K, "correct_given_localized"], 0))
        put(f"AdaptK{tag}Inconclusive", pct(a.loc[K, "inconclusive"], 0))
    put("AdaptKTwoMinZone", pct(a.loc[2, "correct_min_zone"], 0))
    put("AdaptLevelSd", f"{ga.LEVEL_SD_STRESS:g}")
    # Adaptive campaigns with a two-day laboratory turnaround and fixed samplers
    # (scenarios/greenway_adaptive_lag.py): "lag" collects at chosen sites, "held" analyses held composites.
    put("LagTurnaround", gal.TURNAROUND)
    # Same-day version: a composite collected on day d is analyzed on day d + 1, so its result steers day d + 1 + TURNAROUND.
    put("LagSteerDay", 1 + gal.TURNAROUND)
    put("LagHold", gal.HOLD)
    lg = pd.read_csv(ROOT / "scenarios" / "greenway" / "localization_adaptive_lag.csv")
    for mode, mt in (("lag", "Lag"), ("held", "Held")):
        for K, tag in ((1, "One"), (2, "Two"), (4, "Four")):
            r = lg[(lg["mode"] == mode) & (lg.case == "realistic") & (lg.K == K)].iloc[0]
            put(f"{mt}K{tag}SiteDays", int(r.site_days_median)); put(f"{mt}K{tag}Days", int(r.days_median))
            put(f"{mt}K{tag}Correct", pct(r.correct, 0)); put(f"{mt}K{tag}PNinety", int(r.site_days_p90))
            put(f"{mt}K{tag}Mean", int(round(r.site_days_mean)))
            put(f"{mt}K{tag}GivenLoc", pct(r.correct_given_localized, 0))
            put(f"{mt}K{tag}Inconclusive", pct(r.inconclusive, 0))
            if K == 2:
                put(f"{mt}KTwoMinZone", pct(r.correct_min_zone, 0))
        r = lg[(lg["mode"] == mode) & (lg.case == "no hot spot")].iloc[0]
        put(f"{mt}NullFalse", pct(r.false_localization, 0))
        r = lg[(lg["mode"] == mode) & (lg.case == ga.LEVEL_CASE)].iloc[0]
        put(f"{mt}LevelCorrect", pct(r.correct, 0))
    # Held campaigns (K = 2) with the two-zone analysis (scenarios/greenway_two_hot.py --lag), and the
    # one-zone analysis with two hot zones in the truth (--compare, hot-spot factor 5).
    mh = pd.read_csv(ROOT / "scenarios" / "greenway" / "localization_adaptive_lag_multi.csv")
    mh = mh[(mh["mode"] == "held") & (mh.K == 2)].set_index("case")
    r = mh.loc["realistic"]
    put("MultiOneFirstCorrect", pct(r.first_correct, 0)); put("MultiOneFirstGivenNamed", pct(r.first_correct_given_named, 0))
    put("MultiOneFirstSiteDays", int(r.first_site_days_median)); put("MultiOneFirstDays", int(r.first_days_median))
    put("MultiOneConfirmed", pct(r.correct, 0))
    r = mh.loc["two hot zones"]
    put("MultiTwoFirstNamed", pct(r.first_named, 0)); put("MultiTwoFirstGivenNamed", pct(r.first_correct_given_named, 0))
    put("MultiTwoPair", pct(r.correct, 0))
    put("MultiNullFalse", pct(mh.loc["no hot spot"].false_localization, 0))
    oz = pd.read_csv(ROOT / "scenarios" / "greenway" / "localization_two_hot_onezone.csv")
    put("OneZoneTwoHotAlone", pct(oz[oz.kappa == 5].one_of_two_alone.iloc[0], 0))
    put("AdaptMaxDays", ga.MAX_DAYS)
    put("AdaptTau", f"{ga.TAU_A:g}")
    put("AdaptIRLSSteps", ga.IRLS_STEPS)
    put("AdaptNuPlant", f"{ga.NU_PLANT:g}"); put("AdaptNuUp", f"{ga.NU_UP:g}")
    put("AdaptHypotheses", n_hypothesis_zones() * len(ga.KAPPAS))
    nzh = n_hypothesis_zones()
    put("AdaptHypothesesTwo", (nzh + nzh * (nzh - 1) // 2) * len(ga.KAPPAS))
    put("AdaptNRep", gl.N_REP_ADAPT)
    put("AdaptNCampaigns", thou(gl.N_REP_ADAPT * n_hypothesis_zones()))  # campaigns per setting: N_REP_ADAPT per true zone
    st = pd.read_csv(ROOT / "scenarios" / "greenway" / "localization_adaptive_stress.csv")
    def s_(case, analysis="robust"):
        return st[(st.case == case) & (st.analysis == analysis)].iloc[0]
    put("AdaptNaiveRealCorrect", pct(s_("realistic", "naive").correct, 0))
    put("AdaptNaiveRealGivenLoc", pct(s_("realistic", "naive").correct_given_localized, 0))
    put("AdaptNaiveNullFalse", pct(s_("no hot spot", "naive").false_localization, 0))
    put("AdaptRobustNullFalse", pct(s_("no hot spot").false_localization, 0))
    put("AdaptRobustNullInconclusive", pct(s_("no hot spot").inconclusive, 0))
    put("AdaptNullHypNullFalse", pct(s_("no hot spot", "robust + null 0.5").false_localization, 0))
    put("AdaptNullHypCorrect", pct(s_("realistic", "robust + null 0.5").correct, 0))
    put("AdaptNullHypSiteDays", int(s_("realistic", "robust + null 0.5").site_days_median))
    put("AdaptIdealCorrect", pct(s_("ideal (Gaussian, no background)").correct, 0))
    put("AdaptIdealSiteDays", int(s_("ideal (Gaussian, no background)").site_days_median))
    put("AdaptLevelCorrect", pct(s_(ga.LEVEL_CASE).correct, 0))
    put("AdaptTauHalfCorrect", pct(s_("background 0.5").correct, 0))
    put("AdaptTwoHotCorrect", pct(s_("two hot zones").correct, 0))
    for k, tag in ((2, "Two"), (3, "Three"), (10, "Ten")):
        put(f"AdaptKappa{tag}Correct", pct(s_(f"hot-spot factor {k}").correct, 0))
    put("AdaptTOnlyGivenLoc", pct(s_("realistic", "t only").correct_given_localized, 0))
    put("AdaptBgOnlyGivenLoc", pct(s_("realistic", "background only").correct_given_localized, 0))
    fr = pd.read_csv(ROOT / "scenarios" / "greenway" / "localization_fixed_robust.csv")
    def f_(prefix, analysis):
        return fr[fr.plan.str.startswith(prefix) & (fr.analysis == analysis)].iloc[0]
    for prefix, tag in (("greedy", "Greedy"), (f"all {n_sites} sites, 3", "AllThree"),
                        (f"all {n_sites} sites, 7", "AllSeven"), (f"all {n_sites} sites, 14", "AllFourteen")):
        put(f"FixRob{tag}Correct", pct(f_(prefix, "robust").correct, 0))
        put(f"FixRob{tag}Confident", pct(f_(prefix, "robust").correct_confident, 0))
        put(f"FixNaiveReal{tag}Correct", pct(f_(prefix, "naive").correct, 0))
    sw = pd.read_csv(ROOT / "scenarios" / "greenway" / "localization_sigma_sweep.csv")
    up = sw[sw.noise.str.startswith("upstream")]  # upstream swept, plant at the measured ratio
    lo, hi = up.iloc[0], up[up.sigma_upstream == up.sigma_upstream.max()].iloc[0]
    put("SweepUpLo", f(lo.sigma_upstream)); put("SweepUpHi", f(hi.sigma_upstream))
    put("SweepGreedyLo", int(lo.greedy_all_pairs_site_days)); put("SweepGreedyHi", int(hi.greedy_all_pairs_site_days))
    put("SweepAdaptLo", int(lo.adaptive_K2_site_days_median)); put("SweepAdaptHi", int(hi.adaptive_K2_site_days_median))
    cl = sw[sw.noise.str.startswith("classical")].iloc[0]
    put("SweepClassicalGreedy", int(cl.greedy_all_pairs_site_days)); put("SweepClassicalAdapt", int(cl.adaptive_K2_site_days_median))
    inc = pd.read_csv(ROOT / "scenarios" / "greenway" / "localization_incidence.csv").iloc[0]
    put("IncMaxDiffPct", f(100 * inc.max_abs_W_minus_population, 1))
    # Where the largest difference lies, and the largest at every other site (the same W and
    # population-only shares as greenway_localization.py, part 4).
    sz = np.load(ROOT / "scenarios" / "greenway" / "sensitivities.npz", allow_pickle=True)
    zw = np.load(ROOT / "scenarios" / "robustness" / "zoning_W.npz", allow_pickle=True)
    key = next(k for k in zw.files if re.fullmatch(r"cur\d+\|current\d+\|split", k))
    s_all = list(sz["sites"])
    P = zw[key][[list(zw[f"sites|{key.split('|')[1]}"]).index(s) for s in s_all]]
    zn = [str(z) for z in zw[f"{key.split('|')[0]}|zones"]]  # the hypothesis zones ('rest', empty, left out)
    W = sz[f"W_{COMPOSITE}"][:, [list(sz["zones"]).index(z) for z in zn]]
    D = np.abs(W - P)
    i, j = np.unravel_index(D.argmax(), D.shape)
    assert abs(D[i, j] - inc.max_abs_W_minus_population) < 1e-4  # the CSV keeps 4 decimals
    put("IncMaxSite", s_all[i]); put("IncMaxZone", zn[j])
    put("IncMaxPopPct", f(100 * P[i, j], 1)); put("IncMaxWPct", f(100 * W[i, j], 1))
    put("IncNextDiffPct", f(100 * np.delete(D, i, axis=0).max(), 1))
    # The zone the site mostly drains, whose share the exception lowers.
    k = int(P[i].argmax())
    put("IncMaxOwnZone", zn[k]); put("IncMaxOwnWPct", f(100 * W[i, k], 1)); put("IncMaxOwnPopPct", f(100 * P[i, k], 1))
    put("IncGreedyPop", int(inc.greedy_all_pairs_site_days_population)); put("IncGreedyTransport", int(inc.greedy_all_pairs_site_days_transport))
    put("IncAllSevenPop", pct(inc.all7_correct_population, 0)); put("IncAllSevenTransport", pct(inc.all7_correct_transport, 0))


def robustness() -> None:
    # Robustness analyses of the SI (scenarios/robustness/), at the fitted noise except where stated.
    R = ROOT / "scenarios" / "robustness"
    sb = pd.read_csv(R / "obs_site_bias_greedy.csv")
    cur = sb[sb.sigma.str.startswith("N1 (")].set_index("sigma_b")
    put("RobBiasZero", int(cur.loc[0.0, "site_days"])); put("RobBiasOne", int(cur.loc[0.1, "site_days"]))
    put("RobBiasTwo", int(cur.loc[0.2, "site_days"]))
    put("RobBiasThreeReached", "no" if not bool(cur.loc[0.3, "reached_all_pairs"]) else "yes")
    put("RobBiasThree", int(cur.loc[0.3, "site_days"]))
    # The text gives all three as site-days to separate every pair, so each must reach it within the cap.
    assert cur.loc[[0.1, 0.2, 0.3], "reached_all_pairs"].astype(bool).all()
    lv = [f"{b:g}" for b in (0.1, 0.2, 0.3)]
    put("RobBiasLevelList", ", ".join(lv[:-1]) + ", and " + lv[-1])
    fl = pd.read_csv(R / "obs_site_bias.csv")
    fl = fl[fl.sigma.str.startswith("N1 (") & (fl.plan == f"all {count_sites()} x 1000 d")]
    put("RobFloorAllTwo", f(fl[(fl.bias_at == "all") & (fl.sigma_b == 0.2)].max_zone_sd.iloc[0])); put("RobFloorBiasTwo", "0.2")
    put("RobFloorUpTwo", f(fl[(fl.bias_at == "upstream") & (fl.sigma_b == 0.2)].max_zone_sd.iloc[0]))
    put("RobFloorAllThree", f(fl[(fl.bias_at == "all") & (fl.sigma_b == 0.3)].max_zone_sd.iloc[0]))
    tl = pd.read_csv(R / "obs_tlik_plans.csv")
    put("RobTlikGreedy", int(tl[tl.case.str.startswith("t3-likelihood") & tl.plan.str.startswith("greedy")].greedy_site_days_all_pairs.iloc[0]))
    put("RobLSGreedy", int(tl[tl.case.str.startswith("Gaussian LS analysis") & tl.plan.str.startswith("greedy")].greedy_site_days_all_pairs.iloc[0]))
    pk = pd.read_csv(R / "obs_panels_K_summary.csv")
    m3 = pk[pk.model.str.startswith("M3") & pk.model.str.endswith("0.98") & ~pk.design.str.contains("no reference")].set_index("K")
    put("RobPanelEightDays", int(m3.loc[8, "days_acc95"])); put("RobPanelFourDays", int(m3.loc[4, "days_acc95"]))
    put("RobPanelKHigh", 8); put("RobPanelKLow", 4); put("RobPanelAccPct", 95)  # the K and the accuracy of days_acc95
    m3f = pk[pk.model.str.startswith("M3") & pk.model.str.endswith("0.98") & pk.design.str.contains("no reference")].set_index("K")
    put("RobPanelEightDaysNoRef", int(m3f.loc[8, "days_acc95"])); put("RobPanelFourDaysNoRef", int(m3f.loc[4, "days_acc95"]))
    m3p = obs_panels.MODELS["M3 RW 0.1 + AR(1) zones phi 0.98"]
    sm, su, phi = m3p["sm"], m3p["su"], m3p["phi"]
    put("PanelLevelStep", f"{sm:g}"); put("PanelZoneStep", f"{su:g}"); put("PanelPhi", f"{phi:g}")
    put("PanelZoneSd", f(su / np.sqrt(1 - phi**2)))
    put("PanelMaxDays", obs_panels.T_MAX); put("PanelNMC", obs_panels.N_MC)
    put("RobBiasCap", obs_site_bias.GREEDY_CAP)
    ce = pd.read_csv(R / "obs_censoring.csv")
    c = ce[(ce.prevalence == 0.0005) & (ce.loq_gc_L == 1000) & (ce.plan == f"all {count_sites()} x 7 d")].iloc[0]
    put("RobCensPct", pct(c.p_censored_mc, 0)); put("RobCensTobit", pct(c.acc_tobit, 0)); put("RobCensSub", pct(c.acc_substitute, 0))
    put("RobCensPrev", f"{100 * 0.0005:.2f}")
    po = pd.read_csv(R / "obs_population.csv")
    a7 = po[po.plan == f"all {count_sites()} x 7 d"].set_index("tau")
    put("RobPopNone", pct(a7.loc["none", "acc_design_rule"], 0)); put("RobPopRob", pct(a7.loc["tau_rob = robust sd", "acc_design_rule"], 0))
    put("RobPopTau", f(a7.loc["tau_rob = robust sd", "tau_value"]))
    taus = a7.drop(index="none")
    put("RobPopTauLo", f(taus.tau_value.min())); put("RobPopTauHi", f(taus.tau_value.max()))
    put("RobPopTauRobust", f(a7.loc["tau_rob = robust sd", "tau_value"])); put("RobPopTauSd", f(a7.loc["tau_hi = sd", "tau_value"]))
    put("RobPopTauHalf", f(a7.loc["tau_lo = sd/sqrt2", "tau_value"]))
    put("RobPopAccLo", f(100 * taus.acc_design_rule.min(), 1)); put("RobPopAccHi", f(100 * taus.acc_design_rule.max(), 1))
    put("RobPopNoneOne", f(100 * a7.loc["none", "acc_design_rule"], 1))
    n_mc = obs_population.N_MC
    put("RobPopNMC", n_mc)
    p0 = a7.loc["none", "acc_design_rule"]
    se = np.sqrt(2 * p0 * (1 - p0) / (n_mc * n_hypothesis_zones()))  # SE of a difference of two shares
    put("RobPopSEPts", f(100 * se, 1))
    drop = p0 - taus.acc_design_rule  # by size of the error
    # The text says no size of the error has a detectable effect.
    if not (drop.abs() < 2 * se).all():
        print("WARNING: the population effect against 2 SE no longer matches the text of the SI")
    zr = pd.read_csv(R / "zoning_resolution.csv").set_index(["zoning", "sites"])
    # The current zoning and site set carry their counts in their names (zoning_common.current_names);
    # the macro names keep the tag "Thirteen" used by the manuscript.
    cz = plan_named(zr.index.get_level_values("zoning"), r"cur\d+")
    cs = plan_named(zr.index.get_level_values("sites"), r"current\d+")
    budget = 30  # site-days; the column correct_at_30 of zoning_resolution.csv
    put("ZoneResBudget", budget)
    for z, tag in (("n4", "Four"), ("n8", "Eight"), (cz, "Thirteen"), ("n20", "Twenty"), ("n26", "TwentySix")):
        put(f"ZoneRes{tag}", pct(zr.loc[(z, "large"), f"correct_at_{budget}"], 0))
    put("ZoneResThirteenCurrent", pct(zr.loc[(cz, cs), f"correct_at_{budget}"], 0))
    # Number of hypothesis zones in each zoning: the 'rest' nodes between the arriving sewers and the plant
    # hold no people and are not a hypothesis (zoning_build.REST_MIN).
    zsum = pd.read_csv(R / "zoning_summary.csv")
    nz = zsum[zsum.population > 0].groupby("zoning").zone.count()
    for z, tag in (("n4", "Four"), ("n8", "Eight"), (cz, "Thirteen"), ("n20", "Twenty"), ("n26", "TwentySix")):
        put(f"ZoneRes{tag}N", int(nz[z]))
    v = zr.loc[(cz, "large"), "site_days_90"]  # n/a when no budget on the grid reaches 90 %
    put("ZoneLargeNinety", "n/a" if pd.isna(v) else int(v))
    put("ZoneLargeCandidates", int(zr.loc[(cz, "large"), "candidates"]))
    sz = pd.read_csv(R / "zoning_subzone.csv")
    sub_days = 100
    put("SubZoneSiteDays", sub_days)
    sz = sz[(sz.zoning == cz) & (sz.sites == "large") & (sz.cluster == "da") & (sz.site_days == sub_days)].set_index("intensity")
    put("SubZoneHot", pct(sz.loc["x5", "correct_zone"], 0)); put("SubZoneLoad", pct(sz.loc["equal_load", "correct_zone"], 0))
    tk = pd.read_csv(R / "transport_sensitivity_k_plant.csv").set_index("k_per_day")
    put("DecayHighMinRatio", f(tk.loc[13.0, "plant_min_ratio"])); put("DecayHighMaxRatio", f(tk.loc[13.0, "plant_max_ratio"]))
    put("DecayOneMaxDiff", f(100 * tk.loc[1.2, "plant_max_abs_W_minus_pop"], 1)); put("DecayOneK", "1.2")
    # Greedy hot-spot site-days against the loss rate (transport_sensitivity.py).
    td = pd.read_csv(R / "transport_sensitivity_design.csv")
    td = td[td.case.str.startswith("k=")].copy()
    td["k"] = td.case.str[2:].astype(float)
    td = td.sort_values("k")
    put("DecayKLo", f"{td.k.min():g}"); put("DecayKHi", f"{td.k.max():g}")
    put("DecayGreedyAtKLo", int(td["greedy_hotspot:site_days"].iloc[0])); put("DecayGreedyAtKHi", int(td["greedy_hotspot:site_days"].iloc[-1]))
    sens = yaml.safe_load((ROOT / "config" / "params.yaml").read_text())["sensitivity"]
    swept = set(sens["k_RNA_ref_per_day"]) | set(sens["apparent_loss_k_per_day"])
    decay_rows = [(f"Loss rate {k:g}\\,d$^{{-1}}$" + ("" if k in swept else " (as modelled)"), sd)
                  for k, sd in zip(td.k, td["greedy_hotspot:site_days"])]
    ns = pd.read_csv(ROOT / "scenarios" / "odm" / "noise_scaling.csv")
    q = ns[(ns.period == "post") & (ns.kind != "Hospital") & (ns.target == "covN1") & (ns.method == "robust")].dropna(subset=["size_flow"])
    slope = np.polyfit(np.log(q.size_flow), np.log(q.sigma_diff), 1)[0]
    put("NoiseScaleSlope", f(slope)); put("NoiseScaleSites", len(q))
    oth = ns[(ns.period == "post") & ns.kind.str.contains("plant") & (ns.site != "GRWY")].site.unique()
    put("NoiseOtherPlants", len(oth))
    # SI summary table rows: assumption, site-days for all pairs at 2 sigma.
    rows = [("As designed (Gaussian, robust $\\sigma$)", cur.loc[0.0, "site_days"]),
            ("Student-$t$ likelihood analysis", tl[tl.case.str.startswith("t3-likelihood") & tl.plan.str.startswith("greedy")].greedy_site_days_all_pairs.iloc[0]),
            ("Persistent site bias of 0.1 (log scale)", cur.loc[0.1, "site_days"]),
            ("Persistent site bias of 0.2 (log scale)", cur.loc[0.2, "site_days"]),
            ("Gaussian least squares of $t_3$ errors", tl[tl.case.str.startswith("Gaussian LS analysis") & tl.plan.str.startswith("greedy")].greedy_site_days_all_pairs.iloc[0]),
            ("N1/PMMoV instead of flow-known N1", sb[sb.sigma.str.startswith("N1/PMMoV") & (sb.sigma_b == 0)].site_days.iloc[0])]
    rows += decay_rows
    put("RobTableRows", "\n".join(f"{a} & {int(b)} " + r"\\" for a, b in rows))


def equity() -> None:
    # Zone-size bounds of the ON-Marg zoning (the p-regions program), as written in its comparison.txt.
    cmp = (ROOT / "scenarios" / "equity" / "zoning_onm_material" / "comparison.txt").read_text()
    lo, hi = re.search(r"zone size ([\d.]+)%-([\d.]+)%", cmp).groups()
    put("AltZoneLoPct", lo); put("AltZoneHiPct", hi)
    # Equity of zone precision on ON-Marg 2021 (scenarios/equity/): precision by material-resources
    # deprivation, the minimax design, the ratio-constrained comparison, and the ON-Marg-based zoning.
    from scipy.stats import spearmanr
    E = ROOT / "scenarios" / "equity"
    dz = pd.read_csv(E / "da_zone_population.csv", index_col="da")
    zc = [c for c in dz.columns if c.startswith("Z") or c == "rest"]
    put("EqDAs", int((dz[zc].sum(axis=1) > 0).sum())); put("EqDAsSplit", int(((dz[zc] > 0).sum(axis=1) >= 2).sum()))
    zi = pd.read_csv(E / "zone_indices.csv", index_col=0)
    sp = pd.read_csv(E / "zone_spread_indices.csv", index_col="index")
    put("EqMatBetween", f(sp.loc["onm_material", "between_zone_sd"])); put("EqMatWithin", f(sp.loc["onm_material", "median_within_zone_sd"]))
    put("EqMatQFiveLo", pct(zi.onm_material_q5.min(), 0)); put("EqMatQFiveHi", pct(zi.onm_material_q5.max(), 0))
    # Zone SD of the first full-rank plan (the shared start of equity_minimax.py).
    zs = pd.read_csv(E / "minimax_zone_sd.csv", index_col="zone")
    sd0 = zs[first_full_rank(zs.columns)]
    for c, tag in (("onm_material", "Mat"), ("onm_age_labour", "Age"), ("onm_households", "House"), ("onm_racialized", "Race")):
        r = spearmanr(sd0, zi.loc[sd0.index, c])
        put(f"EqRho{tag}", f(r.statistic)); put(f"EqP{tag}", f(r.pvalue))
    # Two-sided p of each rho is from scipy's t approximation, t = rho*sqrt(df/(1-rho^2)), df = n - 2.
    put("EqRhoDf", len(sd0) - 2)
    # Zones with a site of their own: the zone's outlet site sees only that zone.
    d = np.load(ROOT / "scenarios" / "greenway" / "sensitivities.npz")
    W = pd.DataFrame(d[f"W_{COMPOSITE}"], index=d["sites"], columns=d["zones"])
    cut = pd.read_csv(ROOT / "scenarios" / "zones" / "zones_summary.csv", index_col="zone")["cut_node"]
    own = pd.Series({z: W.loc[cut[z], z] > OWN_SHARE for z in sd0.index})  # the complement of the pass-through zones
    put("EqOwnCount", int(own.sum())); put("EqDiffCount", int((~own).sum()))
    put("EqOwnSdLo", f(sd0[own].min())); put("EqOwnSdHi", f(sd0[own].max()))
    put("EqDiffSdLo", f(sd0[~own].min())); put("EqDiffSdHi", f(sd0[~own].max()))
    put("EqWorstZone", sd0.idxmax()); put("EqWorstBest", f(sd0.max() / sd0.min(), 1))
    put("EqOwnMat", f(zi.loc[own[own].index, "onm_material"].mean())); put("EqDiffMat", f(zi.loc[own[~own].index, "onm_material"].mean()))
    # Minimax against D_s, greedy from the same full-rank start.
    st = pd.read_csv(E / "minimax_steps.csv")
    ds, mm = (st[st.plan == p].set_index("site_days") for p in ("Ds", "minimax"))
    for t, tag in ((3, "Three"), (2, "Two")):
        put(f"EqSd{tag}Ds", int(ds[ds.max_sd <= t].index.min())); put(f"EqSd{tag}Mm", int(mm[mm.max_sd <= t].index.min()))
    put("EqSdOneHalfMm", int(mm[mm.max_sd <= 1.5].index.min())); put("EqDsMaxDays", int(ds.index.max()))
    # Equal-precision targets as factors (params.yaml design.equity_factors): zone SD <= ln(factor).
    for fac, tag in ((3, "Three"), (2, "Two")):
        put(f"EqFactor{tag}Sd", f(np.log(fac)))
        put(f"EqFactor{tag}Ds", thou(ds[ds.max_sd <= np.log(fac)].index.min()))
        put(f"EqFactor{tag}Mm", thou(mm[mm.max_sd <= np.log(fac)].index.min()))
    put("EqStart", int(ds.index.min()))
    assert REF_BUDGET in eq_alt.SNAPSHOTS and REF_BUDGET in ds.index
    put("EqRefBudget", REF_BUDGET)
    for n, tag in ((REF_BUDGET, "FortyFive"), (200, "TwoHundred")):
        put(f"EqWorstDs{tag}", f(ds.loc[n, "max_sd"])); put(f"EqWorstMm{tag}", f(mm.loc[n, "max_sd"]))
        put(f"EqBestDs{tag}", f(ds.loc[n, "min_sd"])); put(f"EqBestMm{tag}", f(mm.loc[n, "min_sd"]))
    ds_from, mm_from = 30, 45  # site-days from which each design's worst/best ratio has settled
    put("EqRatioDsFrom", ds_from); put("EqRatioMmFrom", mm_from)
    late = slice(mm_from, None)
    put("EqRatioDsLo", f(ds.loc[ds_from:, "ratio"].min(), 1)); put("EqRatioDsHi", f(ds.loc[ds_from:, "ratio"].max(), 1))
    put("EqRatioMmLo", f(mm.loc[late, "ratio"].min(), 1)); put("EqRatioMmHi", f(mm.loc[late, "ratio"].max(), 1))
    put("EqCIDsLo", f(ds.ci_material.min())); put("EqCIDsHi", f(ds.ci_material.max()))
    put("EqCIMmLo", f(mm.loc[late, "ci_material"].min())); put("EqCIMmHi", f(mm.loc[late, "ci_material"].max()))
    rx = pd.read_csv(E / "minimax_relaxed.csv").set_index("site_days")
    gap = (rx.greedy_max_sd / rx.relaxed_max_sd - 1).loc[REF_BUDGET:]
    put("EqRelaxGapLo", pct(gap.min(), 0)); put("EqRelaxGapHi", pct(gap.max(), 0))
    put("EqRelaxFortyFive", f(rx.loc[REF_BUDGET, "relaxed_max_sd"]))
    n0 = int(ds.index.min())  # the first full-rank plan, \EqStart
    put("EqRelaxFourteen", f(rx.loc[n0, "relaxed_max_sd"])); put("EqGreedyFourteen", f(rx.loc[n0, "greedy_max_sd"]))
    last = mm.loc[mm.index.max(), "plan_sites"]
    top = sorted(((int(m.group(2)), m.group(1)) for m in re.finditer(r"(\w+)x(\d+)", last)), reverse=True)[:3]
    put("EqMmTopSites", ", ".join(s for _, s in top)); put("EqMmTopDays", sum(n for n, _ in top))
    # Ratio-constrained comparison: no zone worse than R times the best.
    R_LIMIT = 2
    c2 = pd.read_csv(E / f"constrained_steps_r{R_LIMIT}.csv").set_index("site_days")
    feasible = c2[c2.feasible.astype(bool)]
    put("EqRTwoMaxDays", int(c2.index.max())); put("EqMmMaxDays", thou(mm.index.max()))
    # The bound may not be met within the budget at all; then the "first" macros say so rather than fail.
    put("EqRTwoReached", "true" if len(feasible) else "false")
    put("EqRTwoBestRatio", f((c2.max_sd / c2.min_sd).min(), 2))
    if len(feasible):
        first = feasible.index.min()
        put("EqRTwoFirst", int(first)); put("EqRTwoDsEquiv", int(ds[ds.Ds >= c2.loc[first, "Ds"]].index.min()))
    else:
        put("EqRTwoFirst", "not reached"); put("EqRTwoDsEquiv", "n/a")
    put("EqRTwoWorstTwoHundred", f(c2.loc[200, "max_sd"])); put("EqRTwoBestTwoHundred", f(c2.loc[200, "min_sd"]))
    c15 = pd.read_csv(E / "constrained_steps_r1.5.csv")
    assert not c15.feasible.astype(bool).any()  # the text says R = 1.5 is never reached
    # Equity-informed zoning: share of the person-level variance of material resources between zones.
    def zoning(folder):
        t = (E / folder / "comparison.txt").read_text()
        main = float(re.search(r"main trunk zoning: .*R\^2 = ([\d.]+)", t).group(1))
        m = re.search(r"indicator zoning .*?:\s+(\d+) zones \+ rest, R\^2 = ([\d.]+), zone means ([-\d.]+) to ([-\d.]+)", t)
        return main, int(m.group(1)), float(m.group(2)), float(m.group(4))
    mainr2, nz, r2, hi = zoning("zoning_onm_material")
    put("EqWithinMainPct", pct(1 - mainr2, 0)); put("EqRSqMain", f(mainr2)); put("EqRSqOnm", f(r2)); put("EqOnmZones", nz); put("EqOnmMaxMean", f(hi))
    put("EqRSqOnmThree", f(zoning("zoning_onm_material_lo0.03")[2])); put("EqRSqOnmTwo", f(zoning("zoning_onm_material_lo0.02")[2]))
    put("EqMainMaxMean", f(zi.onm_material.max()))
    # Student-dominated DAs (equity_students.py): flagged, not excluded.
    stu = pd.read_csv(E / "students.csv")
    fl = stu[stu.student.astype(bool)]
    put("EqStudentDAs", len(fl)); put("EqStudentPeople", thou(round(fl.people.sum(), -2)))
    put("EqStudentMedianShare", pct(stu.share_15_24.median(), 0))
    by = (fl.groupby("zone").people.sum() / stu.groupby("zone").people.sum()).dropna()
    put("EqStudentZone", by.idxmax()); put("EqStudentZoneShare", pct(by.max(), 0))
    wm = lambda x: np.average(x.onm_material.dropna(), weights=x.loc[x.onm_material.notna(), "people"])
    put("EqStudentMat", f(wm(fl))); put("EqOtherMat", f(wm(stu[~stu.student.astype(bool)])))
    put("EqStudentThresholdPct", pct(equity_students.THRESHOLD, 0))
    # Equal-precision targets (params.yaml design.equity_factors), the ratio limit of the comparison
    # design (the constrained_steps_r2.csv read above), and the population floor of the wider pool.
    fac = sorted(yaml.safe_load((ROOT / "config" / "params.yaml").read_text())["design"]["equity_factors"])
    put("EqTargetTight", f"{fac[0]:g}"); put("EqTargetLoose", f"{fac[-1]:g}")
    put("EqRatioTarget", R_LIMIT)
    put("EqPoolMinPop", thou(equity_candidates.POOL_MIN_POP))


def equity_alternatives() -> None:
    # Designs on the ON-Marg zoning and on the wider pool of candidate sites (equity_alternatives.py,
    # with greenway_sensitivities.py and greenway_design.py run on each case's folder).
    E = ROOT / "scenarios" / "equity"
    sm = pd.read_csv(E / "alternatives_summary.csv").set_index("case")
    rel = pd.read_csv(E / "alternatives_relaxed.csv").set_index(["case", "site_days"])
    folders = {"onmarg": E / "zoning_onm_material" / "greenway", "pool": E / "pool_min5000_flow" / "greenway"}
    for case, tag in (("onmarg", "Onm"), ("pool", "Pool")):
        if case not in sm.index:
            continue
        r = sm.loc[case]
        put(f"Alt{tag}Sites", int(r.sites)); put(f"Alt{tag}OwnZones", int(r.own_site_zones))
        put(f"Alt{tag}StartWorst", f(r.start_max_sd)); put(f"Alt{tag}StartBest", f(r.start_min_sd))
        put(f"Alt{tag}StartRatio", f(r.start_ratio, 1)); put(f"Alt{tag}StartWorstZone", r.start_worst_zone)
        put(f"Alt{tag}StartCI", f(r.start_ci)); put(f"Alt{tag}StartRho", f(r.start_rho)); put(f"Alt{tag}StartRhoP", f(r.start_rho_p, 2))
        put(f"Alt{tag}MmThree", int(r["minimax_days_sd_le_3"])); put(f"Alt{tag}DsThree", int(r["Ds_days_sd_le_3"]))
        put(f"Alt{tag}MmTwo", int(r["minimax_days_sd_le_2"]))
        for fac, ft in ((3, "Three"), (2, "Two")):
            for pl, pt in (("minimax", "Mm"), ("Ds", "Ds")):  # n/a when the greedy design never reaches the factor
                v = r[f"{pl}_days_factor_{fac}"]
                put(f"Alt{tag}{pt}Factor{ft}", "n/a" if pd.isna(v) else thou(v))
        for n, nt in ((REF_BUDGET, "FortyFive"), (100, "Hundred")):
            put(f"Alt{tag}Relax{nt}", f(rel.loc[(case, n), "relaxed_max_sd"]))
        h = pd.read_csv(folders[case] / "greedy_hotspot.csv")
        full = h[h["pairs_separable"] >= 1.0]
        put(f"Alt{tag}HotSiteDays", int(full.site_days.iloc[0]) if len(full) else "n/a")
        put(f"Alt{tag}HotSites", int(full.distinct_sites.iloc[0]) if len(full) else "n/a")
    k = pd.read_csv(E / "pool_min5000_flow" / "sites.csv")
    kept = k[k.kept.astype(bool)]
    put("PoolCandidates", len(k)); put("PoolKept", len(kept)); put("PoolDropped", int((~k.kept.astype(bool)).sum()))
    vc = kept.kind.value_counts()
    put("PoolPumps", int(vc.get("pump station", 0))); put("PoolFlowMonitors", int(vc.get("flow monitor", 0)))
    put("PoolOffRoad", int(vc.get("off-road maintenance hole", 0)))
    zsd0 = pd.read_csv(E / "alternatives_zone_sd.csv")
    put("PoolSeePct", pct(eq_alt.SEE_SHARE, 0))
    put("PoolFigSiteDays", paper_figures.POOL_FIG_SITE_DAYS)
    no80 = zsd0[(zsd0.case == "pool") & (zsd0.sites_80pct == 0)].zone.tolist()
    put("PoolNoEightyZones", " and ".join(no80) if len(no80) <= 2 else ", ".join(no80[:-1]) + ", and " + no80[-1])
    put("PoolNoEightyCount", len(no80))
    # The extra trunk site of the targeted search (equity_trunk_sites.py), its zone and the share of the zone it sees.
    best = (E / "best_trunk_site.txt").read_text().strip()
    ts = pd.read_csv(E / "trunk_sites.csv")
    tr = ts[ts.node.astype(str) == best].iloc[0]
    put("PoolTrunkSite", best); put("PoolTrunkZone", tr.target); put("PoolTrunkSharePct", pct(tr.pct_of_zone, 0))
    hp = pd.read_csv(folders["pool"] / "greedy_hotspot.csv")
    plan = re.findall(r"(\w+)x(\d+)", hp[hp.pairs_separable >= 1.0].iloc[0].plan)
    kinds = kept.set_index("node").kind
    rp = rel.loc[("pool", 100), "plan"]
    days = sorted(((float(d), n) for n, d in re.findall(r"(\w+) ([\d.]+)", rp)), reverse=True)[:2]
    put("PoolTopTwoSites", f"{days[0][1]} and {days[1][1]}"); put("PoolTopTwoPct", pct(sum(d for d, _ in days) / 100, 0))
    put("PoolHotNewSites", sum(1 for n, _ in plan if kinds.get(n) != "current"))
    m = sm.loc["main"]
    put("AltMainRelaxFortyFive", f(rel.loc[("main", REF_BUDGET), "relaxed_max_sd"])); put("AltMainRelaxHundred", f(rel.loc[("main", 100), "relaxed_max_sd"]))
    put("AltMainStartCI", f(m.start_ci))
    zsd = pd.read_csv(E / "alternatives_zone_sd.csv")
    o = zsd[zsd.case == "onmarg"].set_index("zone")
    top = o.onm_material.idxmax()
    put("AltOnmZones", int(sm.loc["onmarg", "zones"]))
    raw = pd.read_csv(E / "zoning_onm_material" / "zones_summary.csv").set_index("zone")
    put("AltOnmSmallPop", thou(round(raw.drop("rest", errors="ignore").population.min(), -2)))
    put("AltOnmTopZone", top); put("AltOnmTopScore", f(o.loc[top, "onm_material"])); put("AltOnmTopSd", f(o.loc[top, "start_sd"]))


def detection() -> None:
    # Absolute concentrations and the laboratory's limits (scenarios/greenway_detection.py, odm_levels.py).
    det = yaml.safe_load((ROOT / "config" / "params.yaml").read_text())["detection"]
    put("DetLOD", thou(det["slod_gc_L"])); put("DetLOQ", thou(det["sloq_gc_L"]))
    put("DetLODmL", f(det["slod_gc_L"] / 1000, 1)); put("DetLOQmL", f(det["sloq_gc_L"] / 1000, 1))
    # Settings of the simulation near the limits, read from greenway_detection.py.
    conc = [c for c in greenway_detection.PLANT_CONC if np.isfinite(c)]
    put("DetCpMin", thou(int(min(conc)))); put("DetCpMax", thou(int(max(conc))))
    put("DetNRep", greenway_detection.N_REP)
    put("DetLevelPriorSd", f"{greenway_detection.LEVEL_PRIOR_SD:g}")
    # The two shedding rates of the prevalence illustration (params.yaml sensitivity).
    s_lo, s_hi = sorted(float(v) for v in yaml.safe_load((ROOT / "config" / "params.yaml").read_text())["sensitivity"]["s_rna_gc_per_infected_day"])
    sci = lambda v: f"{v / 10 ** int(np.floor(np.log10(v))):g}\\times10^{{{int(np.floor(np.log10(v)))}}}"
    put("DetShedLow", sci(s_lo)); put("DetShedHigh", sci(s_hi)); put("DetShedRatio", thou(int(round(s_hi / s_lo))))
    G = ROOT / "scenarios" / "greenway"
    rho = pd.read_csv(G / "detection_sites.csv")["rho"]
    put("DetRhoLo", f(rho.min())); put("DetRhoHi", f(rho.max()))
    lv = pd.read_csv(ROOT / "scenarios" / "odm" / "n1_levels.csv").set_index("site")
    for site, tag in (("GRWY", "Plant"), ("VICT", "Hosp")):
        r = lv.loc[site]
        put(f"Det{tag}Dates", int(r.dates)); put(f"Det{tag}Quant", pct(r.share_quantified, 0))
        put(f"Det{tag}DNQ", pct(r.share_dnq, 0)); put(f"Det{tag}BelowLOD", pct(r.share_below_lod_reported + r.share_nd, 0))
        put(f"Det{tag}QFive", thou(round(r.q05, -2))); put(f"Det{tag}Median", thou(round(r.q50, -2)))
        put(f"Det{tag}QNinety", thou(round(r.q90, -3)))
    put("DetPlantND", pct(lv.loc["GRWY", "share_nd"], 0)); put("DetHospND", pct(lv.loc["VICT", "share_nd"], 0))
    d = pd.read_csv(G / "detection.csv")
    d["plant_conc"] = d.plant_conc.astype(float)
    tags = {300: "ThreeHundred", 600: "SixHundred", 1000: "Thousand", 2000: "TwoThousand",
            4000: "FourThousand", 8000: "EightThousand", 16000: "SixteenThousand", np.inf: "NoLimit"}
    plans = fixed_plans(d.plan)
    for plan, pt in plans.items():
        x = d[d.plan == plan].set_index("plant_conc")
        for c, ct in tags.items():
            put(f"Det{pt}{ct}Correct", pct(x.loc[c, "confident"], 0))
            if pt != "Adapt":
                put(f"Det{pt}{ct}Guess", pct(x.loc[c, "correct"], 0))
                put(f"Det{pt}{ct}ND", pct(x.loc[c, "share_nd"], 0))
                put(f"Det{pt}{ct}DNQ", pct(x.loc[c, "share_dnq"], 0))
            else:
                put(f"Det{pt}{ct}SiteDays", int(x.loc[c, "site_days_median"]))
    hi = d[(d.plan == "adaptive, held, K=2") & (d.plant_conc >= 2000) & np.isfinite(d.plant_conc)].confident
    put("DetAdaptHighLo", pct(hi.min(), 0)); put("DetAdaptHighHi", pct(hi.max(), 0))
    pv = pd.read_csv(G / "detection_prevalence.csv").set_index("plant_conc")
    for c, ct in tags.items():
        if np.isfinite(c):
            put(f"DetPrev{ct}", f(100 * pv.loc[c, "prevalence_at_s_2e8"], 2 if c < 1000 else 1))
            put(f"DetPrevHigh{ct}", f(100 * pv.loc[c, "prevalence_at_s_2e10"], 4 if c < 1000 else 3))
    # Counts written by greenway_detection.py: hypothesis evidences scored, and those that were not finite.
    cnt = pd.read_csv(G / "detection_counts.csv", index_col="item")["value"]
    put("DetHypothesesMillions", f(float(cnt["hypothesis_evaluations"]) / 1e6, 0))
    if pd.isna(cnt["nonfinite_evidences"]):
        print("detection_counts.csv has no non-finite count; rerun scenarios/greenway_detection.py")
        put("DetBadEvidences", r"\textbf{?}")
        put("DetEvidenceText", r"\textbf{?} were not finite and were given no weight")
    else:
        put("DetBadEvidences", int(cnt["nonfinite_evidences"]))
        nbad = int(cnt["nonfinite_evidences"])
        put("DetEvidenceText", "all were finite" if nbad == 0 else f"{nbad} were not finite and were given no weight")
    lq = G / "detection_loq_only.csv"
    if lq.exists():
        q = pd.read_csv(lq)
        q["plant_conc"] = q.plant_conc.astype(float)
        for plan, pt in plans.items():
            x = q[q.plan == plan].set_index("plant_conc")
            for c, ct in tags.items():
                if np.isfinite(c):
                    put(f"DetLoq{pt}{ct}Correct", pct(x.loc[c, "confident"], 0))


def kappa() -> None:
    # Localization against the hot-spot factor (greenway_adaptive_lag.py --kappa).
    k = pd.read_csv(ROOT / "scenarios" / "greenway" / "localization_kappa.csv")
    tags = {2.0: "Two", 3.0: "Three", 5.0: "Five", 7.0: "Seven", 10.0: "Ten"}
    plans = fixed_plans(k.plan)
    target = 0.8  # share of campaigns naming the right zone, interpolated on ln kappa
    for tau, tt in ((0.3, ""), (0.5, "Bg")):
        for plan, pt in plans.items():
            x = k[(k.plan == plan) & np.isclose(k.tau, tau)].set_index("kappa")
            for kv, kt in tags.items():
                put(f"Kappa{tt}{pt}{kt}Correct", pct(x.loc[kv, "correct"], 0))
                if pt == "Adapt":
                    put(f"Kappa{tt}{pt}{kt}SiteDays", f(x.loc[kv, "site_days_median"], 0))
                    put(f"Kappa{tt}{pt}{kt}Inconclusive", pct(x.loc[kv, "inconclusive"], 0))
                    put(f"Kappa{tt}{pt}{kt}GivenLoc", pct(x.loc[kv, "correct_given_localized"], 0))
                    put(f"Kappa{tt}{pt}{kt}Wrong", pct(x.loc[kv, "wrong_zone_named"], 0))
                else:
                    put(f"Kappa{tt}{pt}{kt}Guess", pct(x.loc[kv, "best_guess"], 0))
        a = k[(k.plan == "adaptive, held, K=2") & np.isclose(k.tau, tau)].sort_values("kappa")
        put(f"Kappa{tt}EightyPct", f(np.exp(np.interp(target, a.correct, np.log(a.kappa))), 1))
    put("KappaTargetPct", pct(target, 0))
    # Rise of the plant concentration when one zone sheds kappa times the others: 1 + (kappa - 1) w_z.
    d = np.load(ROOT / "scenarios" / "greenway" / "sensitivities.npz")
    sites = list(d["sites"])
    w = d[f"W_{COMPOSITE}"][sites.index("WT6011")]
    w = w[[str(z).startswith("Z") for z in d["zones"]]]  # the candidate hot zones (not "rest")
    kap = yaml.safe_load((ROOT / "config" / "params.yaml").read_text())["design"]["hot_spot_factor"]
    rise = 1 + (kap - 1) * w  # plant W row sums to 1 over all zones
    put("KappaPlantRiseLo", f(rise.min())); put("KappaPlantRiseHi", f(rise.max()))
    sp = yaml.safe_load((ROOT / "config" / "params.yaml").read_text())["noise"]["sigma_ln_plant"]
    put("KappaPlantRiseSigmaLo", f(np.log(rise.min()) / sp)); put("KappaPlantRiseSigmaHi", f(np.log(rise.max()) / sp))


def example() -> None:
    # One held-composite campaign recorded day by day (greenway_adaptive_lag.py --example).
    g = ROOT / "scenarios" / "greenway"
    P = pd.read_csv(g / "example_campaign_probs.csv").set_index("morning")
    an = pd.read_csv(g / "example_campaign_analyses.csv")
    col = next(c for c in an.columns if c.startswith("share_from_"))
    hot = col.removeprefix("share_from_")
    put("ExZone", hot); put("ExSiteDays", len(an)); put("ExNamedDay", int(P.index.max()))
    info = pd.read_csv(g / "example_campaign.csv", index_col="item")["value"]
    put("ExSeeds", int(info["seeds"])); put("ExSeedsNamed", int(info["seeds_named_right"]))
    p = P[hot].to_numpy()
    k = int(np.argmax(p[:-1] >= 0.9))  # first morning above 0.9, before the deciding one
    put("ExPeakDay", int(P.index[k])); put("ExPeak", pct(p[k:-1].max(), 0)); put("ExDip", pct(p[k:-1].min(), 0))
    rival = P.drop(columns=hot).max().idxmax()
    put("ExRivalZone", rival); put("ExRivalPeak", pct(P[rival].max(), 0))
    d = np.load(g / "sensitivities.npz")
    sites, zn = list(d["sites"]), [str(z) for z in d["zones"]]
    first = an[(an.lab_day == an.lab_day.min()) & (an.site != "WT6011")].site.tolist()
    for tag, site in zip(("One", "Two"), first):
        w = d[f"W_{COMPOSITE}"][sites.index(site)]
        seen = [zn[i] for i in np.nonzero(w > 0.02)[0]]
        put(f"ExFirstSite{tag}", site)
        put(f"ExFirstSite{tag}Zones", seen[0] if len(seen) == 1 else ", ".join(seen[:-1]) + " and " + seen[-1])
    up = an[an.site != "WT6011"]
    put("ExHotSharePct", pct((up[col] > 0.01).mean(), 0))
    top = up[up[col] > 0.01].site.value_counts().index[:2]
    for tag, site in zip(("One", "Two"), top):
        put(f"ExFocusSite{tag}", site); put(f"ExFocusSite{tag}Share", pct(up.loc[up.site == site, col].iloc[0], 0))
    # Section 3.4 describes these sites by role: the first two are sewers arriving at the plant, and the two
    # visited most are the hot zone's own outlet and the arriving sewer that carries it.
    roots = propose_zones.ROOTS
    assert len(first) == 2 and all(s in roots for s in first), (first, roots)
    assert up.loc[up.site == top[0], col].iloc[0] > 0.995 and top[1] in roots, list(top)


def inference() -> None:
    # Settings of the posterior and of the simulated fixed plans, read from the scripts that use them.
    put("AdaptStopPct", pct(ga.STOP, 0))
    put("AdaptStopOdds", f"{round(ga.STOP / (1 - ga.STOP), 1):g}")  # posterior odds at the stopping level, 19 at 95 %
    kap = [f"{k:g}" for k in ga.KAPPAS]
    put("AdaptKappaList", ", ".join(kap[:-1]) + ", and " + kap[-1])
    lk = [f"{k:g}" for k in gal.KAPPA_SWEEP]
    put("LagKappaList", ", ".join(lk[:-1]) + ", and " + lk[-1])
    put("AdaptIRLSSteps", ga.IRLS_STEPS)
    put("AdaptLevelPrecision", f"10^{{{int(round(np.log10(ga.LEVEL_PRECISION)))}}}")
    put("AdaptPTwoPct", pct(ga.P_TWO, 0))
    put("LocNRep", thou(gl.N_REP)); put("LocTau", f"{gl.TAU:g}")
    put("LocTNu", gl.T_DF)
    # Settings of the two greedy searches (greenway_design.py).
    put("GreedyBudgetPerSite", gd.GREEDY_DAYS_PER_SITE)
    put("GreedyRidge", f"10^{{{int(round(np.log10(gd.GREEDY_RIDGE)))}}}")
    put("GreedyHotCap", gd.HOT_CAP)


def worked_example() -> None:
    # The posterior of the campaign of fig_example_campaign.pdf split into its terms (greenway_worked_example.py).
    g = ROOT / "scenarios" / "greenway"
    info = pd.read_csv(g / "worked_example.csv", index_col="item")["value"]
    T = pd.read_csv(g / "worked_example_terms.csv")
    C = pd.read_csv(g / "worked_example_composites.csv")
    m1, m2, m3 = (int(float(info[k])) for k in ("morning_first", "morning_second", "morning_named"))
    put("WkMorningOne", m1); put("WkMorningTwo", m2); put("WkMorningNamed", m3)
    for tag, m in (("One", m1), ("Two", m2), ("Named", m3)):
        t = T[T.morning == m]
        put(f"WkComposites{tag}", int(t.composites.iloc[0]))
        put(f"WkLogdetSpread{tag}", f(t.half_logdet.max() - t.half_logdet.min(), 2))
    # The first morning: the zone whose probability falls most, the upstream composite that carries most of
    # that zone (it lies below the plant composite), and how that zone fits against the others.
    t1 = T[T.morning == m1].set_index("zone")
    shares = {r.site: dict((z, float(v)) for z, v in (s.split() for s in r.shares.split("; ")))
              for r in C.itertuples()}
    up = C[C.site != PLANT_NODE].set_index("site")
    low = t1.P_zone.drop("rest", errors="ignore").idxmin()
    site = max(up.index, key=lambda s: shares[s].get(low, 0))
    assert up.y_rel[site] < 0, "the worked example explains a zone made less likely by a low composite"
    put("WkLowZone", low); put("WkLowP", pct(t1.P_zone[low], 1))
    put("WkLowSite", site); put("WkLowSiteRel", f(up.y_rel[site], 2)); put("WkLowShare", f(shares[site][low], 2))
    put("WkLowMisfit", f(t1.misfit[low], 2))
    put("WkOtherMisfit", f(t1.misfit.drop([low, "rest"], errors="ignore").median(), 2))
    t3 = T[T.morning == m3].set_index("zone")
    hot = t3.P_zone.idxmax()
    put("WkHotZone", hot); put("WkHotP", pct(t3.P_zone.max(), 1)); put("WkHotKappa", f(t3.kappa[hot], 0))
    put("WkHotMisfit", f(t3.misfit[hot], 1)); put("WkNextMisfit", f(t3.misfit.drop(hot).min(), 1))
    rows = []
    for _, r in C.iterrows():
        sh = dict((z, float(v)) for z, v in (s.split() for s in r.shares.split("; ")))
        if len(sh) > 4:  # the plant: every zone, summarized
            zs = [v for z, v in sh.items() if z != "rest"]
            txt = f"each zone {f(min(zs), 2)}--{f(max(zs), 2)}"
            if sh.get("rest", 0) >= 0.005:
                txt += f", residual {f(sh['rest'], 2)}"
        else:
            txt = ", ".join(f"{'residual' if z == 'rest' else z} {f(v, 2)}" for z, v in sh.items())
        rows.append(f"{r.site} & ${f(r.y_rel, 2)}$ & {txt} \\\\")
    put("WkCompositeRows", "\n".join(rows))
    rows = []
    for z in t1.index:
        cells = [z if z != "rest" else "residual"]
        for t in (t1, T[T.morning == m2].set_index("zone"), t3):
            cells += [f(t.kappa[z], 0), f(t.misfit[z], 2), pct(t.P_zone[z], 1)]
        rows.append(" & ".join(cells) + r" \\")
    put("WkTermRows", "\n".join(rows))


def mismatch() -> None:
    # Reliability when the simulated truth departs from the analysis model (greenway_adaptive_lag.py
    # --mismatch and --mismatch-cautious): held campaigns with K = 2, the true background tau, hot-spot
    # factor kappa, and upstream site bias varied, analyzed with the assumed background (Mis) or with the
    # cautious one (MisC). Macro names: Mis[C]<kappa>Tau<tau>Bias<bias><metric>, tau and bias by tenths.
    g = ROOT / "scenarios" / "greenway"
    put("AdaptTauCautious", f"{ga.TAU_CAUTIOUS:g}")
    assert gal.MIS_REP == gl.N_REP_ADAPT, "the mismatch grid should use the common campaign count"
    put("MisRep", gal.MIS_REP)
    def grid(name):
        v = [f"{float(x):g}" for x in getattr(gal, name)]
        return ", ".join(v[:-1]) + ", and " + v[-1]
    taus, biases = list(gal.MIS_TAU), list(gal.MIS_BIAS)
    put("MisTauLow", f"{min(taus):g}"); put("MisTauHigh", f"{max(taus):g}")
    nz = [f"{b:g}" for b in biases if b > 0]
    put("MisBiasNonzero", ", ".join(nz[:-1]) + ", and " + nz[-1]); put("MisBiasMax", f"{max(biases):g}")
    put("MisTauList", grid("MIS_TAU")); put("MisKappaList", grid("MIS_KAPPA")); put("MisBiasList", grid("MIS_BIAS"))
    word = {2: "Two", 3: "Three", 5: "Five", 8: "Eight", 10: "Ten", 0: "Zero", 1: "One"}
    tables = {}
    for tag, fname in (("Mis", "localization_mismatch.csv"), ("MisC", "localization_mismatch_cautious.csv")):
        m = pd.read_csv(g / fname)
        tables[tag] = m.set_index(["tau", "kappa", "bias"])
        put(f"{tag}CorrectSEMax", pct(m.correct_se.max(), 1))
        put(f"{tag}GivenLocSEMax", pct(m.correct_given_localised_se.max(), 0))
        for _, r in m.iterrows():
            name = f"{tag}{word[int(r.kappa)]}Tau{word[int(round(10 * r.tau))]}Bias{word[int(round(10 * r.bias))]}"
            put(f"{name}Correct", pct(r.correct, 0)); put(f"{name}GivenLoc", pct(r.correct_given_localized, 0))
            put(f"{name}Inconclusive", pct(r.inconclusive, 0)); put(f"{name}SiteDays", int(np.floor(r.site_days_median + 0.5)))
    # SI table: every setting, both analyses.
    d, c = tables["Mis"], tables["MisC"]
    rows = []
    for (tau, kappa, bias) in sorted(d.index, key=lambda k: (k[1], k[0], k[2])):
        a, b = d.loc[(tau, kappa, bias)], c.loc[(tau, kappa, bias)]
        cells = [f"{kappa:g}", f"{tau:g}", f"{bias:g}"]
        for r in (a, b):
            cells += [pct(r.correct, 0), pct(r.correct_given_localized, 0), str(int(np.floor(r.site_days_median + 0.5)))]
        rows.append(" & ".join(cells) + r" \\" + (r"\addlinespace" if bias == d.index.get_level_values(2).max() else ""))
    put("MisTableRows", "\n".join(rows))


def adaptive_k() -> None:
    # Adaptive campaigns (one-zone analysis, realistic truth) against the number of upstream composites
    # analyzed each day, up to every upstream site (localization_adaptive*.csv, Fig. localization a and c).
    g = ROOT / "scenarios" / "greenway"
    ad = pd.read_csv(g / "localization_adaptive.csv").assign(mode="same day")
    lg = pd.read_csv(g / "localization_adaptive_lag.csv")
    d = pd.concat([ad, lg[lg.case == "realistic"]], ignore_index=True)
    d = d[d.case == "realistic"]
    kmax = int(d.K.max())
    put("KSweepList", ", ".join(str(int(k)) for k in sorted(d.K.unique())[:-1]) + f", and {kmax}")
    put("KSweepMax", kmax)
    hi = d[d.K >= 6].correct  # from six a day on, the share levels off
    put("KSweepCorrectLo", pct(hi.min(), 0)); put("KSweepCorrectHi", pct(hi.max(), 0))
    h = d[d["mode"] == "held"].set_index("K")
    kb = int(h.site_days_median.idxmin())
    put("KSweepHeldBestK", kb); put("KSweepHeldBestSiteDays", int(h.loc[kb, "site_days_median"]))
    put("KSweepHeldBestCorrect", pct(h.loc[kb, "correct"], 0))
    put("KSweepHeldMaxDays", int(h.loc[kmax, "days_median"]))
    put("KSweepHeldMaxSiteDays", int(h.loc[kmax, "site_days_median"]))
    put("KSweepHeldMaxCorrect", pct(h.loc[kmax, "correct"], 0))
    q = d[d["mode"] == "same day"].set_index("K")
    put("KSweepSameMaxDays", int(q.loc[kmax, "days_median"])); put("KSweepSameMaxSiteDays", int(q.loc[kmax, "site_days_median"]))
    lgk = d[d["mode"] == "lag"].set_index("K")  # delayed results, sites chosen without them (SI)
    put("KSweepLagMaxCorrect", pct(lgk.loc[kmax, "correct"], 0)); put("KSweepLagMaxDays", int(lgk.loc[kmax, "days_median"]))
    put("KSweepLagMaxSiteDays", int(lgk.loc[kmax, "site_days_median"]))
    put("KSweepLagFourSiteDays", int(lgk.loc[4, "site_days_median"]))


def two_zone() -> None:
    # The analysis that allows two hot zones (scenarios/greenway_two_hot.py), for SI Figs. of the two-zone
    # analysis. "First" is the first zone whose probability of being hot reaches the stopping level; a set
    # is right when it equals the true set of hot zones.
    g = ROOT / "scenarios" / "greenway"
    tau_a = ga.TAU_A
    k = pd.read_csv(g / "localization_kappa_multi.csv")
    k = k[k.plan.str.startswith("adaptive") & np.isclose(k.tau, tau_a)]
    for h, w in ((1, "One"), (2, "Two")):
        put(f"TwoKappaFirstFive{w}", pct(k[(k.hot_zones == h) & (k.kappa == 5)].first_correct.iloc[0], 0))
        put(f"TwoKappaSetTen{w}", pct(k[(k.hot_zones == h) & (k.kappa == 10)].correct.iloc[0], 0))
    s = pd.read_csv(g / "localization_adaptive_stress_multi.csv").set_index("case")
    put("TwoStressNullFalse", pct(s.loc["no hot spot"].false_localization, 1))
    put("TwoStressPairTen", pct(s.loc["two hot zones, factor 10"].correct, 0))
    info = pd.read_csv(g / "example_campaign_multi.csv", index_col="item")["value"]
    put("ExMultiZone", info["zone"]); put("ExMultiSeeds", int(info["seeds"]))
    put("ExMultiSeedsNamed", int(info["seeds_named_right"])); put("ExMultiSiteDays", int(float(info["site_days"])))
    put("ExMultiNamedDay", int(info["first_named_day"]) + 1)  # the morning the zone is first named
    m = pd.read_csv(g / "localization_mismatch_multi.csv")
    hi = m[(m.tau == m.tau.max()) & (m.bias == 0)].first_correct_given_named
    put("TwoMisTauMax", f"{m.tau.max():g}")
    put("TwoMisFirstHiLo", pct(hi.min(), 0)); put("TwoMisFirstHiHi", pct(hi.max(), 0))


def used_macros() -> set[str]:
    """The macros the paper uses: every control sequence in the hand-written .tex files of paper/ (the
    manuscript and the graphical abstract), and those used inside the values of these."""
    tex = "".join(f.read_text() for f in ROOT.joinpath("paper").rglob("*.tex")
                  if not f.name.startswith(("generated_", "ga_values")))
    used = set(re.findall(r"\\([A-Za-z]+)", tex))
    todo = list(used)
    while todo:
        for m in re.findall(r"\\([A-Za-z]+)", macros.get(todo.pop(), "")):
            if m not in used:
                used.add(m); todo.append(m)
    return used


def main() -> None:
    for step in (params, network, hydraulics, zones, transport, design, noise, crosssite, batch_eras, localization, robustness, data_issues, equity, equity_alternatives, detection, kappa, example, inference, worked_example, mismatch, two_zone, adaptive_k):
        step()
    used = used_macros()
    lines = ["% Auto-generated by paper/make_paper_values.py from the project's result files.",
             "% Do not edit by hand; rerun the script after rerunning an analysis."]
    lines += [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in macros.items() if k in used]
    OUT.write_text("\n".join(lines) + "\n")
    print(f"wrote {len(lines) - 2} macros to {OUT.relative_to(ROOT)} ({len(macros) - len(lines) + 2} computed but "
          "not used by the paper, left out)")


if __name__ == "__main__":
    main()
