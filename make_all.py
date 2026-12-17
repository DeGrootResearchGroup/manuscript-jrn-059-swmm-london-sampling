"""Rebuild the paper's results, numbers, and figures, in order.

    python make_all.py                 numbers, figures, and the graphical abstract from the tracked results
    python make_all.py --list          every step, in order, with its run time and what it needs
    python make_all.py --all           every step, from the hydraulic model to the figures
    python make_all.py --from NAME     every step from NAME on
    python make_all.py --only NAME ... only the named steps

Every result file the paper uses is tracked, so the default run recomputes every number from the repository
alone and takes a few minutes. Its figures and graphical_abstract steps also read the City's network and basemap layers, which are
not distributed, to draw the maps.
Rerunning an analysis needs the inputs of its step. Some of these are not distributed (the City's layers,
the monitoring workbook, the plant's operating summaries, the marginalization indices, and a CensusMapper
key; see data/README.md); a step whose inputs are missing stops the run and names them. The hydraulic model
(hydraulics/greenway/greenway.inp) is tracked, so everything from the SWMM run on can be rerun from the
repository alone, except the equity steps that read the indices. So can the monitoring steps after
odm_extract, which read its tracked extract (data/odm/odm_measurements.csv and odm_flows.csv).

Run times are those of one full run on a machine with 10 or more free cores, about 29 hours in all. The
longest steps are the two-zone analyses (greenway_two_hot.py, about 24 hours in all) and the detection limits
(about 2 hours).
"""

import argparse
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PY = sys.executable
OUT_FILE = "hydraulics/greenway/greenway.out"  # the SWMM binary results, written by run_swmm
EQ = "scenarios/equity"

CITY = [f"data/{f}.geojson" for f in (  # the layers hydraulics/greenway_data.load_network reads
    "Sewer_Pipes", "Sewer_Manholes_SAN", "Pumping_Stations", "Sewer_Outfalls", "Sewer_Other_Nodes")]
WATER_EDGES = ["data/basemap/water_edges.geojson"]
WATER = ["data/basemap/water_polygons.geojson"]  # derived from WATER_EDGES by the basemap step
BASEMAP = ["data/basemap/single_line_roads.geojson", "data/basemap/watercourses.geojson"] + WATER
ODM = ["data/odm/OntarioDataTemplate_ODM1.xlsx"]  # only for odm_extract; the analyses read its tracked extract
MPS = ["data/plant/mps"]
ELEVATION = ["data/elevation/greenway_dtm.tif"]
ONMARG = [f"{EQ}/indices/on_marg_2021/index-on-marg.xlsx"]
CIMD = [f"{EQ}/indices/cimd_2021/unz/on_scores_quintiles_EN.csv"]
SWMM_OUT = [OUT_FILE]


@dataclass
class Step:
    name: str
    args: list[str]
    minutes: float
    needs: list[str] = field(default_factory=list)  # inputs that are not tracked
    note: str = ""
    makes: list[str] = field(default_factory=list)  # untracked files the step writes for later steps


def py(script: str, *args: str) -> list[str]:
    return [PY, "-u", script, *args]


STEPS = [
    # Data
    Step("plant_flows", py("hydraulics/plant_flows.py"), 0.7, MPS, "plant daily flows (data/plant/greenway_daily_mps.csv)"),
    Step("odm_extract", py("scenarios/odm_extract.py"), 0.3, ODM,
         "monitoring measurements and flows (data/odm/odm_measurements.csv, odm_flows.csv)"),
    Step("dry_weather_flow", py("scenarios/dry_weather_flow.py"), 0.1, note="dry-weather reference flow"),
    Step("dry_weather_snow_check", py("scenarios/dry_weather_snow_check.py"), 0.1),
    # Hydraulic model
    Step("calibrate_loading", py("hydraulics/calibrate_loading.py", "/tmp/greenway_calibration", "--save"), 31,
         CITY + ELEVATION, "infiltration and non-residential flow (hydraulics/greenway/calibration.json)"),
    Step("build_greenway", py("hydraulics/build_greenway.py"), 0.4, CITY + ELEVATION, "hydraulics/greenway/greenway.inp"),
    Step("run_swmm", py("hydraulics/run_swmm.py"), 5, note="greenway.rpt and greenway.out (not tracked)",
         makes=SWMM_OUT),
    Step("run_summary", py("hydraulics/run_summary.py", "hydraulics/greenway"), 0.1, SWMM_OUT),
    Step("propose_zones", py("scenarios/propose_zones.py", "--fixed"), 0.1, CITY,
         note="checks that the zoning reproduces scenarios/zones/ (writes nothing)"),
    # Measurement noise
    Step("odm_noise", py("scenarios/odm_noise.py"), 0.2),
    Step("odm_crosssite", py("scenarios/odm_crosssite.py"), 0.2),
    Step("odm_batch_time", py("scenarios/odm_batch_time.py"), 0.2),
    Step("odm_levels", py("scenarios/odm_levels.py"), 0.1),
    Step("noise_scaling", py("scenarios/noise_scaling.py"), 2, note="heavy tails of the noise"),
    # Transport and design
    Step("sensitivities", py("scenarios/greenway_sensitivities.py", OUT_FILE), 1, SWMM_OUT,
         "representation fractions (scenarios/greenway/sensitivities.npz)"),
    Step("travel_check", py("scenarios/greenway_travel_check.py", OUT_FILE), 0.8, SWMM_OUT),
    Step("design", py("scenarios/greenway_design.py"), 0.1),
    # Naming the hot zone
    Step("localization", py("scenarios/greenway_localization.py"), 23),
    Step("lag", py("scenarios/greenway_adaptive_lag.py"), 7),
    Step("lag_kappa", py("scenarios/greenway_adaptive_lag.py", "--kappa"), 4),
    Step("lag_mismatch", py("scenarios/greenway_adaptive_lag.py", "--mismatch"), 21),
    Step("lag_mismatch_cautious", py("scenarios/greenway_adaptive_lag.py", "--mismatch-cautious"), 28),
    Step("lag_example", py("scenarios/greenway_adaptive_lag.py", "--example"), 0.1),
    Step("worked_example", py("scenarios/greenway_worked_example.py"), 0.1),
    # Detection limits
    Step("detection", py("scenarios/greenway_detection.py"), 63),
    Step("detection_loq_only", py("scenarios/greenway_detection.py", "--loq-only"), 61),
    Step("detection_laplace_check", py("scenarios/greenway_detection_laplace_check.py"), 2),
    # Robustness analyses of the SI
    Step("obs_tlik", py("scenarios/robustness/obs_tlik.py"), 0.1),
    Step("obs_site_bias", py("scenarios/robustness/obs_site_bias.py"), 0.1),
    Step("obs_censoring", py("scenarios/robustness/obs_censoring.py"), 0.2),
    Step("obs_population", py("scenarios/robustness/obs_population.py"), 0.2),
    Step("obs_bayes", py("scenarios/robustness/obs_bayes.py"), 0.1),
    Step("obs_panels", py("scenarios/robustness/obs_panels.py"), 0.1),
    Step("transport_sensitivity_build", py("scenarios/robustness/transport_sensitivity.py", "build", OUT_FILE,
                                           "/tmp/greenway_transport_sensitivity"), 1, SWMM_OUT),
    Step("transport_sensitivity", py("scenarios/robustness/transport_sensitivity.py", "analyze",
                                     "/tmp/greenway_transport_sensitivity"), 0.1),
    # Equity
    Step("equity_explore", py(f"{EQ}/equity_explore.py"), 0.2, CITY, "needs a CensusMapper key unless cached"),
    Step("equity_indices", py(f"{EQ}/equity_indices.py"), 0.1, ONMARG + CIMD),
    Step("equity_students", py(f"{EQ}/equity_students.py"), 0.1, ONMARG),
    Step("equity_minimax", py(f"{EQ}/equity_minimax.py"), 0.1),
    Step("equity_relax", py(f"{EQ}/equity_relax.py"), 0.1),
    Step("equity_constrained", py(f"{EQ}/equity_constrained.py"), 0.1),
    Step("equity_constrained_1.5", py(f"{EQ}/equity_constrained.py", "1.5"), 0.1),
    Step("equity_zoning", py(f"{EQ}/equity_zoning.py", "onm_material"), 0.2, CITY + ONMARG),
    Step("equity_zoning_0.03", py(f"{EQ}/equity_zoning.py", "onm_material", "0.03"), 0.2, CITY + ONMARG),
    Step("equity_zoning_0.02", py(f"{EQ}/equity_zoning.py", "onm_material", "0.02"), 1, CITY + ONMARG),
    # the zoning study compares the main and ON-Marg zonings
    Step("zoning_build", py("scenarios/robustness/zoning_build.py"), 0.9, CITY),
    Step("zoning_curves", py("scenarios/robustness/zoning_curves.py"), 0.5, CITY),
    Step("onmarg_sensitivities", py("scenarios/greenway_sensitivities.py", OUT_FILE, "--zones",
                                    f"{EQ}/zoning_onm_material", "--out", f"{EQ}/zoning_onm_material/greenway"),
         0.9, SWMM_OUT),
    Step("onmarg_design", py("scenarios/greenway_design.py", "--out", f"{EQ}/zoning_onm_material/greenway"), 0.1),
    Step("equity_candidates", py(f"{EQ}/equity_candidates.py"), 0.2, CITY),
    Step("equity_trunk_sites", py(f"{EQ}/equity_trunk_sites.py"), 0.3, CITY),
    Step("pool_sensitivities", py("scenarios/greenway_sensitivities.py", OUT_FILE, "--sites",
                                  f"{EQ}/pool_min5000/sites.txt", "--out", f"{EQ}/pool_min5000/greenway"),
         17, SWMM_OUT),
    Step("equity_pool_filter", py(f"{EQ}/equity_pool_filter.py"), 0.1),
    Step("pool_design", py("scenarios/greenway_design.py", "--out", f"{EQ}/pool_min5000_flow/greenway"), 0.2),
    Step("equity_alternatives", py(f"{EQ}/equity_alternatives.py"), 0.7),
    # Two hot zones (SI)
    Step("two_hot_stress", py("scenarios/greenway_two_hot.py", "--stress"), 168),
    Step("two_hot_lag", py("scenarios/greenway_two_hot.py", "--lag"), 233),
    Step("two_hot_kappa", py("scenarios/greenway_two_hot.py", "--kappa"), 229),
    Step("two_hot_mismatch", py("scenarios/greenway_two_hot.py", "--mismatch"), 830),
    Step("two_hot_compare", py("scenarios/greenway_two_hot.py", "--compare"), 2),
    Step("two_hot_example", py("scenarios/greenway_two_hot.py", "--example"), 2),
    # Numbers, figures, and the graphical abstract (the default run)
    Step("values", py("paper/make_paper_values.py"), 0.1, note="paper/generated_values.tex"),
    Step("basemap", py("figures/prepare_basemap.py"), 0.1, WATER_EDGES, makes=WATER),
    Step("figures", py("figures/paper_figures.py"), 2, CITY + BASEMAP, note="paper/figures/*.pdf"),
    Step("graphical_abstract", py("paper/graphical_abstract/make_ga_graphics.py"), 0.2, CITY + BASEMAP),
]
DEFAULT = ["values", "figures", "graphical_abstract"]


def missing(step: Step, made: set[str]) -> list[str]:
    return [p for p in step.needs if p not in made and not (ROOT / p).exists()]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--list", action="store_true", help="list the steps and exit")
    ap.add_argument("--all", action="store_true", help="run every step")
    ap.add_argument("--from", dest="start", metavar="NAME", help="run every step from NAME on")
    ap.add_argument("--only", nargs="+", metavar="NAME", help="run only these steps")
    a = ap.parse_args()
    names = [s.name for s in STEPS]
    for n in [a.start] * bool(a.start) + (a.only or []):
        if n not in names:
            sys.exit(f"no step named {n}; see python make_all.py --list")
    if a.list:
        for s in STEPS:
            need = f"  needs {', '.join(s.needs)}" if s.needs else ""
            print(f"{s.name:30s} {s.minutes:6.1f} min  {' '.join(s.args[2:])}{need}")
        print(f"{'all':30s} {sum(s.minutes for s in STEPS) / 60:6.1f} h")
        return
    if a.only:
        run = [s for s in STEPS if s.name in a.only]
    elif a.start:
        run = STEPS[names.index(a.start):]
    elif a.all:
        run = STEPS
    else:
        run = [s for s in STEPS if s.name in DEFAULT]
    made = set()
    for s in run:
        if gone := missing(s, made):
            sys.exit(f"step {s.name} needs {', '.join(gone)}, which is not distributed (see data/README.md)")
        made |= set(s.makes)
    for s in run:
        t0 = time.time()
        print(f"== {s.name}: {' '.join(s.args[2:])}", flush=True)
        if subprocess.run(s.args, cwd=ROOT).returncode:
            sys.exit(f"step {s.name} failed")
        print(f"== {s.name} done in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
