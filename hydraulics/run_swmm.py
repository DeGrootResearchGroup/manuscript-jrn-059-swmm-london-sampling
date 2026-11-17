"""Run the Greenway SWMM model: hydraulics/greenway/greenway.inp to greenway.rpt and greenway.out.

The model is run with the SWMM 5.2.4 engine of swmm-toolkit 0.17.0 through pyswmm 2.2.0 (requirements.txt),
the engine that wrote the distributed report: three days of repeated dry-weather loading, dynamic-wave
routing, results every minute over days 2 and 3 (the options are in the [OPTIONS] section of the .inp).

Reads: hydraulics/greenway/greenway.inp (written by hydraulics/build_greenway.py).
Writes: greenway.rpt (the text report, about 5 MB) and greenway.out (the binary results, about 1.3 GB) in
hydraulics/greenway/, or in the folder given by --out. The binary output is not distributed; it is read by
hydraulics/run_summary.py, scenarios/greenway_sensitivities.py, and scenarios/greenway_travel_check.py, and
the report by scenarios/propose_zones.py and the zoning scripts (Link Flow Summary).

Run: python hydraulics/run_swmm.py [--out DIR]   (about 5 minutes with 4 free cores, the THREADS of the .inp;
35 minutes on a machine busy with other work)
Then: python hydraulics/run_summary.py DIR
"""

import argparse
import shutil
import sys
import time
from pathlib import Path

import pyswmm

ROOT = Path(__file__).resolve().parents[1]
INP = ROOT / "hydraulics" / "greenway" / "greenway.inp"
ENGINE = "5.2.4"  # the SWMM engine that wrote the distributed greenway.rpt


def main(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    inp = out / INP.name
    if inp.resolve() != INP.resolve():
        shutil.copyfile(INP, inp)  # SWMM writes its outputs beside the input
    t0 = time.time()
    with pyswmm.Simulation(str(inp), str(inp.with_suffix(".rpt")), str(inp.with_suffix(".out"))) as sim:
        if str(sim.engine_version) != ENGINE:
            print(f"SWMM engine {sim.engine_version}, not {ENGINE} as for the distributed report: "
                  "results may differ slightly", file=sys.stderr)
        for _ in sim:
            pass
    print(f"SWMM {ENGINE}: {inp.with_suffix('.rpt')} and {inp.with_suffix('.out')} written in "
          f"{(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=INP.parent, help="output folder (default hydraulics/greenway)")
    main(ap.parse_args().out)
