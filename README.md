# Which sewer samples can locate a neighbourhood outbreak? Identifiability and design of wastewater sampling plans on a city network

This repository holds the manuscript and the analysis code for the paper (C. T. DeGroot, A. P. R. Sherratt, and A. C. Ruiz Pardo, Western University). The paper builds a hydraulic model of the Greenway catchment in London, Ontario, from the City's open data. It runs a linear biomarker-transport operator on precomputed, time-varying dry-weather hydraulics, and uses the Fisher information of a sampling plan to ask:
- which neighbourhood contrasts a plan of sites, days, and composites identifies;
- how well it locates a hot spot;
- how evenly it estimates marginalized and other neighbourhoods.

The general-purpose libraries are separate repositories: [`aquakin`](https://github.com/DeGrootResearchGroup/aquakin) (kinetics and design) and `swmmbuilder` (open sewer data to SWMM). This repository contains only what is specific to the paper.

The repository is archived on Zenodo: [10.5281/zenodo.25307249](https://doi.org/10.5281/zenodo.25307249) (all versions).

## Repository layout

```
config/       params.yaml (every parameter, with its source), SWMM template, biomarker model
data/         inputs read by the code, each source documented in data/README.md
hydraulics/   network build (swmmbuilder), plant flows, diurnal pattern, SWMM run and summary
transport/    network container, topology checks, parcel transport operator, kinetics
scenarios/    zoning, sensitivities, designs, localization, noise, equity; outputs beside each script
              (scenarios/robustness/ holds the robustness analyses of the Supplementary Information)
figures/      figure scripts (paper_figures.py) and the basemap helpers
paper/        LaTeX manuscript, bibliography, generated values and tables, figure PDFs
tests/        mass conservation, analytic pipe cases, aquakin cross-check
make_all.py   runs the steps below in order
LICENSE            MIT licence (code)
LICENSE-CC-BY-4.0  CC BY 4.0 licence (manuscript, figures, results)
```

## Data

The analysis uses three kinds of data. `data/README.md` lists every input with its source and licence.

- **Public data.** Statistics Canada's 2021 Census boundaries and counts and Environment and Climate Change Canada's daily climate records are included. The City of London's open sewer, basemap, and zoning layers, the NRCan lidar elevation model, the Ontario Marginalization Index, and the Canadian Index of Multiple Deprivation are not included and are obtained from their providers under their own licences. Every number in the paper is reproduced without them, from the included network model and zone marginalization scores. They are needed to rebuild those two and to redraw the map figures.
- **Data derived in this study.** The network model, the population allocation, the daily Greenway plant flows, and the result files are included. The daily plant flows were extracted from the City's monthly operating summaries for the plant; the summaries themselves are not included.
- **Wastewater monitoring data.** The SARS-CoV-2 (N1 and N2) and PMMoV measurements of the 24 h composites at the Greenway plant, the Victoria Hospital sewershed, and the other plants used, with the flows recorded with them, come from the authors' monitoring program and are included as an extract (`data/odm/odm_measurements.csv` and `odm_flows.csv`), under CC BY 4.0. The program's workbook, which also holds contact records, is not included.

## Environment

Python 3.13 with the packages in `requirements.txt`, which pins `aquakin` and `swmmbuilder` to their 0.2.0 releases:

```bash
python3.13 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest tests
```

On macOS, the `swmm-toolkit` libraries may need an ad hoc signature before they load:

```bash
codesign --force --sign - .venv/lib/python3.13/site-packages/swmm/toolkit/{libomp,libswmm-output}.dylib
```

## Reproducing the paper

Every result file the paper uses is tracked, so the numbers, figures, and graphical abstract can be rebuilt
from them in a few minutes:

```bash
.venv/bin/python make_all.py
```

```bash
cd paper && latexmk -pdf main.tex
```

`make_all.py` runs, in order, every step from the hydraulic model to the figures. Each script's docstring
says what it reads, what it writes, and how long it takes.

```bash
.venv/bin/python make_all.py --list
```

To rerun analyses, name the first step (`--from NAME`), the steps themselves (`--only NAME ...`), or
`--all`. The order is:

1. **Data.** The plant's daily flows and the dry-weather reference flow (`hydraulics/plant_flows.py`,
   `scenarios/dry_weather_flow.py`). These need the plant's operating summaries and the monitoring workbook,
   which are not distributed.
2. **Hydraulic model.** Calibration of the infiltration and non-residential flow
   (`hydraulics/calibrate_loading.py --save`), the model build (`hydraulics/build_greenway.py`), the SWMM run
   (`hydraulics/run_swmm.py`, about 5 minutes), and its summary. The calibration and build need the City's
   layers and the elevation model; the model itself (`hydraulics/greenway/greenway.inp`) is tracked, so the
   SWMM run and everything after it can be rerun from the repository.
3. **Measurement noise** from the monitoring data (`scenarios/odm_*.py`, `scenarios/noise_scaling.py`; needs
   the monitoring workbook).
4. **Transport and design.** Representation fractions (`scenarios/greenway_sensitivities.py`) and the
   design (`scenarios/greenway_design.py`).
5. **Naming the hot zone.** Fixed plans and adaptive campaigns (`scenarios/greenway_localization.py`,
   `scenarios/greenway_adaptive_lag.py`), the worked example, and the detection limits
   (`scenarios/greenway_detection.py`, about 2 hours).
6. **Robustness analyses** (`scenarios/robustness/`).
7. **Equity** (`scenarios/equity/`; needs the marginalization indices and, unless cached, a CensusMapper
   key).
8. **Two hot zones** (`scenarios/greenway_two_hot.py`, about 24 hours in all).
9. **Numbers and figures** (`paper/make_paper_values.py`, `figures/paper_figures.py`,
   `paper/graphical_abstract/make_ga_graphics.py`).

Every simulation draws its random numbers from one project seed (`scenarios/common.py`), with a generator
per replicate, so a rerun gives the same numbers on any machine and with any number of worker processes.
