# Which sewer samples can locate a neighbourhood outbreak? Identifiability and design of wastewater sampling plans on a city network

This repository holds the manuscript and the analysis code for the paper (A. P. R. Sherratt and C. T. DeGroot, Western University). The paper builds a hydraulic model of the Greenway catchment in London, Ontario, from the City's open data. It runs a linear biomarker-transport operator on precomputed, time-varying dry-weather hydraulics, and uses the Fisher information of a sampling plan to ask:
- which neighbourhood contrasts a plan of sites, days, and composites identifies;
- how well it locates a hot spot;
- how evenly it estimates marginalized and other neighbourhoods.

The general-purpose libraries are separate repositories: [`aquakin`](https://github.com/DeGrootResearchGroup/aquakin) (kinetics and design) and `swmmbuilder` (open sewer data to SWMM). This repository contains only what is specific to the paper.

## Repository layout

```
config/       params.yaml (every parameter, with its source), SWMM template, biomarker model
data/         inputs read by the code, each source documented in data/README.md
hydraulics/   network build (swmmbuilder), plant flows, diurnal pattern, SWMM run and summary
transport/    network container, topology checks, parcel transport operator, kinetics
scenarios/    zoning, sensitivities, designs, localisation, noise, equity; outputs beside each script
figures/      figure scripts (paper_figures.py) and the basemap helpers
paper/        LaTeX manuscript, bibliography, generated values and tables, figure PDFs
tests/        mass conservation, analytic pipe cases, aquakin cross-check
LICENSE            MIT licence (code)
LICENSE-CC-BY-4.0  CC BY 4.0 licence (manuscript, figures, results)
```

## Data

The analysis uses three kinds of data. `data/README.md` lists every input with its source and licence.

- **Public data, obtained from the providers.** The City of London's open sewer and basemap layers, Statistics Canada's 2021 Census boundaries and counts, the Ontario Marginalization Index, and Environment and Climate Change Canada's daily climate records are available from their providers under their own licences. How they will be supplied with the release (a download script or an archived copy) is to be decided.
- **Data derived in this study.** The network model, the population allocation, the daily Greenway plant flows, and the result files are included. The daily plant flows were extracted from the City's monthly operating summaries for the plant; the summaries themselves are not included.
- **Wastewater monitoring data.** The SARS-CoV-2 and PMMoV measurements at the Greenway plant and the Victoria Hospital sewershed come from the authors' monitoring programme. Which of these data, and which files derived from them, will be released is to be decided.

## Environment

Python 3.13 with the packages in `requirements.txt` and `aquakin`:

```bash
python3.13 -m venv .venv
.venv/bin/pip install git+https://github.com/DeGrootResearchGroup/aquakin -r requirements.txt
.venv/bin/python -m pytest tests
```

On macOS, the `swmm-toolkit` libraries may need an ad hoc signature before they load:

```bash
codesign --force --sign - .venv/lib/python3.13/site-packages/swmm/toolkit/{libomp,libswmm-output}.dylib
```

## Building the paper

```bash
.venv/bin/python paper/make_paper_values.py   # generated_values.tex, generated_data_issues.tex
.venv/bin/python figures/paper_figures.py     # paper/figures/*.pdf
cd paper && latexmk -pdf main.tex
```
