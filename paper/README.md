# Manuscript

- `main.tex`: the manuscript (`arxiv.sty` template).
- `make_paper_values.py` writes `generated_values.tex` and `generated_data_issues.tex`: every number and generated table in the manuscript comes from the project's result files through these macros, and none is typed into `main.tex`. To change a number, rerun the analysis that writes it, then this script, then rebuild.
- `references.bib`: the bibliography.
- `figures/`: the figure PDFs, written by `figures/paper_figures.py` and the other figure scripts.
- In the draft, values that rest on parameters still to be confirmed are wrapped in `\provisional{}` and print in red, and `\note{}` adds margin notes.

Build, from the repository root:

```bash
.venv/bin/python paper/make_paper_values.py
.venv/bin/python figures/paper_figures.py
cd paper && latexmk -pdf main.tex
```
