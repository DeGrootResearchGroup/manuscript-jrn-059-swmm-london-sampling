# Manuscript

- `main.tex`: the manuscript (`arxiv.sty` template).
- `make_paper_values.py` writes `generated_values.tex` and `generated_data_issues.tex`: every number and generated table in the manuscript comes from the project's result files through these macros, and none is typed into `main.tex`. To change a number, rerun the analysis that writes it, then this script, then rebuild.
- `references.bib`: the bibliography.
- `figures/`: the figure PDFs, written by `figures/paper_figures.py`.
- `graphical_abstract/`: the graphical abstract, a standalone document whose graphics and values `make_ga_graphics.py` writes.
- Values that rest on placeholder parameters (see `config/params.yaml`) are wrapped in `\provisional{}` in the source; they print as normal text, and the definition in `main.tex` shows how to print them in red.

Build, from the repository root:

```bash
.venv/bin/python make_all.py
cd paper && latexmk -pdf main.tex
```

The Supplementary Information is in the same document, after the paper's reference list. It starts on a new page with its own title block, page numbers (S1, S2, ...), and reference list, so the PDF can be split there for a journal that wants two files. The `bibunits` package makes the two reference lists, and latexmk runs bibtex on each (`bu1.aux` for the paper, `bu2.aux` for the SI). arXiv does not run bibtex, so upload `bu1.bbl` and `bu2.bbl` with `main.tex`.
