"""Minimal reader for .xlsx and .xlsm workbooks, with the standard library's zipfile and XML parser and
no Excel package. Returns each sheet as a DataFrame of strings and numbers with the first row as the
header; cell values are read as stored (dates as Excel serial numbers, formulas as their last values).

Used for the monitoring workbook data/odm/OntarioDataTemplate_ODM1.xlsx (by scenarios/odm_extract.py) and the plant summaries in
data/plant/mps/ (neither distributed). A module, not run on its own; it writes nothing.

Use: from scenarios.read_xlsx import read_xlsx; sheets = read_xlsx(path, sheets=["sheet name"])
"""

import re
import zipfile
import xml.etree.ElementTree as ET

import pandas as pd

NS = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main",
      "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships"}


def _col(ref: str) -> int:
    n = 0
    for ch in re.match(r"[A-Z]+", ref).group():
        n = n * 26 + ord(ch) - 64
    return n - 1


def read_xlsx(path, sheets=None) -> dict[str, pd.DataFrame]:
    z = zipfile.ZipFile(path)
    shared = []
    if "xl/sharedStrings.xml" in z.namelist():
        for si in ET.fromstring(z.read("xl/sharedStrings.xml")).findall("m:si", NS):
            shared.append("".join(t.text or "" for t in si.iter(f"{{{NS['m']}}}t")))
    wb = ET.fromstring(z.read("xl/workbook.xml"))
    rels = ET.fromstring(z.read("xl/_rels/workbook.xml.rels"))
    target = {r.get("Id"): r.get("Target") for r in rels}
    out = {}
    for s in wb.find("m:sheets", NS):
        name = s.get("name")
        if sheets and name not in sheets:
            continue
        t = target[s.get(f"{{{NS['r']}}}id")].lstrip("/")
        t = t if t.startswith("xl/") else "xl/" + t
        rows = []
        for row in ET.fromstring(z.read(t)).iter(f"{{{NS['m']}}}row"):
            vals = {}
            for c in row.findall("m:c", NS):
                v = c.find("m:v", NS)
                kind = c.get("t")
                if v is not None and v.text is None:
                    val = None
                elif kind == "s" and v is not None:
                    val = shared[int(v.text)]
                elif kind == "inlineStr":
                    val = "".join(x.text or "" for x in c.iter(f"{{{NS['m']}}}t"))
                elif v is not None:
                    try:
                        val = float(v.text)
                    except (TypeError, ValueError):
                        val = v.text
                else:
                    val = None
                vals[_col(c.get("r"))] = val
            rows.append(vals)
        if not rows:
            out[name] = pd.DataFrame()
            continue
        width = max((max(r) for r in rows if r), default=-1) + 1
        grid = [[r.get(i) for i in range(width)] for r in rows]
        head = [str(h) if h is not None else f"col{i}" for i, h in enumerate(grid[0])]
        out[name] = pd.DataFrame(grid[1:], columns=head)
    return out
