"""Extract of the monitoring measurements that the analyses use, written from the program's Ontario Data
Model workbook so that the workbook itself need not be distributed (it also holds the program's contact
records).

Writes (data/odm/):
- odm_measurements.csv: every 24 h time-proportional composite (collection cpTP24h) measured in gene copies
  per litre for SARS-CoV-2 N1 and N2 and PMMoV, at every site in the workbook. One row per qPCR result:
  sampleID, siteID, date (the end of the composite), analysisDate (as recorded, an Excel serial day; the
  laboratory did not record it before December 2022, when it is usually the sample date), assayMethodID
  (the RNA extraction method), type, index (the replicate within the sample), value, and qualityFlag (ND,
  not detected; UJ, estimated).
- odm_flows.csv: the daily flow recorded with the samples (sheet 8 - SiteMeasure, type wwFlow), one row
  per record as in the workbook: siteID, date, and value (m3/d).
Left out: the contact, reporter, and laboratory records, free-text notes, and the influenza and RSV targets,
which no analysis uses.

Every analysis reads these files through scenarios/odm_noise.load() and load_flows(), so this script is
needed only to remake the extract from the workbook.

Reads: data/odm/OntarioDataTemplate_ODM1.xlsx (not distributed).
Run: python scenarios/odm_extract.py   (under a minute)
"""

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scenarios.read_xlsx import read_xlsx  # noqa: E402

WORKBOOK = ROOT / "data" / "odm" / "OntarioDataTemplate_ODM1.xlsx"
MEASUREMENTS = ROOT / "data" / "odm" / "odm_measurements.csv"
FLOWS = ROOT / "data" / "odm" / "odm_flows.csv"
TARGETS = ("covN1", "covN2", "nPMMoV")
COLUMNS = ["sampleID", "siteID", "date", "analysisDate", "assayMethodID", "type", "index", "value", "qualityFlag"]


def _date(v):
    try:
        return pd.to_datetime(float(v), unit="D", origin="1899-12-30")
    except (TypeError, ValueError):
        return pd.to_datetime(v, errors="coerce")


def main() -> None:
    S = read_xlsx(WORKBOOK, sheets=["6 - Sample", "7 - WWMeasure", "8 - SiteMeasure"])
    sm, wm, st = S["6 - Sample"], S["7 - WWMeasure"], S["8 - SiteMeasure"]
    sm["date"] = sm["dateTimeEnd"].map(_date).fillna(sm["dateTime"].map(_date)).dt.normalize()
    w = wm.merge(sm[["sampleID", "siteID", "collection", "date"]], on="sampleID")
    w = w[(w["unit"] == "gcL") & (w["collection"] == "cpTP24h") & w["type"].isin(TARGETS)]
    w = w[COLUMNS].copy()
    w["date"] = w["date"].dt.strftime("%Y-%m-%d")
    w.to_csv(MEASUREMENTS, index=False)
    f = st[st["type"] == "wwFlow"].copy()
    f["date"] = f["dateTime"].map(_date).dt.normalize().dt.strftime("%Y-%m-%d")
    f[["siteID", "date", "value"]].to_csv(FLOWS, index=False)
    print(f"wrote {len(w)} measurements at {w['siteID'].nunique()} sites to {MEASUREMENTS.relative_to(ROOT)}, "
          f"and {len(f)} flow records to {FLOWS.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
