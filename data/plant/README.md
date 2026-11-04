# Greenway plant flows

- `greenway_daily_mps.csv`: daily flows at the Greenway Wastewater Treatment Plant, January 2022 to December 2023, extracted by `hydraulics/plant_flows.py` from the City of London's monthly operating summaries for the plant.
  - Columns: date; rain at the plant (mm); maximum and minimum flow rate, WIB, and daily total (10³ m³/d); the max/total and min/total ratios; and the dry-day flag (four days with less than 1 mm at LONDON CS and no snow on the ground).
  - April 2022 has no flow values.
- The monthly summaries themselves are not included. `hydraulics/plant_flows.py` documents how the values were read from them, for anyone holding the summaries.
- Reading the `.xls` workbooks needs `xlrd`.
