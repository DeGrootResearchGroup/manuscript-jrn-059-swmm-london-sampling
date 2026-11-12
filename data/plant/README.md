# Greenway plant flows

- `greenway_daily_mps.csv`: daily flows at the Greenway Wastewater Treatment Plant, January 2022 to August 2024, extracted by `hydraulics/plant_flows.py` from the City of London's monthly operating summaries for the plant.
  - Columns: date; rain at the plant (mm); maximum and minimum flow rate, WIB, and daily total (10³ m³/d); the max/total and min/total ratios; and the dry-day flag (four days with less than 1 mm at LONDON CS and no snow on the ground).
  - The maximum and minimum flow rates are instantaneous values from the plant's SCADA system, not hourly or daily averages (City of London answer, 2026-11-11). The model's outlet flow is reported every minute, so its daily minimum is comparable.
  - WIB is the flow metered at the south (Westminster) inlet; its share of the total rises from 2023 (data issue D34).
- The monthly summaries themselves are not included. `hydraulics/plant_flows.py` documents how the values were read from them, for anyone holding the summaries.
- Reading the `.xls` workbooks needs `xlrd`.
