# Daily climate data, London, Ontario

Environment and Climate Change Canada, historical climate data, daily bulk CSV (`climate.weather.gc.ca/climate_data/bulk_data_e.html`, `timeframe=2`), downloaded in November 2026. Open Government Licence – Canada.

- Station: LONDON CS, station ID 10999, climate ID 6144478, 43.03 N, 81.15 W (London International Airport).
- Files: `londoncs_daily_2019.csv` to `londoncs_daily_2024.csv`, unmodified except for the file names.
- Why this station: LONDON A (station 50093, climate ID 6144473) and LONDON INT'L AIRPORT (station 4789, climate ID 6144475) report no precipitation for these years.
- Missing `Total Precip (mm)`:
  - 3 days in 2019, 4 in 2020, 5 in 2021, 32 in 2022, 47 in 2023, and 6 in 2024;
  - missing days are treated as unknown, never as dry.
- Used by `scenarios/dry_weather_flow.py`.
