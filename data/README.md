# Data

Every input the code reads, with its source. Third-party data are used under their providers' licences. The files marked *not included* are not redistributed. They are needed to rebuild the network model and the zone marginalization scores, which are included, and to redraw the map figures. To do so, obtain each file from its provider and place it at the path given.

## Sewer network and basemap (City of London)

City of London Open Data, used under the City of London Open Data Terms of Use. Layers were downloaded in November 2026 through the City's ArcGIS REST services (GeoJSON).

| Path | Content | Notes |
|---|---|---|
| `Sewer_Pipes.geojson` | Sewer pipes | *Not included.* 55,716 pipes, 26,025 of them sanitary. Fields include `ConstructedStatus`, `StructureType` (SL, OVF, FM, IS), up- and downstream inventory types, and `LocationArea` (e.g. GRNWY). Node IDs in this layer have no leading zeros (OK329, not OK0329). |
| `Pumping_Stations.geojson` | Pumping stations | *Not included.* 50 stations (points with name and type); no capacity or operating data. |
| `Sewer_Outfalls.geojson` | Outfalls | *Not included.* 1,117 outfalls, 28 sanitary. |
| `Sewer_Other_Nodes.geojson` | Other network nodes | *Not included.* 2,614 caps, tees, chambers, and similar. |
| `Sewer_Manholes_SAN.geojson` | Sanitary maintenance holes (layer "Manholes", `OpenData_Environment/MapServer/2`, FlowType = 'SAN') | *Not included.* 23,763 points. Fields include LidElevation, Depth, DropStructures, Overflow, Weir, PipesIn/Out, Location, Verified, and FlowMonitor (36 flagged). The 25 LidElevation values below 150 m are implausible and treated as missing. |
| `basemap/single_line_roads.geojson` | "Single Line Roads" (`OpenData_Transportation/MapServer/7`) | *Not included.* 9,702 street centrelines. `basemap/street_classification.csv` decodes `StreetClassification` from the service's subtypes; its tier column is a styling choice. |
| `basemap/watercourses.geojson` | "Watercourses" (`OpenData_Environment/MapServer/8`) | *Not included.* 5,521 lines; the `Label` field is empty. |
| `basemap/water_edges.geojson` | "Water Edges" (`OpenData_BaseMaps/MapServer/50`) | *Not included.* 27,968 lines. `WaterEdgeType`: 1 stream centreline, 2 shoreline, 3 stream indefinite, 4 stream intermittent, 5 spillway, 6 construction line, 7 virtual shoreline, 8 virtual stream. |
| `basemap/water_polygons.geojson` | Derived by `figures/prepare_basemap.py` | Shorelines (types 2 and 7) buffered by 5 m, holes taken, and grown back by 5 m, which closes the breaks at bridges. |
| `Zoning_Areas.geojson` | City of London Open Data, zoning areas | *Not included.* `GeneralizedLandUse` identifies residential, commercial, institutional, and industrial areas for the population allocation and the non-residential flow. |
| `london_data_issues.csv` | This study | Gaps and inconsistencies found in the open sewer data, with how each was resolved in the model (tabulated in the paper's Supplementary Information). `[@key]` cites the entry `key` of `paper/references.bib`. |

## Ground elevation

| Path | Content | Notes |
|---|---|---|
| `elevation/greenway_dtm.tif` | Natural Resources Canada, High Resolution Digital Elevation Model (HRDEM), 1 m bare-earth (DTM) mosaic 8_1, vertical datum CGVD2013, EPSG:3979, read by `hydraulics/elevation_fetch.py` from the cloud-optimized GeoTIFF on NRCan's public storage. Open Government Licence – Canada. | *Not included* (about 560 MB). The rectangle around the Greenway catchment's nodes plus 100 m (17.1 x 18.0 km). The build compares the recorded rims with it and fills or replaces rims from it (`network.rims` in `config/params.yaml`). |

## Population and marginalization

| Path | Content | Notes |
|---|---|---|
| `census/blocks_2021_london.gpkg` | Statistics Canada, 2021 Census, dissemination blocks of the City of London (CSD 3539036), fetched through the CensusMapper API by `scenarios/census_fetch.py blocks` (swmmbuilder's `census_polygons`). Statistics Canada Open Licence. | Population by block; the population is allocated to the network from these. See `census/README.md`. |
| `census/da_2021_cd3539.gpkg` | Statistics Canada, 2021 Census, dissemination areas (DAs) of Middlesex County (CD 3539), fetched through the CensusMapper API by `scenarios/census_fetch.py`. Statistics Canada Open Licence. | See `census/README.md`. |
| `../scenarios/equity/indices/on_marg_2021/index-on-marg.xlsx` | 2021 Ontario Marginalization Index (ON-Marg), Public Health Ontario and St. Michael's Hospital, downloaded from publichealthontario.ca (Ontario Marginalization Index page) as an Excel workbook | *Not included.* DA scores in the sheet `DA_2021`. Read by `scenarios/equity/equity_indices.py`, which writes the zone scores in `scenarios/equity/zone_indices.csv` (included). |
| `../scenarios/equity/indices/cimd_2021/` | 2021 Canadian Index of Multiple Deprivation (CIMD), Statistics Canada, Ontario file `on_scores_quintiles_csv-eng.zip` | *Not included.* Read by `scenarios/equity/equity_indices.py`. |

## Plant flows and weather

| Path | Content | Notes |
|---|---|---|
| `plant/greenway_daily_mps.csv` | Daily Greenway plant flows, January 2022 to August 2024 (every day), extracted by `hydraulics/plant_flows.py` from the City of London's monthly operating summaries for the plant | The summaries themselves are not included. Columns: date, rain at the plant (mm), maximum and minimum flow rate, WIB, and daily total (10³ m³/d), the max/total and min/total ratios, and the dry-day flag. |
| `weather/londoncs_daily_2019.csv` … `_2024.csv` | Environment and Climate Change Canada, historical daily climate data, station LONDON CS (station ID 10999, climate ID 6144478). Open Government Licence – Canada. | Unmodified except for the file names. See `weather/README.md`. |

## Wastewater monitoring

`odm/` holds an extract of the SARS-CoV-2 and PMMoV measurements from the authors' monitoring program, recorded in the Ontario Data Model template: `odm_measurements.csv` and `odm_flows.csv`, released under CC BY 4.0. The workbook they come from is *not included*. See `odm/README.md`.
