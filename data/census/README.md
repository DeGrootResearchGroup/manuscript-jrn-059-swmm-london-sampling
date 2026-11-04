# 2021 Census dissemination areas (DAs), Middlesex County

- Source: Statistics Canada, 2021 Census, through the CensusMapper API (`pycancensus` 0.2.0), fetched in November 2026 by `scenarios/census_fetch.py`. Statistics Canada Open Licence.
- `da_2021_cd3539.gpkg`, layer `da`:
  - the 715 DAs of CD 3539 (Middlesex County, which contains London), with high-resolution boundaries in EPSG:4326;
  - CensusMapper fields: `pop`, `dw` (dwellings), `hh` (households), `a` (area, km²), `q` (1 = data quality flag; 4 DAs have their population suppressed), and `v_CA21_1` (population, 2021);
  - total population 500,563; median 519 per DA. The largest DA, 35390727, has 15,367 people (a new subdivision).
- Refetching needs a free CensusMapper API key (censusmapper.ca), set in the environment variable `CENSUSMAPPER_API_KEY`; no key is stored in the repository.
- Greenway coverage: the catchment's network nodes fall in 309 DAs with 244,938 people in all. That count includes DAs only partly inside the catchment; the model allocates each DA's people among the nodes it covers.
