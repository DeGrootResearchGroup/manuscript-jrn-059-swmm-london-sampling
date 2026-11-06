# 2021 Census data

Source: Statistics Canada, 2021 Census, through the CensusMapper API (`pycancensus` 0.2.0), fetched in November 2026 by `scenarios/census_fetch.py`. Statistics Canada Open Licence. A dissemination block is the smallest census area, usually one city block bounded by streets; a dissemination area (DA) is a group of neighbouring blocks with about 400 to 700 people.

## Dissemination blocks, City of London

- `blocks_2021_london.gpkg`, written by `python scenarios/census_fetch.py blocks` through swmmbuilder's `census_polygons` (a cache that `hydraulics/build_greenway.py` reads, so builds need no network access or key):
  - layer `polygons`: the 2,774 blocks of CSD 3539036 (the City of London), with `id`, `population`, and `parent` (the block's DA), high-resolution boundaries in EPSG:4326; total population 422,324; median 84 per block; 270 blocks have no one;
  - layer `area`: the area the blocks were kept for (the gravity pipes' footprint enlarged by `loading.block_nearest_max_m`, in EPSG:2958), with the provenance (source, dataset, regions, resolution, fetch date, and package versions; never the key).
- The build keeps the 2,711 blocks within `loading.block_nearest_max_m` of the gravity pipes. The other 63 (1,092 people) are farther from any pipe than a block can be allocated.

## Dissemination areas, Middlesex County

- `da_2021_cd3539.gpkg`, layer `da`:
  - the 715 DAs of CD 3539 (Middlesex County, which contains London), with high-resolution boundaries in EPSG:4326;
  - CensusMapper fields: `pop`, `dw` (dwellings), `hh` (households), `a` (area, km²), `q` (1 = data quality flag; 4 DAs have their population suppressed), and `v_CA21_1` (population, 2021);
  - total population 500,563; median 519 per DA. The largest DA, 35390727, has 15,367 people (a new subdivision).
- Refetching either file needs a free CensusMapper API key (censusmapper.ca), set in the environment variable `CENSUSMAPPER_API_KEY` or, on macOS, the Keychain item `censusmapper-api-key`; no key is stored in the repository.
- Greenway coverage: the catchment's network nodes fall in 309 DAs with 244,938 people in all. That count includes DAs only partly inside the catchment; the model allocates each DA's people among the nodes it covers.
