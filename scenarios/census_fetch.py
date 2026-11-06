"""2021 Census data from CensusMapper: the dissemination areas (DAs) of Middlesex County (CD 3539,
which contains London), with population (v_CA21_1) and boundaries, and the dissemination blocks of
the City of London (CSD 3539036) through swmmbuilder's census_polygons.

A free CensusMapper API key (censusmapper.ca) is needed. It is read from the environment variable
CENSUSMAPPER_API_KEY, or else, on macOS, from the login Keychain item "censusmapper-api-key", stored with
    security add-generic-password -U -a "$USER" -s censusmapper-api-key -w '<key>'
No key is stored in the repository.

Output:
- das: data/census/da_2021_cd3539.gpkg (layer "da": DA id, population and other CensusMapper fields,
  polygon geometry in EPSG:4326). The query cache is kept in data/census/cache/.
- blocks: data/census/blocks_2021_london.gpkg, the census_polygons cache that
  hydraulics/build_greenway.py reads (layer "polygons": every block fetched, with id, population,
  and parent, the block's DA; layer "area": the area they were kept for, with the provenance).

Run: python scenarios/census_fetch.py [das|blocks]   (both if none is named)
"""

import subprocess
import sys
from pathlib import Path

import pycancensus as pc

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "data" / "census"
VECTORS = ["v_CA21_1"]  # Population, 2021


def api_key() -> str:
    """The CensusMapper API key: the CENSUSMAPPER_API_KEY environment variable, or else, on macOS, the
    login Keychain item "censusmapper-api-key". No key is stored in the repository."""
    import os
    if os.environ.get("CENSUSMAPPER_API_KEY"):
        return os.environ["CENSUSMAPPER_API_KEY"]
    return subprocess.run(["security", "find-generic-password", "-a", subprocess.getoutput("whoami"),
                           "-s", "censusmapper-api-key", "-w"], check=True, capture_output=True,
                          text=True).stdout.strip()


def das() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    pc.set_cache_path(str(OUT / "cache"))
    g = pc.get_census(dataset="CA21", regions={"CD": ["3539"]}, vectors=VECTORS, level="DA",
                      geo_format="geopandas", resolution="high", api_key=api_key(), quiet=True)
    g.to_file(OUT / "da_2021_cd3539.gpkg", layer="da", driver="GPKG")
    print(f"{len(g)} DAs; columns: {list(g.columns)}")
    pop = [c for c in g.columns if c.startswith("v_CA21_1")]
    if pop:
        print(f"population total {g[pop[0]].sum():,.0f}; per DA median {g[pop[0]].median():.0f}")


def blocks() -> None:
    import hydraulics.build_greenway as bg
    net = bg.load_network(lambda m: None)
    db = bg.census_blocks(net, refresh=True, api_key=api_key())
    print(f"{len(db)} blocks kept near the pipes; population {db['population'].sum():,.0f}; "
          f"written to {bg.BLOCKS_CACHE.relative_to(ROOT)}")


if __name__ == "__main__":
    which = sys.argv[1:] or ["das", "blocks"]
    for name in which:
        {"das": das, "blocks": blocks}[name]()
