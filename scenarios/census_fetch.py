"""2021 Census dissemination areas (DAs) for Middlesex County (CD 3539, which contains London) from
CensusMapper, with population (v_CA21_1) and boundaries.

A free CensusMapper API key (censusmapper.ca) is needed. It is read from the environment variable
CENSUSMAPPER_API_KEY, or else, on macOS, from the login Keychain item "censusmapper-api-key", stored with
    security add-generic-password -U -a "$USER" -s censusmapper-api-key -w '<key>'
No key is stored in the repository.

Output: data/census/da_2021_cd3539.gpkg (layer "da": DA id, population and other CensusMapper
fields, polygon geometry in EPSG:4326), plus a printed summary. The query cache is kept in
data/census/cache/.

Run: python scenarios/census_fetch.py
"""

import subprocess
from pathlib import Path

import pycancensus as pc

ROOT = Path(__file__).resolve().parents[1]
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


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    pc.set_cache_path(str(OUT / "cache"))
    g = pc.get_census(dataset="CA21", regions={"CD": ["3539"]}, vectors=VECTORS, level="DA",
                      geo_format="geopandas", resolution="high", api_key=api_key(), quiet=True)
    g.to_file(OUT / "da_2021_cd3539.gpkg", layer="da", driver="GPKG")
    print(f"{len(g)} DAs; columns: {list(g.columns)}")
    pop = [c for c in g.columns if c.startswith("v_CA21_1")]
    if pop:
        print(f"population total {g[pop[0]].sum():,.0f}; per DA median {g[pop[0]].median():.0f}")


if __name__ == "__main__":
    main()
