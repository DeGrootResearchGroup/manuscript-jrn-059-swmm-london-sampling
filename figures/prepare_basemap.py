"""Derive filled water polygons from the City's Water Edges layer for the static basemap.

Shorelines (WaterEdgeType 2) and virtual shorelines (7) break at bridges, so polygonizing them
directly leaves most of the Thames unfilled. Instead: buffer the shoreline lines by GAP_M,
union them, take the enclosed holes (water bodies), and grow them back by GAP_M. Gaps up to
~2 × GAP_M close; polygons under MIN_AREA_M2 are dropped.

Reads: data/basemap/water_edges.geojson (City of London open data, not distributed; see data/README.md).
Output: data/basemap/water_polygons.geojson (EPSG:4326).
Run: python figures/prepare_basemap.py   (under a minute)
"""

import sys
from pathlib import Path

import geopandas as gpd
from shapely.geometry import Polygon
from shapely.ops import unary_union

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scenarios.common import METRIC_CRS  # noqa: E402

BASEMAP = ROOT / "data" / "basemap"
GAP_M = 5.0
MIN_AREA_M2 = 100.0


def water_polygons() -> gpd.GeoDataFrame:
    edges = gpd.read_file(BASEMAP / "water_edges.geojson").to_crs(METRIC_CRS)
    shore = edges[edges["WaterEdgeType"].isin([2, 7])].geometry
    merged = unary_union(list(shore.buffer(GAP_M)))
    parts = list(merged.geoms) if hasattr(merged, "geoms") else [merged]
    holes = [Polygon(ring) for part in parts for ring in part.interiors]
    water = gpd.GeoDataFrame(geometry=holes, crs=METRIC_CRS)
    water["geometry"] = water.buffer(GAP_M)
    water = water[water.area >= MIN_AREA_M2].copy()
    water["area_ha"] = water.area / 1e4
    return water.to_crs(4326)


if __name__ == "__main__":
    w = water_polygons()
    w.to_file(BASEMAP / "water_polygons.geojson", driver="GeoJSON")
    print(f"{len(w)} water polygons, {w['area_ha'].sum():.0f} ha; largest {w['area_ha'].max():.0f} ha")
