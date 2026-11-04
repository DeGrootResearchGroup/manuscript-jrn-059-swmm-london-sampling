"""Static vector basemap for study figures (decided 2026-11-02): filled water bodies, light-blue
watercourse lines, and roads styled by City street class. All layers are City of London open
data in `data/basemap/` (see data/README.md).

Usage:
    fig, ax = plt.subplots()
    layers = load_basemap()
    draw_basemap(ax, layers)          # then draw study layers on top
"""

from pathlib import Path

import geopandas as gpd
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
BASEMAP = ROOT / "data" / "basemap"
METRIC_CRS = 32617  # UTM 17N; all figures are drawn in metres

STYLE = {
    "water_fill": "#a9cfe8",
    "watercourse": "#a9cfe8",
    "road_major": "#c4c4c4",
    "road_minor": "#ebebeb",
    "background": "white",
}


def load_basemap() -> dict[str, gpd.GeoDataFrame]:
    tiers = pd.read_csv(BASEMAP / "street_classification.csv").set_index("code")["suggested_basemap_tier"]
    roads = gpd.read_file(BASEMAP / "single_line_roads.geojson").to_crs(METRIC_CRS)
    roads["tier"] = roads["StreetClassification"].map(tiers).fillna("minor")
    return {
        "water": gpd.read_file(BASEMAP / "water_polygons.geojson").to_crs(METRIC_CRS),
        "watercourses": gpd.read_file(BASEMAP / "watercourses.geojson").to_crs(METRIC_CRS),
        "roads_major": roads[roads["tier"] == "major"],
        "roads_minor": roads[roads["tier"] == "minor"],
    }


def draw_basemap(ax, layers: dict[str, gpd.GeoDataFrame], *, minor_roads: bool = True, scale: float = 1.0) -> None:
    """Draw the basemap beneath anything plotted afterwards. ``scale`` multiplies line widths
    (use < 1 for city-wide views, > 1 for zoomed panels)."""
    ax.set_facecolor(STYLE["background"])
    if minor_roads:
        layers["roads_minor"].plot(ax=ax, color=STYLE["road_minor"], linewidth=0.25 * scale, zorder=1)
    layers["roads_major"].plot(ax=ax, color=STYLE["road_major"], linewidth=0.7 * scale, zorder=2)
    layers["watercourses"].plot(ax=ax, color=STYLE["watercourse"], linewidth=0.5 * scale, zorder=3)
    layers["water"].plot(ax=ax, color=STYLE["water_fill"], linewidth=0, zorder=4)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel("")
    ax.set_ylabel("")
