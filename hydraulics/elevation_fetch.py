"""The lidar ground over the Greenway catchment, for the rims of hydraulics/build_greenway.py.

Natural Resources Canada's High Resolution Digital Elevation Model (HRDEM), 1 m bare-earth (DTM)
mosaic 8_1, vertical datum CGVD2013, a cloud-optimized GeoTIFF read over HTTP (no account or key;
Open Government Licence - Canada). Only the rectangle around the catchment's nodes, plus 100 m, is
read (about 17 x 18 km, 9 bands of 2,048 rows) and written as a compressed GeoTIFF.

Reads: the network of hydraulics/greenway_data.py (for the catchment's extent) and the NRCan mosaic over HTTP.
Output: data/elevation/greenway_dtm.tif (about 560 MB; not distributed, see data/README.md).
Needs rasterio (requirements.txt).

Run: python hydraulics/elevation_fetch.py   (the time depends on the connection; it prints its progress)
"""

import sys
import time
from pathlib import Path

import rasterio
from rasterio.windows import Window, from_bounds

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import hydraulics.greenway_data as bg  # noqa: E402

URL = "https://canelevation-dem.s3.ca-central-1.amazonaws.com/hrdem-mosaic-1m/8_1-mosaic-1m-dtm.tif"
MARGIN_M = 100
BAND_ROWS = 2048


def main() -> None:
    out = ROOT / bg.PARAMS["network"]["rims"]["dem"]
    out.parent.mkdir(parents=True, exist_ok=True)
    net = bg.load_network(lambda m: None)
    points = net.nodes.loc[list(net.catchment(bg.OUTLET).nodes)].geometry
    env = dict(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", VSI_CACHE="TRUE", GDAL_HTTP_MAX_RETRY="4",
               GDAL_HTTP_RETRY_DELAY="2")
    with rasterio.Env(**env), rasterio.open(f"/vsicurl/{URL}") as src:
        xmin, ymin, xmax, ymax = points.to_crs(src.crs).total_bounds
        w = from_bounds(xmin - MARGIN_M, ymin - MARGIN_M, xmax + MARGIN_M, ymax + MARGIN_M,
                        src.transform).round_offsets().round_lengths()
        print(f"{w.width} x {w.height} cells of {src.res[0]:g} m, from {URL}", flush=True)
        profile = src.profile | dict(driver="GTiff", width=w.width, height=w.height,
                                     transform=src.window_transform(w), compress="deflate", predictor=3,
                                     tiled=True, blockxsize=512, blockysize=512)
        n = -(-w.height // BAND_ROWS)
        t0 = time.time()
        with rasterio.open(out, "w", **profile) as dst:
            for i in range(n):
                r0 = i * BAND_ROWS
                rows = min(BAND_ROWS, w.height - r0)
                dst.write(src.read(1, window=Window(w.col_off, w.row_off + r0, w.width, rows)), 1,
                          window=Window(0, r0, w.width, rows))
                done = time.time() - t0
                print(f"  band {i + 1}/{n}, {done:.0f} s elapsed, about {done / (i + 1) * (n - i - 1):.0f} s left",
                      flush=True)
    print(f"written to {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
