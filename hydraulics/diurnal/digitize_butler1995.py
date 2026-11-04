"""Digitize the England per-capita discharge curve of Butler, Friedler & Gatt (1995), Fig. 1.

Source: Water Sci. Technol. 31(7):13-24, doi:10.2166/wst.1995.0190, p. 15, Fig. 1 ("Per capita
domestic wastewater discharge", L/100 head/10 min; survey of 28 households, south-east England,
1987). The PDF is a scan, so the page is rendered at 400 dpi and the solid curve traced column by
column, choosing among dark-pixel runs by dynamic programming (smallest vertical jumps). The legend
box is masked. Axis calibration comes from the tick marks: 0:00 at x = 580.5 px, 61.2 px per hour;
value 0 at y = 1056 px, 250 at y = 169.5 px.

Checks against the paper's own numbers: max/mean of the 10-min curve 3.47 (paper: 3.48, Table 1)
and daily volume 101.9 L/head/d (paper: 101, Table 2).

Writes hydraulics/diurnal/butler1995_england_trace.csv (the trace), butler1995_england_hourly.csv
(hourly means and unit-mean multipliers) and butler1995_overlay.png (trace on the scan, for checking).

Run: python hydraulics/diurnal/digitize_butler1995.py
"""

import subprocess
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
PDF = ROOT / "references" / "PDFs" / "49_Butler_1995_Characterising-quantity-quality-domestic-inflows.pdf"
OUT = Path(__file__).resolve().parent
X0, PXH = 580.5, 61.2
Y0, PXU = 1056.0, (1056 - 169.5) / 250
LEGEND_X, LEGEND_Y = (1575, 1965), (255, 475)


def figure() -> np.ndarray:
    with tempfile.TemporaryDirectory() as d:
        subprocess.run(["pdftoppm", "-f", "3", "-l", "3", "-r", "400", "-png", str(PDF), f"{d}/p"], check=True)
        im = Image.open(next(Path(d).glob("p*.png"))).convert("L")
    w, h = im.size
    return np.array(im.crop((0, int(h * 0.04), w, int(h * 0.47)))).astype(int)


def trace(im: np.ndarray):
    dark = im < 140
    xs = np.arange(584, 2047)
    cands = []
    for x in xs:
        col = dark[175:1052, x].copy()
        if LEGEND_X[0] <= x <= LEGEND_X[1]:
            col[LEGEND_Y[0] - 175:LEGEND_Y[1] - 175] = False
        rows = np.flatnonzero(col) + 175
        runs = np.split(rows, np.flatnonzero(np.diff(rows) > 1) + 1) if len(rows) else []
        cands.append([(r.mean(), len(r)) for r in runs if len(r)] or cands[-1])
    cost = np.array([abs(c[0] - (Y0 - 57 * PXU)) for c in cands[0]])
    back = []
    for prev, cur in zip(cands[:-1], cands[1:]):
        py = np.array([p[0] for p in prev]); cy = np.array([c[0] for c in cur])
        th = np.array([c[1] for c in cur])
        m = cost[:, None] + np.abs(cy[None, :] - py[:, None]) ** 1.5 / 3 + 2.0 / np.minimum(th, 6)[None, :]
        back.append(m.argmin(0)); cost = m.min(0)
    j = int(cost.argmin()); path = [j]
    for b in reversed(back):
        j = int(b[j]); path.append(j)
    ys = np.array([cands[i][k][0] for i, k in enumerate(reversed(path))])
    return xs, ys


def main() -> None:
    im = figure()
    xs, ys = trace(im)
    t, v = (xs - X0) / PXH, (Y0 - ys) / PXU
    np.savetxt(OUT / "butler1995_england_trace.csv", np.c_[t, v], delimiter=",", fmt="%.4f",
               header="hour,discharge_L_per_100head_per_10min", comments="")
    hourly = np.array([v[(t >= h) & (t < h + 1)].mean() for h in range(24)])
    mult = hourly / hourly.mean()
    np.savetxt(OUT / "butler1995_england_hourly.csv", np.c_[np.arange(24), hourly, mult], delimiter=",",
               fmt=["%d", "%.2f", "%.3f"], header="hour,mean_L_per_100head_per_10min,multiplier", comments="")
    print(f"daily volume {v.mean() * 144 / 100:.1f} L/head/d (paper 101); "
          f"10-min max/mean {v.max() / v.mean():.2f} (paper 3.48)")
    print("hourly multipliers:", np.round(mult, 3).tolist())
    rgb = np.stack([im] * 3, -1).astype(np.uint8)
    for x, y in zip(xs, ys):
        rgb[int(y) - 2:int(y) + 3, x] = [255, 0, 0]
    Image.fromarray(rgb).save(OUT / "butler1995_overlay.png")


if __name__ == "__main__":
    main()
