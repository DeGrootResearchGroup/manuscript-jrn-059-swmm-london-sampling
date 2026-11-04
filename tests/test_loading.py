"""Dry-weather loading: non-residential allocation, hourly time series, patterns, and calibration."""

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from shapely.geometry import LineString, box

from hydraulics import build_greenway as bg
from hydraulics.calibrate_loading import solve_totals


def test_patterns_unit_mean_and_night_levels():
    pats = bg.PARAMS["loading"]["nonresidential"]["patterns"]
    assert set(pats) == set(bg.NONRES_USES)
    night = {}
    for use, x in pats.items():
        x = np.asarray(x)
        assert len(x) == 24 and (x > 0).all()
        assert x.mean() == pytest.approx(1.0, abs=1e-3)
        night[use] = x[2:5].mean()
    # Night (02:00-05:00) levels stated in params.yaml.
    assert night["COMMERCIAL"] == pytest.approx(0.10, abs=0.01)
    assert night["INSTITUTIONAL"] == pytest.approx(0.25, abs=0.01)
    assert night["INDUSTRIAL"] == pytest.approx(0.20, abs=0.01)


def test_hourly_timeseries_is_a_repeating_step():
    pattern = np.arange(24) / 10 + 0.5
    rows = [r.split() for r in bg._hourly_timeseries("TS", pattern, 3).splitlines()]
    assert len(rows) == 2 * 24 * 3 + 1
    t = np.array([float(r[1]) for r in rows])
    v = np.array([float(r[2]) for r in rows])
    assert (np.diff(t) > 0).all()
    assert t[0] == 0.0 and t[-2] == pytest.approx(71 + 59 / 60, abs=1e-3) and t[-1] == 72.0
    # Both points of hour h carry pattern[h], on every day; the closing point repeats hour 0.
    assert np.allclose(v[:-1], np.repeat(np.tile(pattern, 3), 2), atol=1e-4)
    assert v[-1] == pytest.approx(pattern[0], abs=1e-4)


@pytest.fixture
def toy(tmp_path, monkeypatch):
    """Commercial 1 ha and industrial 2 ha zones and a residential zone, each crossed by pipes."""
    zones = gpd.GeoDataFrame(
        {"GeneralizedLandUse": ["COMMERCIAL", "INDUSTRIAL", "RESIDENTIAL"]},
        geometry=[box(0, 0, 100, 100), box(100, 0, 300, 100), box(300, 0, 400, 100)], crs="EPSG:2958")
    path = tmp_path / "zones.geojson"
    zones.to_file(path)
    cfg = dict(bg.PARAMS["loading"]["nonresidential"], zoning=str(path))
    monkeypatch.setitem(bg.PARAMS["loading"], "nonresidential", cfg)
    pipes = gpd.GeoDataFrame(
        {"pipe": ["p1", "p2", "p3", "p4"]},
        geometry=[LineString([(10, 50), (40, 50)]), LineString([(110, 50), (200, 50)]),
                  LineString([(210, 50), (240, 50)]), LineString([(310, 50), (390, 50)])],
        crs="EPSG:2958").set_index("pipe")
    grav = pd.DataFrame({"pipe": pipes.index, "up": ["n1", "n2", "n3", "n4"],
                         "length": pipes.geometry.length.to_numpy()})
    return grav, pipes, box(0, 0, 400, 100)


def test_nonresidential_allocation(toy):
    grav, pipes, fp = toy
    by_node, polys = bg.nonresidential_loading(grav, pipes, fp, total_L_s=10.0)
    assert by_node.to_numpy().sum() == pytest.approx(10.0)
    assert "n4" not in by_node.index  # residential zone: no non-residential flow
    w = bg.PARAMS["loading"]["nonresidential"]["weights_L_ha_day"]
    com, ind = 1.0 * w["COMMERCIAL"], 2.0 * w["INDUSTRIAL"]
    assert by_node.loc["n1", "COMMERCIAL"] == pytest.approx(10.0 * com / (com + ind))
    # Within the industrial zone the flow is shared by pipe length (90 m and 30 m).
    q_ind = 10.0 * ind / (com + ind)
    assert by_node.loc["n2", "INDUSTRIAL"] == pytest.approx(q_ind * 90 / 120)
    assert by_node.loc["n3", "INDUSTRIAL"] == pytest.approx(q_ind * 30 / 120)


def test_nonresidential_area_is_clipped_to_footprint(toy):
    grav, pipes, _ = toy
    fp = box(0, 0, 200, 100)  # half of the industrial zone lies outside
    by_node, polys = bg.nonresidential_loading(grav, pipes, fp, total_L_s=1.0)
    assert sorted(polys["area_ha"].round(6)) == [1.0, 1.0]


def test_solve_totals_reproduces_targets():
    Q, m, R = 1345.0, 0.56, 514.0
    for a in (0.0, 0.07, 0.2):
        G, N = solve_totals(Q, m, a, R)
        assert G + R + N == pytest.approx(Q)
        assert G + a * (R + N) == pytest.approx(m * Q)
    # Outlet losses: the inflow is scaled up, the split is unchanged.
    G1, N1 = solve_totals(Q, m, 0.07, R)
    G2, N2 = solve_totals(Q, m, 0.07, R, inflow_per_outflow=1.01)
    assert G2 == pytest.approx(1.01 * G1) and N2 + R == pytest.approx(1.01 * (N1 + R))
