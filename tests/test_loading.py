"""Dry-weather loading: patterns and calibration. The non-residential allocation and the hourly
time series are swmmbuilder's (`allocate_land_use`, `pattern_inflows`, and `hourly_series`), tested
there."""

import numpy as np
import pytest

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
