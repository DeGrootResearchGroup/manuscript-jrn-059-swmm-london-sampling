"""Integrate decay along one parcel path with aquakin and compare with exp(-k tau)."""

import numpy as np
import pytest
from aquakin.integrate.particle import ParticleTrackReactor, Track

from transport.kinetics import load_aquakin_model, load_params, rate_constant
from transport.parcel import SECONDS_PER_DAY, march_parcel


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    params = load_params()
    return params, load_aquakin_model(params, tmp_path_factory.mktemp("build"))


def _track(tree, T_K_of_t):
    _, times = march_parcel(tree, "a", 2 * 3600.0, "o", 1e-4)
    t_days = (times - times[0]) / SECONDS_PER_DAY
    return t_days, Track(t=t_days, fields={"T": T_K_of_t(t_days)})


def test_model_loads_in_days(setup):
    _, model = setup
    assert model.time_unit == "d"


def test_constant_temperature_matches_analytic(tree, setup):
    params, model = setup
    T_K = params["kinetics"]["sewer_temperature_C"] + 273.15
    t_days, track = _track(tree, lambda t: np.full_like(t, T_K))
    sol = ParticleTrackReactor(model, track, rtol=1e-10, atol=1e-14).solve(np.array([1.0, 1.0]))
    tau = t_days[-1]
    expected = [np.exp(-rate_constant(params, sp) * tau) for sp in ("RNA", "PMMoV")]
    np.testing.assert_allclose(np.asarray(sol.C[-1]), expected, rtol=1e-7)


def test_time_varying_temperature_matches_quadrature(tree, setup):
    """Linear T(t) along the track: exp(-int k_ref theta^(T(t)-T_ref) dt) in closed form."""
    params, model = setup
    kin = params["kinetics"]
    T0, T1 = 10.0, 20.0
    t_days, _ = _track(tree, lambda t: t)
    tau = t_days[-1]
    b = (T1 - T0) / tau
    t_days, track = _track(tree, lambda t: T0 + b * t + 273.15)
    sol = ParticleTrackReactor(model, track, rtol=1e-10, atol=1e-14).solve(np.array([1.0, 1.0]))
    expected = []
    for sp in ("RNA", "PMMoV"):
        k_ref, th = kin[sp]["k_ref_per_day"], kin[sp]["theta"]
        integral = k_ref * th ** (T0 - kin["ref_temperature_C"]) * (th ** (b * tau) - 1) / (b * np.log(th))
        expected.append(np.exp(-integral))
    np.testing.assert_allclose(np.asarray(sol.C[-1]), expected, rtol=1e-7)
