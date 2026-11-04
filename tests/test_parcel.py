import jax
import numpy as np
import pytest
from scipy.optimize import brentq

from transport.network import Network, upstream_nodes
from transport.parcel import SECONDS_PER_DAY, build_parcel_operator, march_parcel

HOUR = 3600.0
VMIN = 1e-4


def _single_pipe(v_of_t, length=600.0, q=2e-3, hours=6):
    t = np.arange(0.0, hours * HOUR + 1, 60.0)
    lateral = np.zeros((2, len(t)))
    lateral[0] = q
    return Network(nodes=["U", "D"], links=["U-D"], link_up=[0], link_down=[1],
                   length=[length], t=t, v=v_of_t(t)[None, :],
                   Q=np.full((1, len(t)), q), lateral=lateral)


def test_single_pipe_constant_velocity_analytic():
    L, v0, q, S0, k = 600.0, 0.5, 2e-3, 1e6, 0.8
    net = _single_pipe(lambda t: np.full_like(t, v0), length=L, q=q)
    T = net.t[-1] + net.dt
    op = build_parcel_operator(net, ["D"], "D", (0.0, T), (0.0, T), VMIN)
    S = np.zeros((2, len(net.t)))
    S[0] = S0
    C = np.asarray(op.concentration(S, k))[0]
    tau = L / v0
    after = op.t_out >= tau
    np.testing.assert_allclose(C[after], S0 / q * np.exp(-k * tau / SECONDS_PER_DAY), rtol=1e-12)
    assert np.all(C[op.t_out < tau - net.dt] == 0.0)
    assert op.t_out[np.argmax(C > 0)] == pytest.approx(tau)


def test_time_varying_velocity_arrival():
    v0, a, P, L = 0.5, 0.5, 2 * HOUR, 900.0
    v = lambda t: v0 * (1 + a * np.sin(2 * np.pi * t / P))
    X = lambda t: v0 * (t - a * P / (2 * np.pi) * (np.cos(2 * np.pi * t / P) - 1))
    net = _single_pipe(v, length=L)
    for t0 in [0.0, 1234.0, 3 * HOUR]:
        exact = brentq(lambda te: X(te) - X(t0) - L, t0, t0 + 10 * L / v0)
        _, times = march_parcel(net, "U", t0, "D", VMIN)
        assert times[-1] == pytest.approx(exact, abs=2.0)


def test_mass_conservation_k0(tree):
    """With k = 0 every released parcel that arrives in the window is counted exactly once."""
    T = tree.t[-1] + tree.dt
    samplers = ["c", "d", "o"]
    op = build_parcel_operator(tree, samplers, "o", (0.0, T / 2), (0.0, T), VMIN)
    S = tree.lateral * 1e9
    rate = np.asarray(op.arriving_mass_rate(S, 0.0))
    rel = tree.t < T / 2
    for k, s in enumerate(samplers):
        released = S[upstream_nodes(tree, s)][:, rel].sum() * tree.dt
        np.testing.assert_allclose(rate[k].sum() * tree.dt, released, rtol=1e-12)
    assert np.all(op.tau_days >= 0)


def test_decay_gradient_matches_finite_difference(tree):
    T = tree.t[-1] + tree.dt
    op = build_parcel_operator(tree, ["o"], "o", (0.0, T / 2), (0.0, T), VMIN)
    S = tree.lateral * 1e9
    f = lambda k: op.arriving_mass_rate(S, k).sum()
    k, h = 0.5, 1e-6
    fd = (f(k + h) - f(k - h)) / (2 * h)
    np.testing.assert_allclose(jax.grad(f)(k), fd, rtol=1e-6)


def test_sparse_matches_jax(tree):
    T = tree.t[-1] + tree.dt
    op = build_parcel_operator(tree, ["c", "o"], "o", (0.0, T / 2), (0.0, T), VMIN)
    S = tree.lateral * 1e9
    np.testing.assert_allclose(op.as_sparse(0.3) @ S.reshape(-1),
                               np.asarray(op.arriving_mass_rate(S, 0.3)).reshape(-1), rtol=1e-12)
