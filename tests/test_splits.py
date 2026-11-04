"""Flow splits: parcels divide by outflow fraction at nodes with several outlet links."""

import numpy as np
import pytest

from transport.network import Network, check_dag
from transport.parcel import build_parcel_operator

HOUR = 3600.0
VMIN = 1e-4
V = 0.5
Q_TOTAL = 2e-3
S0 = 1e6


def split_network(frac_a, hours=6):
    """U -> S, then S splits to A and B, which rejoin at O. Constant velocity V.

    ``frac_a(t)`` is the fraction of S's outflow sent to A (the rest goes to B).
    """
    nodes = ["U", "S", "A", "B", "O"]
    ix = {n: i for i, n in enumerate(nodes)}
    edges = [("U", "S", 300.0), ("S", "A", 400.0), ("S", "B", 800.0), ("A", "O", 200.0), ("B", "O", 200.0)]
    t = np.arange(0.0, hours * HOUR + 1, 60.0)
    fa = frac_a(t)
    q = {("U", "S"): np.full_like(t, Q_TOTAL), ("S", "A"): fa * Q_TOTAL, ("S", "B"): (1 - fa) * Q_TOTAL}
    q[("A", "O")], q[("B", "O")] = q[("S", "A")], q[("S", "B")]
    lateral = np.zeros((len(nodes), len(t)))
    lateral[ix["U"]] = Q_TOTAL
    return Network(
        nodes=nodes, links=[f"{u}-{d}" for u, d, _ in edges],
        link_up=[ix[u] for u, _, _ in edges], link_down=[ix[d] for _, d, _ in edges],
        length=[L for *_, L in edges], t=t, v=np.full((len(edges), len(t)), V),
        Q=np.stack([q[(u, d)] for u, d, _ in edges]), lateral=lateral,
    )


def arriving_mass(net, samplers, release_hours=3):
    T = net.t[-1] + net.dt
    op = build_parcel_operator(net, samplers, "O", (0.0, release_hours * HOUR), (0.0, T), VMIN)
    S = np.zeros((len(net.nodes), len(net.t)))
    S[net.node_index["U"]] = S0
    rate = np.asarray(op.arriving_mass_rate(S, 0.0))
    released = S0 * net.dt * np.count_nonzero(net.t < release_hours * HOUR)
    return op, S, rate.sum(axis=1) * net.dt, released


def test_split_network_passes_dag_check():
    assert check_dag(split_network(lambda t: np.full_like(t, 0.3)), "O") == []


def test_constant_fractions_conserve_and_divide_mass():
    net = split_network(lambda t: np.full_like(t, 0.3))
    _, _, mass, released = arriving_mass(net, ["A", "B", "O"])
    np.testing.assert_allclose(mass, [0.3 * released, 0.7 * released, released], rtol=1e-12)


def test_time_varying_fractions_use_fraction_at_arrival_time():
    fa = lambda t: 0.3 + 0.2 * np.sin(2 * np.pi * t / (2 * HOUR))
    net = split_network(fa)
    _, _, mass, released = arriving_mass(net, ["A", "B", "O"])
    t_rel = net.t[net.t < 3 * HOUR]
    expected_a = S0 * net.dt * np.sum(np.interp(t_rel + 300.0 / V, net.t, fa(net.t)))
    np.testing.assert_allclose(mass[0], expected_a, rtol=1e-12)
    np.testing.assert_allclose(mass[0] + mass[1], released, rtol=1e-12)
    np.testing.assert_allclose(mass[2], released, rtol=1e-12)


def test_steady_concentration_after_rejoin():
    net = split_network(lambda t: np.full_like(t, 0.3))
    T = net.t[-1] + net.dt
    op = build_parcel_operator(net, ["O"], "O", (0.0, T), (0.0, T), VMIN)
    S = np.zeros((len(net.nodes), len(net.t)))
    S[net.node_index["U"]] = S0
    C = np.asarray(op.concentration(S, 0.0))[0]
    slowest = (300.0 + 800.0 + 200.0) / V
    # The final output time is excluded. The B branch's travel time (2600 s) is not a multiple of
    # the 60 s grid, so each arrival is shared between two output times; arrivals after the end of
    # the run are dropped, so the last output time only gets part of B's mass (0.3 + 0.7/3 of the
    # steady value). This is a window-edge effect unrelated to splits.
    steady = (op.t_out > slowest + net.dt) & (op.t_out < net.t[-1])
    np.testing.assert_allclose(C[steady], S0 / Q_TOTAL, rtol=1e-12)


def test_dry_split_divides_equally():
    net = split_network(lambda t: np.zeros_like(t))
    net.Q[net.links.index("S-A")] = 0.0
    net.Q[net.links.index("S-B")] = 0.0
    _, _, mass, released = arriving_mass(net, ["A", "B"])
    np.testing.assert_allclose(mass, [0.5 * released, 0.5 * released], rtol=1e-12)


def test_zero_flow_branch_is_pruned():
    net = split_network(lambda t: np.ones_like(t))  # all flow to A
    op, _, mass, released = arriving_mass(net, ["A", "B", "O"])
    np.testing.assert_allclose(mass, [released, 0.0, released], rtol=1e-12)
    assert not np.any(op.row // len(op.t_out) == 1)  # no entries for sampler B


def test_cycle_is_rejected():
    net = split_network(lambda t: np.full_like(t, 0.3))
    i = net.node_index
    cyc = Network(
        nodes=net.nodes, links=net.links + ["A-S"],
        link_up=list(net.link_up) + [i["A"]], link_down=list(net.link_down) + [i["S"]],
        length=list(net.length) + [100.0], t=net.t,
        v=np.vstack([net.v, net.v[:1]]), Q=np.vstack([net.Q, net.Q[:1]]), lateral=net.lateral,
    )
    assert any("cycle" in p for p in check_dag(cyc, "O"))
    with pytest.raises(ValueError, match="cycle"):
        build_parcel_operator(cyc, ["O"], "O", (0.0, HOUR), (0.0, 2 * HOUR), VMIN)
