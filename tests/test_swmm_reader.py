"""SWMM run -> transport Network: pumps of zero length, force mains as conduits, link reversal,
units and the dummy outfall link."""

import numpy as np
import pytest

pyswmm = pytest.importorskip("pyswmm")

from transport.network import check_dag  # noqa: E402
from transport.parcel import build_parcel_operator  # noqa: E402
from transport.swmm_reader import read_network  # noqa: E402

# A (5 L/s) -> B (wet well, ideal pump) -> C -> force main -> D -> OUT junction -> dummy -> O.
# E (2 L/s) drains to D through R1, which is drawn D -> E, so SWMM reports negative flow.
INP = """[OPTIONS]
FLOW_UNITS LPS
FLOW_ROUTING DYNWAVE
FORCE_MAIN_EQUATION H-W
LINK_OFFSETS DEPTH
START_DATE 01/01/2020
START_TIME 00:00:00
REPORT_START_DATE 01/01/2020
REPORT_START_TIME 00:00:00
END_DATE 01/01/2020
END_TIME 06:00:00
REPORT_STEP 00:01:00
ROUTING_STEP 2
[REPORT]
NODES ALL
LINKS ALL
[JUNCTIONS]
A 101.0 3 0 0 0
C 100.5 3 0 100 0
D 101.0 3 0 100 0
E 101.5 3 0 0 0
OUT 99.0 3 0 0 0
[STORAGE]
B 99.0 4 0.5 FUNCTIONAL 0 0 2.0 0 0
[OUTFALLS]
O 98.99 FREE NO
[CONDUITS]
G1 A B 200 0.013 0 0 0 0
FM1 C D 400 0.013 0 0 0 0
G2 D OUT 300 0.013 0 0 0 0
R1 D E 100 0.013 0 0 0 0
DUMMY OUT O 1 0.01 0 0 0 0
[PUMPS]
P1 B C * ON 0 0
[XSECTIONS]
G1 CIRCULAR 0.3 0 0 0 1
FM1 FORCE_MAIN 0.15 120 0 0 1
G2 CIRCULAR 0.3 0 0 0 1
R1 CIRCULAR 0.3 0 0 0 1
DUMMY CIRCULAR 1.0 0 0 0 1
[INFLOWS]
A FLOW "" FLOW 1.0 1.0 5
E FLOW "" FLOW 1.0 1.0 2
"""


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    d = tmp_path_factory.mktemp("swmm")
    inp = d / "m.inp"
    inp.write_text(INP)
    with pyswmm.Simulation(str(inp)) as sim:
        for _ in sim:
            pass
    return read_network(inp, d / "m.out", start=3 * 3600, end=6 * 3600, exclude=("DUMMY",))


def test_links_lengths_and_units(run):
    net = run.network
    assert sorted(net.links) == ["FM1", "G1", "G2", "P1", "R1"]
    length = dict(zip(net.links, net.length))
    assert length["P1"] == 0.0 and length["FM1"] == 400.0
    assert "O" not in net.nodes
    assert net.dt == 60.0 and net.t[0] == 0.0 and net.t[-1] == 3 * 3600
    # Steady state: 7 L/s leave through G2, in m3/s.
    g2 = net.links.index("G2")
    assert net.Q[g2].mean() == pytest.approx(7e-3, rel=1e-2)
    assert net.lateral[net.node_index["A"]].mean() == pytest.approx(5e-3, rel=1e-6)


def test_reversed_link_points_downstream(run):
    net = run.network
    assert run.reversed == ["R1"]
    r1 = net.links.index("R1")
    assert net.nodes[net.link_up[r1]] == "E" and net.nodes[net.link_down[r1]] == "D"
    assert (net.Q[r1] > 0).all() and (net.v[r1] >= 0).all()
    assert check_dag(net, "OUT") == []


def test_operator_on_read_network(run):
    """Mass released at A reaches OUT: the pump passes it with no delay, the force main adds
    its full-pipe travel time."""
    net = run.network
    op = build_parcel_operator(net, ["OUT"], "OUT", (0.0, net.t[-1]), (net.t[0], net.t[-1]), 1e-4)
    a = net.node_index["A"]
    S = np.zeros((len(net.nodes), len(net.t)))
    S[a, :60] = 1.0
    arrived = np.asarray(op.arriving_mass_rate(S, 0.0)).sum() * op.dt
    assert arrived == pytest.approx(60 * net.dt, rel=1e-6)
    fm = net.links.index("FM1")
    v_full = 5e-3 / (np.pi * 0.15**2 / 4)
    assert np.median(net.v[fm]) == pytest.approx(v_full, rel=0.01)


def test_prune_for_transport():
    """A zero-flow link closing a loop is dropped, the weakest link of a flowing loop is cut, and a
    node that only takes in flow is removed with its lateral inflow reported."""
    from transport.network import Network
    from transport.swmm_reader import prune_for_transport

    t = np.arange(0.0, 600.0, 60.0)
    one = np.ones_like(t)
    # a -> b -> o; b -> a (dry); c <-> d loop into b (d -> c weak); e takes flow from a and ends there.
    edges = [("a", "b", 2.0), ("b", "o", 3.0), ("b", "a", 0.0), ("c", "d", 1.0), ("d", "c", 0.2),
             ("d", "b", 0.8), ("a", "e", 0.1)]
    nodes = ["a", "b", "c", "d", "e", "o"]
    ix = {n: i for i, n in enumerate(nodes)}
    net = Network(nodes=nodes, links=[f"{u}{v}" for u, v, _ in edges], link_up=[ix[u] for u, _, _ in edges],
                  link_down=[ix[v] for _, v, _ in edges], length=[10.0] * len(edges), t=t,
                  v=np.stack([one * 0.5] * len(edges)), Q=np.stack([one * q for *_, q in edges]),
                  lateral=np.stack([one * x for x in (2.1, 0.0, 1.0, 0.0, 0.0, 0.0)]))
    pruned, rep = prune_for_transport(net, "o")
    assert rep.dry == ["ba"]
    assert [b[0] for b in rep.cycle_breaks] == ["dc"]
    assert rep.stranded_nodes == ["e"] and rep.stranded_lateral == 0.0
    assert sorted(pruned.links) == ["ab", "bo", "cd", "db"]
    assert check_dag(pruned, "o") == []
