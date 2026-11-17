"""Read a SWMM run into a transport ``Network`` (precomputed hydraulics for the parcel operator).

- Links: every conduit and pump in the .inp, except those named in ``exclude`` (e.g. the dummy
  conduit to the outfall). Conduit lengths come from [CONDUITS]; pumps have length 0, so parcels
  cross them instantly (``_exit_times`` returns the entry time).
- Series: link flow and velocity, node lateral inflow, at every reporting period from ``start``
  to ``end`` (seconds from the start of the simulation), converted to m3/s and m/s. The
  network's time grid starts at 0 at ``start``.
- Force mains (FORCE_MAIN cross-sections) run full: their velocity is |Q| / A_full, not SWMM's,
  which SWMM computes from the depth at mid-length and so overstates in a main that is not full.
- Orientation: SWMM's flow sign is relative to the link as drawn. A link whose flow over the
  window is mostly negative is reversed (ends swapped, flow and velocity negated), so that every
  link points downstream in the window. Links that change direction within the window are
  reported in ``reversing``; the operator clips backward flow to the velocity floor and a zero
  split fraction.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np
from swmm.toolkit import output, shared_enum

from transport.network import Network

FLOW_TO_M3S = {"CMS": 1.0, "LPS": 1e-3, "MLD": 1e3 / 86400.0}


@dataclass
class SwmmNetwork:
    network: Network
    reversed: list[str] = field(default_factory=list)
    reversing: list[str] = field(default_factory=list)


def _section(text: str, name: str) -> list[list[str]]:
    i = text.index(f"[{name}]")
    rows = []
    for line in text[i:].splitlines()[1:]:
        if line.startswith("["):
            break
        line = line.split(";")[0].strip()
        if line:
            rows.append(line.split())
    return rows


def _sim_start_days(text: str) -> float:
    """Simulation start as a SWMM date (days since 1899-12-30)."""
    opts = {r[0]: r[1] for r in _section(text, "OPTIONS") if len(r) > 1}
    start = datetime.strptime(f"{opts['START_DATE']} {opts.get('START_TIME', '00:00:00')}", "%m/%d/%Y %H:%M:%S")
    return (start - datetime(1899, 12, 30)).total_seconds() / 86400.0


def _flow_units(text: str) -> str:
    for row in _section(text, "OPTIONS"):
        if row[0] == "FLOW_UNITS":
            return row[1]
    return "CFS"


def _read_results(h, out: str | Path, n_nodes: int, n_links: int, periods: list[int]) -> tuple:
    """Link flow and velocity and node lateral inflow at ``periods``, each (elements, periods), read straight
    from the binary output (a memory map of the result blocks) instead of one toolkit call per period, which
    seeks value by value (about 25 s for this model, against 1-2 s). The values are the same float32 numbers
    as the toolkit's: the layout is checked against the file size and the toolkit's values at two periods."""
    n_sub, _, _, n_sys, n_pol = output.get_proj_size(h)
    n_sv, n_nv, n_lv, n_yv = 8 + n_pol, 6 + n_pol, 5 + n_pol, 15  # result variables per element (SWMM 5.1-5.2)
    size = Path(out).stat().st_size
    epilogue = np.fromfile(out, "<i4", offset=size - 24)
    res, n_periods = int(epilogue[2]), int(epilogue[3])
    per = 2 + n_sub * n_sv + n_nodes * n_nv + n_links * n_lv + n_yv  # 4-byte words; the date is a double
    if res + 4 * per * n_periods + 24 != size:
        raise ValueError(f"{out}: unexpected result layout, read it with the toolkit")
    data = np.memmap(out, "<f4", "r", offset=res, shape=(n_periods, per))[periods]
    i_node = 2 + n_sub * n_sv
    i_link = i_node + n_nodes * n_nv
    nodes = data[:, i_node:i_link].reshape(len(periods), n_nodes, n_nv)
    links = data[:, i_link:i_link + n_links * n_lv].reshape(len(periods), n_links, n_lv)
    Q = links[:, :, shared_enum.LinkAttribute.FLOW_RATE.value].T.astype(float)
    v = links[:, :, shared_enum.LinkAttribute.FLOW_VELOCITY.value].T.astype(float)
    lat = nodes[:, :, shared_enum.NodeAttribute.LATERAL_INFLOW.value].T.astype(float)
    for k in {0, len(periods) - 1}:
        p = periods[k]
        if not (np.array_equal(Q[:, k], output.get_link_attribute(h, p, shared_enum.LinkAttribute.FLOW_RATE))
                and np.array_equal(v[:, k], output.get_link_attribute(h, p, shared_enum.LinkAttribute.FLOW_VELOCITY))
                and np.array_equal(lat[:, k], output.get_node_attribute(h, p, shared_enum.NodeAttribute.LATERAL_INFLOW))):
            raise ValueError(f"{out}: the memory-mapped results differ from the toolkit's")
    return Q, v, lat


def read_network(inp: str | Path, out: str | Path, start: float, end: float,
                 exclude: tuple[str, ...] = (), reverse_tol: float = 0.01) -> SwmmNetwork:
    """``start``/``end`` in seconds from the simulation start. A link is reversed when its mean
    flow in the window is negative, and listed as reversing when more than ``reverse_tol`` of
    its absolute flow volume runs against the chosen direction."""
    text = Path(inp).read_text()
    units = _flow_units(text)
    if units not in FLOW_TO_M3S:
        raise ValueError(f"FLOW_UNITS {units} not supported (CMS, LPS or MLD)")
    to_m3s = FLOW_TO_M3S[units]
    ends = {r[0]: (r[1], r[2], float(r[3])) for r in _section(text, "CONDUITS")}
    if "[PUMPS]" in text:
        ends.update({r[0]: (r[1], r[2], 0.0) for r in _section(text, "PUMPS")})

    h = output.init()
    output.open(h, str(out))
    try:
        n_nodes, n_links = output.get_proj_size(h)[1:3]
        node_names = [output.get_elem_name(h, shared_enum.ElementType.NODE, i) for i in range(n_nodes)]
        link_names = [output.get_elem_name(h, shared_enum.ElementType.LINK, i) for i in range(n_links)]
        step = output.get_times(h, shared_enum.Time.REPORT_STEP)
        n_periods = output.get_times(h, shared_enum.Time.NUM_PERIODS)
        # Period p reports the state at the file's start date + (p + 1) steps (checked against
        # SWMM 5.2: with a delayed REPORT_START the file's start date is one step before it).
        offset = round((output.get_start_date(h) - _sim_start_days(text)) * 86400.0)
        times = offset + step * (np.arange(n_periods) + 1.0)
        periods = [p for p in range(n_periods) if start <= times[p] <= end]
        Q, v, lat = _read_results(h, out, n_nodes, n_links, periods)
    finally:
        output.close(h)

    keep = [i for i, name in enumerate(link_names) if name not in exclude]
    missing = [link_names[i] for i in keep if link_names[i] not in ends]
    if missing:
        raise ValueError(f"links in the output but not in the .inp: {missing[:5]}")
    used = sorted({n for i in keep for n in ends[link_names[i]][:2]})
    node_ix = {n: i for i, n in enumerate(used)}
    out_ix = {n: i for i, n in enumerate(node_names)}

    Q, v = Q[keep] * to_m3s, np.abs(v[keep])
    up = np.array([node_ix[ends[link_names[i]][0]] for i in keep])
    down = np.array([node_ix[ends[link_names[i]][1]] for i in keep])
    names = [link_names[i] for i in keep]
    reversed_, reversing = [], []
    for j in range(len(keep)):
        if Q[j].mean() < 0:
            Q[j] = -Q[j]
            up[j], down[j] = down[j], up[j]
            reversed_.append(names[j])
        total = np.abs(Q[j]).sum()
        if total > 0 and np.clip(-Q[j], 0, None).sum() > reverse_tol * total:
            reversing.append(names[j])
    full = {r[0]: np.pi * float(r[2]) ** 2 / 4 for r in _section(text, "XSECTIONS") if r[1] == "FORCE_MAIN"}
    for j, name in enumerate(names):
        if name in full:
            v[j] = np.abs(Q[j]) / full[name]
    # Velocity carries the sign of the oriented flow, so that backward flow is clipped.
    v = np.where(Q < 0, -v, v)

    t = times[periods] - start
    net = Network(
        nodes=used,
        links=names,
        link_up=up,
        link_down=down,
        length=[ends[n][2] for n in names],
        t=t,
        v=v,
        Q=Q,
        lateral=lat[[out_ix[n] for n in used]] * to_m3s,
    )
    return SwmmNetwork(net, reversed_, reversing)


@dataclass
class PruneReport:
    dry: list[str]
    cycle_breaks: list[tuple[str, float]]  # link, mean flow [m3/s]
    stranded_nodes: list[str]
    stranded_lateral: float  # mean lateral inflow of the stranded nodes [m3/s]


def prune_for_transport(net: Network, outlet: str, dry_flow: float = 1e-6) -> tuple[Network, PruneReport]:
    """Make a flow-oriented network acyclic and fully draining to ``outlet`` for the operator.

    1. Links whose |Q| never exceeds ``dry_flow`` [m3/s] are dropped: they carry nothing.
    2. Each remaining cycle loses its link with the smallest mean flow, until none is left.
    3. Nodes with no path to ``outlet`` (e.g. those that only take in flow, which leaves by
       flooding) are dropped with their links; their lateral inflow is reported.
    """
    import networkx as nx

    keep = np.abs(net.Q).max(axis=1) > dry_flow
    dry = [net.links[j] for j in np.nonzero(~keep)[0]]
    mean_q = net.Q.mean(axis=1)
    G = nx.MultiDiGraph()
    G.add_nodes_from(range(len(net.nodes)))
    for j in np.nonzero(keep)[0]:
        G.add_edge(int(net.link_up[j]), int(net.link_down[j]), key=int(j))
    breaks = []
    while True:
        try:
            cycle = nx.find_cycle(G)
        except nx.NetworkXNoCycle:
            break
        u, v, j = min(cycle, key=lambda e: mean_q[e[2]])
        G.remove_edge(u, v, key=j)
        breaks.append((net.links[j], float(mean_q[j])))
    o = net.node_index[outlet]
    draining = nx.ancestors(G, o) | {o}
    stranded = sorted(set(G) - draining)
    links = sorted(j for u, v, j in G.edges(keys=True) if u in draining and v in draining)
    nodes = sorted(draining)
    ix = {n: i for i, n in enumerate(nodes)}
    pruned = Network(
        nodes=[net.nodes[n] for n in nodes],
        links=[net.links[j] for j in links],
        link_up=[ix[int(net.link_up[j])] for j in links],
        link_down=[ix[int(net.link_down[j])] for j in links],
        length=net.length[links],
        t=net.t,
        v=net.v[links],
        Q=net.Q[links],
        lateral=net.lateral[nodes],
    )
    report = PruneReport(dry, breaks, [net.nodes[n] for n in stranded],
                         float(net.lateral[stranded].mean(axis=1).sum()) if stranded else 0.0)
    return pruned, report
