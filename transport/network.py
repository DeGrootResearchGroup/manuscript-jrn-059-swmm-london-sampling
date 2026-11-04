"""Frozen-hydraulics network container and topology checks."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Network:
    """Link/node time series from one hydraulic run, on a uniform time grid.

    Units: t [s], length [m], v [m/s], Q [m3/s], lateral [m3/s].
    ``v``/``Q`` have shape (n_links, n_t); ``lateral`` has shape (n_nodes, n_t).
    """

    nodes: list[str]
    links: list[str]
    link_up: np.ndarray
    link_down: np.ndarray
    length: np.ndarray
    t: np.ndarray
    v: np.ndarray
    Q: np.ndarray
    lateral: np.ndarray

    def __post_init__(self) -> None:
        self.link_up = np.asarray(self.link_up, dtype=int)
        self.link_down = np.asarray(self.link_down, dtype=int)
        self.length = np.asarray(self.length, dtype=float)
        self.t = np.asarray(self.t, dtype=float)
        self.v = np.asarray(self.v, dtype=float)
        self.Q = np.asarray(self.Q, dtype=float)
        self.lateral = np.asarray(self.lateral, dtype=float)
        n_n, n_l, n_t = len(self.nodes), len(self.links), len(self.t)
        for name, arr, shape in [
            ("link_up", self.link_up, (n_l,)),
            ("link_down", self.link_down, (n_l,)),
            ("length", self.length, (n_l,)),
            ("v", self.v, (n_l, n_t)),
            ("Q", self.Q, (n_l, n_t)),
            ("lateral", self.lateral, (n_n, n_t)),
        ]:
            if arr.shape != shape:
                raise ValueError(f"{name} has shape {arr.shape}, expected {shape}")
        dt = np.diff(self.t)
        if not np.allclose(dt, dt[0], rtol=1e-9, atol=1e-9):
            raise ValueError("time grid must be uniform")
        self.node_index = {n: i for i, n in enumerate(self.nodes)}

    @property
    def dt(self) -> float:
        return float(self.t[1] - self.t[0])

    def node_inflow(self, node: int) -> np.ndarray:
        """Total flow through ``node``: incoming link flows plus its lateral inflow."""
        return self.Q[self.link_down == node].sum(axis=0) + self.lateral[node]


def downstream_links(net: Network) -> dict[int, list[int]]:
    out: dict[int, list[int]] = {i: [] for i in range(len(net.nodes))}
    for l, u in enumerate(net.link_up):
        out[int(u)].append(l)
    return out


def check_tree(net: Network, outlet: str) -> list[str]:
    """Return topology violations; an empty list means every node has exactly
    one downstream path to ``outlet`` (a tree with no flow splits)."""
    o = net.node_index[outlet]
    down = downstream_links(net)
    problems = []
    if down[o]:
        problems.append(f"outlet {outlet} has outgoing links {[net.links[l] for l in down[o]]}")
    for i, name in enumerate(net.nodes):
        if i == o:
            continue
        if len(down[i]) > 1:
            problems.append(f"flow split at {name}: {[net.links[l] for l in down[i]]}")
        elif not down[i]:
            problems.append(f"{name} has no downstream link (dead end, not the outlet)")
    if problems:
        return problems
    for i, name in enumerate(net.nodes):
        seen, n = set(), i
        while n != o:
            if n in seen:
                problems.append(f"cycle through {name}")
                break
            seen.add(n)
            n = int(net.link_down[down[n][0]])
    return problems


def check_dag(net: Network, outlet: str) -> list[str]:
    """Return topology violations for a network that may contain flow splits.

    Splits (nodes with several outlet links) are allowed. Not allowed: cycles, an outlet with
    outgoing links, nodes other than the outlet with no outlet link, and nodes with no path to
    the outlet.
    """
    o = net.node_index[outlet]
    down = downstream_links(net)
    problems = []
    if down[o]:
        problems.append(f"outlet {outlet} has outgoing links {[net.links[l] for l in down[o]]}")
    for i, name in enumerate(net.nodes):
        if i != o and not down[i]:
            problems.append(f"{name} has no downstream link (dead end, not the outlet)")
    # Kahn's algorithm: any node left unprocessed lies on (or downstream of) a cycle.
    indeg = np.zeros(len(net.nodes), dtype=int)
    for d in net.link_down:
        indeg[d] += 1
    stack = [i for i in range(len(net.nodes)) if indeg[i] == 0]
    seen = 0
    while stack:
        n = stack.pop()
        seen += 1
        for l in down[n]:
            d = int(net.link_down[l])
            indeg[d] -= 1
            if indeg[d] == 0:
                stack.append(d)
    if seen < len(net.nodes):
        stuck = sorted(net.nodes[i] for i in range(len(net.nodes)) if indeg[i] > 0)
        problems.append(f"cycle(s) involving {len(stuck)} nodes, e.g. {stuck[:5]}")
    if not problems:
        reach = {o}
        ups: dict[int, list[int]] = {i: [] for i in range(len(net.nodes))}
        for u, d in zip(net.link_up, net.link_down):
            ups[int(d)].append(int(u))
        frontier = [o]
        while frontier:
            n = frontier.pop()
            for u in ups[n]:
                if u not in reach:
                    reach.add(u)
                    frontier.append(u)
        missing = [net.nodes[i] for i in range(len(net.nodes)) if i not in reach]
        if missing:
            problems.append(f"{len(missing)} nodes do not drain to {outlet}, e.g. {missing[:5]}")
    return problems


def path_links(net: Network, node: int, outlet: int, down: dict | None = None) -> list[int]:
    """Links from ``node`` to ``outlet`` in flow order (assumes a valid tree)."""
    down = downstream_links(net) if down is None else down
    path = []
    while node != outlet:
        (l,) = down[node]
        path.append(l)
        node = int(net.link_down[l])
    return path


def upstream_nodes(net: Network, node: str) -> list[int]:
    """All nodes (including ``node``) whose flow passes through ``node``."""
    target = net.node_index[node]
    ups: dict[int, list[int]] = {i: [] for i in range(len(net.nodes))}
    for u, d in zip(net.link_up, net.link_down):
        ups[int(d)].append(int(u))
    # Each node once: below a flow split a node is reachable by more than one path, and without the
    # visited set it was listed once per path (approach review item 7, 2026-11-03).
    seen, stack = set(), [target]
    while stack:
        n = stack.pop()
        if n in seen:
            continue
        seen.add(n)
        stack.extend(ups[n])
    return sorted(seen)
