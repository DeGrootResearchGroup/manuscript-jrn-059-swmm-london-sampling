import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from transport.network import Network  # noqa: E402

HOUR = 3600.0


def make_tree():
    """Small synthetic tree: a,b -> c -> d <- e; d -> o. Diurnal laterals, time-varying v."""
    nodes = ["a", "b", "c", "d", "e", "o"]
    ix = {n: i for i, n in enumerate(nodes)}
    edges = [("a", "c", 500.0), ("b", "c", 300.0), ("c", "d", 800.0), ("e", "d", 400.0), ("d", "o", 600.0)]
    t = np.arange(0.0, 24 * HOUR + 1, 60.0)
    phase = 2 * np.pi * t / (24 * HOUR)
    lateral = np.zeros((len(nodes), len(t)))
    for n, scale in [("a", 1.0), ("b", 0.5), ("c", 0.8), ("e", 1.2)]:
        lateral[ix[n]] = 1e-3 * scale * (1.0 + 0.6 * np.sin(phase - 1.0))
    up = {n: [u for u, d, _ in edges if d == n] for n in nodes}

    def total(n):
        return lateral[ix[n]] + sum(total(u) for u in up[n])

    Q = np.stack([total(u) for u, _, _ in edges])
    v = np.stack([0.4 + 0.2 * k / len(edges) + 0.15 * np.sin(phase + k) for k in range(len(edges))])
    return Network(
        nodes=nodes,
        links=[f"{u}-{d}" for u, d, _ in edges],
        link_up=[ix[u] for u, _, _ in edges],
        link_down=[ix[d] for _, d, _ in edges],
        length=[L for _, _, L in edges],
        t=t, v=v, Q=Q, lateral=lateral,
    )


@pytest.fixture
def tree():
    return make_tree()
