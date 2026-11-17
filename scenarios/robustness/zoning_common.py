"""Shared pieces of the zoning study (scenarios/robustness/zoning_build.py and zoning_curves.py), in which
the zonings and the candidate sites are defined independently of each other. Not run on its own.

Everything here works on the population-incidence approximation of W: the share of
zone z's people among the people upstream of site c,

    W[c, z] = sum_n a[c, n] P[n, z] / sum_n a[c, n] P[n, :],

with P[n, z] the population at node n that belongs to zone z, and a[c, n] the fraction of node n's
flow that passes site c. Two choices of a:

- "full": a = 1 if n is upstream of c (nx.ancestors, the node itself included), i.e. every node
  upstream through a flow split counts in full at both branches. This is what propose_zones.py and
  the p_share of greenway_sensitivities.py do.
- "split": at each split the flow is shared in proportion to the SWMM maximum link flow of the
  outgoing pipes (Link Flow Summary of hydraulics/greenway/greenway.rpt), a cheap proxy for the
  mean-flow split; a = row c of (I - T)^-1 with T the node-to-node transfer fractions. Pipes with
  no reported flow get an equal share of what is left. The 7 small cycles of the graph are handled
  by the linear solve (every cycle has an exit, since every node drains to WT6011).

No SWMM run and no transport operator is used here. Reads the network (hydraulics/greenway_data.py),
hydraulics/greenway/node_loading.csv and greenway.rpt, data/census/da_2021_cd3539.gpkg, and the design
data of scenarios/greenway_design.py.
"""

import re
import sys
import warnings
from functools import lru_cache
from pathlib import Path

import geopandas as gpd
import networkx as nx
import numpy as np
import pandas as pd
import scipy.sparse as sp
import scipy.sparse.linalg as spla

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import scenarios.greenway_design as gd  # noqa: E402
import scenarios.propose_zones as pz  # noqa: E402
from hydraulics.greenway_data import OUTLET, load_network, pipe_population  # noqa: E402
from scenarios.common import INLETS, METRIC_CRS  # noqa: E402
from scenarios.propose_zones import eligible  # noqa: E402

OUT = ROOT / "scenarios" / "robustness"
HOT = gd.HOT
PLANT_SITES = list(gd.NOISE["plant_sites"])
SIG_PLANT, SIG_UP = gd.NOISE["sigma_ln_plant"], gd.NOISE["sigma_ln_upstream"]
INLETS = list(INLETS)  # the sampled sewers arriving at the plant, which join the "large" candidate set


def current_names() -> tuple[str, str]:
    """Names of the paper's zoning and of its site set, with their counts read from the design data:
    cur<n> for the n hypothesis zones of greenway_design.load (rest included when it is not
    negligible), and current<m> for the m sites of scenarios/greenway/sensitivities.npz that receive
    flow."""
    sites, zones, _, _ = gd.load()
    return f"cur{len(zones)}", f"current{len(sites)}"


CUR, CURRENT_SITES = current_names()


def site_sigma(sites):
    return np.array([SIG_PLANT if s in PLANT_SITES else SIG_UP for s in sites])


@lru_cache(maxsize=1)
def network():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        net = load_network(lambda m: None)
    G = net.catchment(OUTLET).graph
    nodes = sorted(G)
    return net, G, nodes, {n: i for i, n in enumerate(nodes)}


@lru_cache(maxsize=1)
def node_population() -> pd.Series:
    _, _, nodes, _ = network()
    pop = pd.read_csv(ROOT / "hydraulics" / "greenway" / "node_loading.csv", index_col="node")["population"]
    return pop.reindex(nodes).fillna(0.0)


@lru_cache(maxsize=1)
def node_da_population() -> pd.DataFrame:
    """Long table (node, da, ct, population): the block allocation of greenway_data.pipe_population
    summed by DA (blocks nest in DAs), each pipe's people at its upstream node. A pipe serving several
    blocks has a row for each. ct is the census tract (CensusMapper 'ruid') of the DA."""
    net, G, nodes, _ = network()
    pipes = pipe_population(net)
    edges = pd.DataFrame([(u, k) for u, _, k in G.edges(keys=True)], columns=["node", "pipe"])
    rows = edges.merge(pipes[["da", "population"]], left_on="pipe", right_index=True)
    t = rows[rows["population"] > 0].groupby(["node", "da"], as_index=False)["population"].sum()
    da = gpd.read_file(ROOT / "data" / "census" / "da_2021_cd3539.gpkg")
    t["ct"] = t["da"].map(da.set_index("id")["ruid"].astype(str))
    return t


@lru_cache(maxsize=1)
def da_centroids() -> pd.DataFrame:
    da = gpd.read_file(ROOT / "data" / "census" / "da_2021_cd3539.gpkg").to_crs(METRIC_CRS)
    c = da.set_index("id").geometry.centroid
    return pd.DataFrame({"x": c.x, "y": c.y, "ct": da.set_index("id")["ruid"].astype(str)})


@lru_cache(maxsize=1)
def ancestors() -> list[np.ndarray]:
    """Index arrays: anc[i] = nodes upstream of node i, i itself included."""
    _, G, nodes, ix = network()
    return [np.array(sorted(ix[m] for m in (nx.ancestors(G, n) | {n}))) for n in nodes]


def _max_link_flows() -> dict[str, float]:
    text = (ROOT / "hydraulics" / "greenway" / "greenway.rpt").read_text()
    i = text.index("Link Flow Summary")
    j = text.index("Flow Classification Summary", i) if "Flow Classification Summary" in text[i:] else len(text)
    q = {}
    for line in text[i:j].splitlines():
        m = re.match(r"\s+(\S+)\s+(CONDUIT|PUMP|ORIFICE|WEIR|OUTLET)\s+([-\d.]+)", line)
        if m:
            q[m.group(1)] = abs(float(m.group(3)))
    return q


@lru_cache(maxsize=1)
def transfer() -> sp.csc_matrix:
    """(I - T) for the split allocation, nodes x nodes."""
    _, G, nodes, ix = network()
    q = _max_link_flows()
    rows, cols, vals = [], [], []
    for u in nodes:
        out = [(v, k) for _, v, k in G.out_edges(u, keys=True)]
        if not out:
            continue
        f = np.array([q.get(str(k), np.nan) for _, k in out])
        if np.isnan(f).all() or np.nansum(f) <= 0:
            f = np.ones(len(out))
        else:
            f = np.where(np.isnan(f), np.nanmean(f), f)
            f = np.where(f <= 0, 1e-6, f)
        f = f / f.sum()
        for (v, _), fr in zip(out, f):
            rows.append(ix[v]); cols.append(ix[u]); vals.append(fr)
    n = len(nodes)
    T = sp.csr_matrix((vals, (rows, cols)), shape=(n, n))
    return (sp.identity(n, format="csr") - T).tocsc()


def incidence(sites: list[str], mode: str = "full") -> np.ndarray:
    """a[c, n]: fraction of node n's flow that passes site c (sites x nodes)."""
    _, _, nodes, ix = network()
    A = np.zeros((len(sites), len(nodes)))
    if mode == "full":
        anc = ancestors()
        for r, s in enumerate(sites):
            A[r, anc[ix[s]]] = 1.0
        return A
    lu = spla.splu(transfer().T.tocsc())
    E = np.zeros((len(nodes), len(sites)))
    for r, s in enumerate(sites):
        E[ix[s], r] = 1.0
    A = lu.solve(E).T
    A[np.abs(A) < 1e-12] = 0.0
    return np.clip(A, 0.0, 1.0)


def W_from(A: np.ndarray, Z: np.ndarray) -> np.ndarray:
    """Z: nodes x zones population. Returns sites x zones population shares."""
    M = A @ Z
    s = M.sum(axis=1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(s > 0, M / s, np.nan)


def zone_matrix(zone_of_node: pd.Series, zones: list[str] | None = None) -> tuple[np.ndarray, list[str]]:
    """Node-based zoning -> Z (nodes x zones) from node_loading population."""
    _, _, nodes, _ = network()
    pop = node_population()
    z = zone_of_node.reindex(nodes).fillna("rest")
    zones = zones or sorted(z.unique(), key=lambda x: (x == "rest", x))
    Z = np.zeros((len(nodes), len(zones)))
    zi = {name: k for k, name in enumerate(zones)}
    for r, (n, name) in enumerate(z.items()):
        if name in zi:
            Z[r, zi[name]] = pop[n]
    return Z, zones


def zone_matrix_da(zone_of_da: pd.Series) -> tuple[np.ndarray, list[str]]:
    """DA-based zoning (DA id -> zone) -> Z (nodes x zones), splitting each node's people by DA."""
    _, _, nodes, ix = network()
    t = node_da_population()
    zones = sorted(zone_of_da.dropna().unique())
    zi = {name: k for k, name in enumerate(zones)}
    Z = np.zeros((len(nodes), len(zones)))
    for n, d, p in zip(t["node"], t["da"], t["population"]):
        name = zone_of_da.get(d)
        if name in zi:
            Z[ix[n], zi[name]] += p
    return Z, zones


def propose_cuts(k: int, cut_nodes: list[str] | None = None) -> tuple[pd.Series, list]:
    """The rule of scenarios/propose_zones.py with k zones: the most uniform partition of each sampled
    sewer arriving at the plant (propose_zones.ROOTS), cuts at nodes that could be sampled
    (propose_zones.eligible). With cut_nodes given, only zone membership is computed (the search takes
    minutes). The nodes below the roots hold no people and are 'rest'."""
    net, G, nodes, ix = network()
    pop = node_population()
    T = pz.drainage_tree(G)
    cut_nodes = cut_nodes or pz.propose(T, pop, eligible(net, G), k)
    zone_of, cuts = pz.assign(T, pop, cut_nodes)
    return pd.Series(zone_of, name="zone").reindex(nodes).rename_axis("node"), cuts


def predictions(W):
    return np.log1p((HOT - 1.0) * W)


def classify(y, Y, w):
    r = y[:, :, None] - Y[None, :, :]
    r -= (w[None, :, None] * r).sum(axis=1, keepdims=True) / w.sum()
    return np.argmin((w[None, :, None] * r**2).sum(axis=1), axis=1)
