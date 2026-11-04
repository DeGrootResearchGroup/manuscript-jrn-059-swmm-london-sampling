"""Green's-function / parcel transport operator on a tree network.

With precomputed hydraulics and first-order decay, sampler concentration is linear
in the sources: ``C_s = G(k) S``. The geometry of ``G`` (which source parcel
reaches which sampler bin, and its travel time tau) depends only on the
hydraulics, so it is precomputed here in NumPy, outside any JAX trace. Applying
``G`` is a JAX scatter-add, differentiable in ``S`` and ``k``.

Parcels advance with the link velocity at the current time, dx/dt = v_l(t):
the exit time from link l solves X_l(t_exit) = X_l(t_enter) + L_l, where
X_l(t) is the time-integral of v_l (trapezoidal on the hydraulic grid).
Arriving mass is split linearly between the two nearest output times
(cloud-in-cell), which conserves mass and avoids the aliasing that
nearest-bin counting gives when releases and bins share one grid.

Flow splits: at a node with several outlet links, a parcel arriving at time t
is divided between them in proportion to their flows at t (negative flows
count as zero; if every outlet is dry the parcel is split equally). The parts
travel on independently, so the operator stays linear. The network must be
acyclic (``check_dag``); branches whose weight falls below
``min_branch_weight`` are dropped.
"""

from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
import scipy.sparse as sp

from transport.network import Network, check_dag, downstream_links, path_links

jax.config.update("jax_enable_x64", True)

SECONDS_PER_DAY = 86400.0


def cumulative_distance(net: Network, min_velocity: float) -> np.ndarray:
    """X_l(t) [m], shape (n_links, n_t); strictly increasing via the velocity floor."""
    v = np.maximum(net.v, min_velocity)
    inc = 0.5 * (v[:, 1:] + v[:, :-1]) * np.diff(net.t)
    return np.concatenate([np.zeros((v.shape[0], 1)), np.cumsum(inc, axis=1)], axis=1)


def _exit_times(t: np.ndarray, X: np.ndarray, length: float, t_enter: np.ndarray) -> np.ndarray:
    """Exit times for parcels entering a link at ``t_enter``; NaN if after the run ends."""
    target = np.interp(t_enter, t, X) + length
    t_exit = np.interp(target, X, t)
    t_exit[(target > X[-1]) | np.isnan(t_enter)] = np.nan
    return t_exit


def _split_fractions(net: Network, down: dict[int, list[int]]) -> dict[int, np.ndarray]:
    """Outflow fraction over time for every link leaving a split node, shape (n_t,) each."""
    out = {}
    for links in down.values():
        if len(links) < 2:
            continue
        q = np.maximum(net.Q[links], 0.0)
        total = q.sum(axis=0)
        equal = np.full_like(q, 1.0 / len(links))
        frac = np.where(total > 0, q / np.where(total > 0, total, 1.0), equal)
        for l, f in zip(links, frac):
            out[l] = f
    return out


def march_parcel(net: Network, node: str, t0: float, outlet: str,
                 min_velocity: float) -> tuple[list[str], np.ndarray]:
    """Nodes visited and arrival times [s] for one parcel released at ``node`` at ``t0``."""
    X = cumulative_distance(net, min_velocity)
    o = net.node_index[outlet]
    times, names = [t0], [node]
    te = np.array([t0])
    for l in path_links(net, net.node_index[node], o):
        te = _exit_times(net.t, X[l], net.length[l], te)
        times.append(float(te[0]))
        names.append(net.nodes[net.link_down[l]])
    return names, np.array(times)


@dataclass
class ParcelOperator:
    """Sparse parcel-to-sampler map. Output times are ``t_out`` (shared by all samplers).

    Entry e sends source sample ``col[e]`` (flat index node * n_t + time) to output
    ``row[e]`` (sampler * n_out + time) with interpolation weight ``w[e]`` after a
    travel time ``tau_days[e]``.
    """

    samplers: list[str]
    t_out: np.ndarray
    dt: float
    Q_out: np.ndarray
    row: np.ndarray
    col: np.ndarray
    w: np.ndarray
    tau_days: np.ndarray
    n_nodes: int
    n_t: int

    @property
    def shape(self) -> tuple[int, int]:
        return (len(self.samplers) * len(self.t_out), self.n_nodes * self.n_t)

    def arriving_mass_rate(self, S, k_per_day):
        """Arriving mass rate [mass/s] at each sampler, shape (n_samplers, n_out).

        ``S`` is the source rate [mass/s] on the hydraulic grid, shape (n_nodes, n_t).
        ``k_per_day`` is a scalar first-order decay rate [1/d].
        """
        S = jnp.asarray(S).reshape(-1)
        vals = S[self.col] * self.w * jnp.exp(-k_per_day * self.tau_days)
        n_s, n_o = len(self.samplers), len(self.t_out)
        # Each parcel carries S*dt of mass; dividing the binned mass by dt gives a rate.
        return jax.ops.segment_sum(vals, self.row, num_segments=n_s * n_o).reshape(n_s, n_o)

    def concentration(self, S, k_per_day):
        """Sampler concentration [mass/m3], shape (n_samplers, n_out); NaN where Q = 0."""
        Q = jnp.asarray(self.Q_out)
        rate = self.arriving_mass_rate(S, k_per_day)
        return jnp.where(Q > 0, rate / jnp.where(Q > 0, Q, 1.0), jnp.nan)

    def as_sparse(self, k_per_day: float) -> sp.csr_matrix:
        """G as a SciPy matrix mapping flat S [mass/s] to arriving mass rate [mass/s]."""
        data = self.w * np.exp(-k_per_day * self.tau_days)
        return sp.csr_matrix((data, (self.row, self.col)), shape=self.shape)


def build_parcel_operator(
    net: Network,
    samplers: list[str],
    outlet: str,
    release_window: tuple[float, float],
    output_window: tuple[float, float],
    min_velocity: float,
    source_nodes: list[int] | None = None,
    min_branch_weight: float = 1e-9,
) -> ParcelOperator:
    """Precompute arrival geometry for every source node and release time.

    Releases are the hydraulic grid times in ``[release_window)``. Output times are
    the grid times in ``[output_window)``; arrivals outside it are dropped.
    ``source_nodes`` defaults to every node with any lateral inflow. At flow splits a
    parcel is divided by outflow fraction; branches whose largest weight is below
    ``min_branch_weight`` are dropped.
    """
    problems = check_dag(net, outlet)
    if problems:
        raise ValueError("network is not a valid acyclic drainage network: " + "; ".join(problems))
    t, dt = net.t, net.dt
    o = net.node_index[outlet]
    sampler_idx = {net.node_index[s]: k for k, s in enumerate(samplers)}
    rel = np.nonzero((t >= release_window[0]) & (t < release_window[1]))[0]
    out_idx = np.nonzero((t >= output_window[0]) & (t < output_window[1]))[0]
    t_out = t[out_idx]
    n_out = len(t_out)
    if source_nodes is None:
        source_nodes = [int(i) for i in np.nonzero((net.lateral > 0).any(axis=1))[0]]

    X = cumulative_distance(net, min_velocity)
    down = downstream_links(net)
    rows, cols, ws, taus = [], [], [], []

    split_fraction = _split_fractions(net, down)

    def record(s_k: int, i: int, t_arr: np.ndarray, branch_w: np.ndarray) -> None:
        p = (t_arr - t_out[0]) / dt
        ok = np.isfinite(p) & (p >= 0) & (p <= n_out - 1)
        b0 = np.floor(p[ok]).astype(np.int64)
        frac = p[ok] - b0
        b1 = np.minimum(b0 + 1, n_out - 1)
        col = i * len(t) + rel[ok]
        tau = (t_arr[ok] - t[rel[ok]]) / SECONDS_PER_DAY
        for b, wt in ((b0, (1.0 - frac) * branch_w[ok]), (b1, frac * branch_w[ok])):
            keep = wt > 0
            rows.append(s_k * n_out + b[keep])
            cols.append(col[keep])
            ws.append(wt[keep])
            taus.append(tau[keep])

    for i in source_nodes:
        # Depth-first over the downstream branches; each stack item is one sub-parcel
        # stream: (node, arrival times at that node, mass weight carried).
        stack = [(i, t[rel].astype(float), np.ones(len(rel)))]
        while stack:
            n, te, bw = stack.pop()
            if n in sampler_idx:
                record(sampler_idx[n], i, te, bw)
            if n == o:
                continue
            for l in down[n]:
                if l in split_fraction:
                    w = bw * np.interp(np.nan_to_num(te, nan=t[-1]), t, split_fraction[l])
                else:
                    w = bw
                if not np.any(w[np.isfinite(te)] >= min_branch_weight):
                    continue
                tl = _exit_times(t, X[l], net.length[l], te)
                if np.all(np.isnan(tl)):
                    continue
                stack.append((int(net.link_down[l]), tl, w))

    cat = lambda xs, dtype: np.concatenate(xs).astype(dtype) if xs else np.zeros(0, dtype)
    Q_out = np.stack([net.node_inflow(net.node_index[s])[out_idx] for s in samplers])
    return ParcelOperator(
        samplers=list(samplers), t_out=t_out, dt=dt, Q_out=Q_out,
        row=cat(rows, np.int64), col=cat(cols, np.int64), w=cat(ws, float),
        tau_days=cat(taus, float), n_nodes=len(net.nodes), n_t=len(t),
    )
