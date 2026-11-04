"""Sensitivity of the representation fractions W, and of the design, to three transport assumptions
(the code's item7_*, item14, and item15 names refer to the three analyses, in this order).

- Decay / apparent loss: W and d ln C / d ln k at k = 0.1, 1.2, 5, 13 /d (and the model
  k = 0.247 /d, and k -> 0), then the design (greenway_design functions, current sigma and k prior).
- Flow splits: +-20 % (and random +-20 %) on the major-branch fraction at every split whose
  branches reach different candidate sites, rebuilt through the parcel march; plus an
  "OS2272 active" case, in which a fraction alpha of the flow at OS1629 (zone Z01's outlet) leaves
  for the OS2272 inlet instead of WT1420 (the City GIS has a 600 mm Built branch
  OS738 -> OS1050 -> OS7014 -> OS1051 -> OS1052 -> OS1437, 6 m from OS7035 at the head of the
  OS2272 trunk; the model has only the 450 mm OS738 -> OS739 branch to WT1420).
- Release window: share of each site's (and zone's) arriving mass with travel time > 24 h,
  and the share the baseline (release from day 2, composite day 3) actually drops, from a run with
  periodic hydraulics (day 3 repeated) and every arrival kept.

Method. The parcel march is the one in transport.parcel.build_parcel_operator (same release grid,
exit times, split rule, cloud-in-cell binning, velocity floor and branch cut-off), but instead of
storing the 110 M-entry operator it accumulates, per (site, zone) and per k, the arriving mass
sum S w exp(-k tau) and its d/d ln k, -k tau S w exp(-k tau), on the fly. Peak memory is the
network (~2-3 GB), not 14 GB. Checked against scenarios/greenway/sensitivities.npz (the base case
must reproduce W_flow, W_time, dk_flow and dk_time).

Run:
  python scenarios/review/transport_sensitivity.py build OUT_FILE CACHE_DIR
  python scenarios/review/transport_sensitivity.py analyse CACHE_DIR
(OUT_FILE: SWMM binary output of hydraulics/greenway/greenway.inp; CACHE_DIR: any scratch folder
for the intermediate .npz files.) Outputs: scenarios/review/transport_sensitivity_*.csv and
transport_sensitivity.png. Nothing in scenarios/greenway/ is written.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from transport.kinetics import load_params, rate_constant  # noqa: E402
from transport.network import Network, check_dag, downstream_links, upstream_nodes  # noqa: E402
from transport.parcel import _exit_times, _split_fractions, cumulative_distance  # noqa: E402
from transport.swmm_reader import prune_for_transport, read_network  # noqa: E402

DAY = 86400.0
OUT = ROOT / "scenarios" / "review"
INLETS = ["WT1392", "WT1420", "OS2272"]
PARAMS = load_params()
K0 = rate_constant(PARAMS, "RNA")
K_LIST = [1e-9, 0.1, K0, 1.2, 5.0, 13.0]
DIVERT_FROM = "OS1629"   # just upstream of the OS738 split (see module docstring); a site of the march, a zone outlet or not
ALPHAS = [0.5, 0.68, 1.0]  # 0.68 = full-pipe capacity share of 600 mm vs 450 mm at equal slope (D^8/3)
SPLIT_DELTA = 0.2


# ---------------------------------------------------------------------------------------------
# Network and the streaming parcel march
# ---------------------------------------------------------------------------------------------

def load_network(out_file: str):
    outlet = PARAMS["hydraulics"]["outlet"]
    run = read_network(ROOT / "hydraulics" / "greenway" / "greenway.inp", out_file, start=DAY, end=3 * DAY,
                       exclude=(f"{outlet}_DUMMY",))
    net, _ = prune_for_transport(run.network, outlet)
    if check_dag(net, outlet):
        raise SystemExit("network is not a DAG")
    zones = pd.read_csv(ROOT / "scenarios" / "zones" / "zones_proposed.csv", index_col="node")["zone"]
    summary = pd.read_csv(ROOT / "scenarios" / "zones" / "zones_summary.csv")
    sites = [outlet] + INLETS + [n for n in summary["cut_node"] if n != outlet and n not in INLETS]
    if DIVERT_FROM not in sites:  # needed for the OS2272-active case only; dropped from W elsewhere
        sites.append(DIVERT_FROM)
    zone_names = sorted(zones.unique())
    pop = pd.read_csv(ROOT / "hydraulics" / "greenway" / "node_loading.csv", index_col="node")["population"]
    return net, outlet, sites, zone_names, zones, pop


def periodic_extension(net: Network, extra_days: int) -> Network:
    """Append ``extra_days`` copies of the last day (day 3) of the hydraulics: t runs 0..(2+extra) d."""
    n_day = int(round(DAY / net.dt))
    blk = slice(len(net.t) - n_day, len(net.t))  # (D, 2D]
    reps = lambda a: np.concatenate([a] + [a[:, blk]] * extra_days, axis=1)
    t = np.concatenate([net.t] + [net.t[blk] + DAY * (j + 1) for j in range(extra_days)])
    return Network(nodes=net.nodes, links=net.links, link_up=net.link_up, link_down=net.link_down,
                   length=net.length, t=t, v=reps(net.v), Q=reps(net.Q), lateral=reps(net.lateral))


def site_relevant_splits(net: Network, sites: list[str], down) -> list[dict]:
    """Split nodes whose outlet links reach different sets of candidate sites."""
    ups = {s: set(upstream_nodes(net, s)) for s in sites}
    out = []
    for n, links in down.items():
        if len(links) < 2:
            continue
        reach = [frozenset(s for s in sites if int(net.link_down[l]) in ups[s]) for l in links]
        if len(set(reach)) < 2:
            continue
        q = np.maximum(net.Q[links], 0.0)
        frac = q.mean(axis=1) / max(q.sum(axis=0).mean(), 1e-30)
        major = int(np.argmax(frac))
        out.append(dict(node=net.nodes[n], links=links, major=links[major], frac=frac,
                        reach=[" ".join(sorted(r)) for r in reach]))
    return out


def perturb_splits(split_fraction: dict, splits: list[dict], deltas: list[float]) -> dict:
    sf = dict(split_fraction)
    for sp_, d in zip(splits, deltas):
        f = sf[sp_["major"]]
        f_new = np.clip(f * (1.0 + d), 0.0, 1.0)
        others = [l for l in sp_["links"] if l != sp_["major"]]
        rest_old = sum(sf[l] for l in others)
        for l in others:
            sf[l] = np.where(rest_old > 1e-12, sf[l] / np.where(rest_old > 1e-12, rest_old, 1.0),
                             1.0 / len(others)) * (1.0 - f_new)
        sf[sp_["major"]] = f_new
    return sf


def march(net, sites, outlet, release_window, output_window, node_zone, node_pop, shape, n_zones,
          ks, split_fraction=None, extended=False, min_branch_weight=1e-9):
    """Streaming version of build_parcel_operator + arriving_mass_rate for zone-wise sources.

    Returns per (site, zone, k): A (sum of arriving mass weight), dA (d/dlnk), and per output bin
    T, dT (for time-proportional composites); with ``extended`` also the hourly tau histogram and
    the mass the baseline window drops, at ks[ ext_k ].
    """
    t, dt = net.t, net.dt
    o = net.node_index[outlet]
    sampler_idx = {net.node_index[s]: k for k, s in enumerate(sites)}
    rel = np.nonzero((t >= release_window[0]) & (t < release_window[1]))[0]
    out_idx = np.nonzero((t >= output_window[0]) & (t < output_window[1]))[0]
    t_out = t[out_idx]
    n_out, n_s, n_k = len(t_out), len(sites), len(ks)
    ks = np.asarray(ks, float)
    X = cumulative_distance(net, PARAMS["hydraulics"]["min_velocity_m_s"])
    down = downstream_links(net)
    if split_fraction is None:
        split_fraction = _split_fractions(net, down)
    A = np.zeros((n_s, n_zones, n_k))
    dA = np.zeros_like(A)
    T = None if extended else np.zeros((n_s, n_zones, n_out, n_k))
    dT = None if extended else np.zeros_like(T)
    n_h = 24 * 5
    hist = np.zeros((n_s, n_zones, n_h)) if extended else None
    trunc = np.zeros((n_s, n_zones, n_k)) if extended else None
    released = np.zeros((n_zones,))
    source_nodes = [i for i in range(len(net.nodes)) if node_pop[i] > 0]
    K_EXT = int(np.argmin(np.abs(ks - K0)))

    def record(s_k, i, t_arr, bw):
        p = (t_arr - t_out[0]) / dt
        ok = np.isfinite(p) & (p >= 0) & (p <= n_out - 1)
        if not ok.any():
            return
        b0 = np.floor(p[ok]).astype(np.int64)
        frac = p[ok] - b0
        b1 = np.minimum(b0 + 1, n_out - 1)
        r = rel[ok]
        S = node_pop[i] * shape[r]
        tau = (t_arr[ok] - t[r]) / DAY
        z = node_zone[i]
        for b, wt in ((b0, (1.0 - frac) * bw[ok]), (b1, frac * bw[ok])):
            keep = wt > 0
            if not keep.any():
                continue
            val, tk, bk = wt[keep] * S[keep], tau[keep], b[keep]
            E = val[:, None] * np.exp(-tk[:, None] * ks[None, :])  # (n, n_k)
            dE = -tk[:, None] * ks[None, :] * E
            A[s_k, z] += E.sum(axis=0)
            dA[s_k, z] += dE.sum(axis=0)
            if extended:
                e = E[:, K_EXT]
                hist[s_k, z] += np.bincount(np.minimum((tk * 24).astype(int), n_h - 1), e, minlength=n_h)
                lost = (t[r][keep] + tk * DAY) >= 2 * DAY  # baseline rule (released in [0, D), see md)
                trunc[s_k, z] += E[lost].sum(axis=0)
            else:
                for j in range(n_k):
                    T[s_k, z, :, j] += np.bincount(bk, E[:, j], minlength=n_out)
                    dT[s_k, z, :, j] += np.bincount(bk, dE[:, j], minlength=n_out)

    for i in source_nodes:
        released[node_zone[i]] += (node_pop[i] * shape[rel]).sum()
        stack = [(i, t[rel].astype(float), np.ones(len(rel)))]
        while stack:
            n, te, bw = stack.pop()
            if n in sampler_idx:
                record(sampler_idx[n], i, te, bw)
            if n == o:
                continue
            for l in down[n]:
                w = bw * np.interp(np.nan_to_num(te, nan=t[-1]), t, split_fraction[l]) if l in split_fraction else bw
                if not np.any(w[np.isfinite(te)] >= min_branch_weight):
                    continue
                tl = _exit_times(t, X[l], net.length[l], te)
                if np.all(np.isnan(tl)):
                    continue
                stack.append((int(net.link_down[l]), tl, w))
    Q_out = np.stack([net.node_inflow(net.node_index[s])[out_idx] for s in sites])
    return dict(A=A, dA=dA, T=T, dT=dT, hist=hist, trunc=trunc, released=released, Q_out=Q_out, ks=ks)


def population_shares(net, sites, node_zone, node_pop, nz):
    """Each zone's share of the population upstream of each site (splits counted in full).

    ``p_share_dup`` repeats greenway_sensitivities.py, which uses transport.network.upstream_nodes
    as is: that function has no visited set, so on a DAG a node below a split that rejoins is
    listed once per path (247.7 k people upstream of WT6011 instead of 193.1 k). ``p_share`` uses
    each node once and is the population share used here.
    """
    out = {}
    for key, uniq in (("p_share", True), ("p_share_dup", False)):
        p = np.zeros((len(sites), nz))
        for i, s in enumerate(sites):
            up = upstream_nodes(net, s)
            up = np.unique(up) if uniq else np.asarray(up)
            p[i] = np.bincount(node_zone[up], weights=node_pop[up], minlength=nz)
        with np.errstate(invalid="ignore"):
            out[key] = p / p.sum(axis=1, keepdims=True)
    return out


def pshare(out_file: str, cache: str) -> None:
    net, outlet, sites, zone_names, zones, pop = load_network(out_file)
    node_zone = np.array([zone_names.index(zones.get(n, "rest")) for n in net.nodes])
    node_pop = np.array([pop.get(n, 0.0) for n in net.nodes])
    np.savez(Path(cache) / "pshare.npz", **population_shares(net, sites, node_zone, node_pop, len(zone_names)))


def build(out_file: str, cache: str) -> None:
    cache = Path(cache)
    cache.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    net, outlet, sites, zone_names, zones, pop = load_network(out_file)
    print(f"network read and pruned in {time.time() - t0:.0f} s", flush=True)
    node_zone = np.array([zone_names.index(zones.get(n, "rest")) for n in net.nodes])
    node_pop = np.array([pop.get(n, 0.0) for n in net.nodes])
    pattern = np.asarray(PARAMS["loading"]["diurnal_pattern"])
    shape_of = lambda tt: pattern[((DAY + tt) % DAY // 3600).astype(int)]
    nz = len(zone_names)
    common = dict(sites=np.array(sites), zones=np.array(zone_names),
                  **population_shares(net, sites, node_zone, node_pop, nz))

    down = downstream_links(net)
    splits = site_relevant_splits(net, sites, down)
    rows = []
    for sp_ in splits:
        up = upstream_nodes(net, sp_["node"])
        for l, f, r in zip(sp_["links"], sp_["frac"], sp_["reach"]):
            rows.append(dict(split_node=sp_["node"], link=net.links[l], to=net.nodes[net.link_down[l]],
                             mean_fraction=f, major=l == sp_["major"], population_upstream=node_pop[up].sum(),
                             sites_reached=r))
    pd.DataFrame(rows).to_csv(OUT / "transport_sensitivity_splits_perturbed.csv", index=False, float_format="%.5f")
    sf0 = _split_fractions(net, down)
    rng = np.random.default_rng(0)
    cases = {
        "base": None,
        "split_plus20": perturb_splits(sf0, splits, [SPLIT_DELTA] * len(splits)),
        "split_minus20": perturb_splits(sf0, splits, [-SPLIT_DELTA] * len(splits)),
        "split_random20": perturb_splits(sf0, splits, list(rng.choice([-SPLIT_DELTA, SPLIT_DELTA], len(splits)))),
    }
    for name, sf in cases.items():
        t0 = time.time()
        ks = K_LIST if name == "base" else [K0]
        r = march(net, sites, outlet, (0.0, 2 * DAY), (DAY, 2 * DAY), node_zone, node_pop, shape_of(net.t), nz,
                  ks, split_fraction=sf)
        np.savez(cache / f"{name}.npz", **{k: v for k, v in r.items() if v is not None}, **common)
        print(f"{name}: {time.time() - t0:.0f} s", flush=True)
    # Release window: periodic hydraulics, releases over one day (day 2), all arrivals for 3 more days kept.
    t0 = time.time()
    ext = periodic_extension(net, 3)
    r = march(ext, sites, outlet, (0.0, DAY), (0.0, ext.t[-1] + 0.5 * ext.dt), node_zone, node_pop,
              shape_of(ext.t), nz, [1e-9, K0], extended=True)
    np.savez(cache / "extended.npz", **{k: v for k, v in r.items() if v is not None}, **common)
    print(f"extended: {time.time() - t0:.0f} s", flush=True)


# ---------------------------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------------------------

def w_dk(d, j, mode="flow"):
    """W (sites x zones) and dk (sites) for k index j, as greenway_sensitivities computes them."""
    if mode == "flow":
        c, dc = d["A"][:, :, j], d["dA"][:, :, j]
    else:
        Q = d["Q_out"][:, None, :]
        c = (d["T"][:, :, :, j] / Q).mean(axis=2)
        dc = (d["dT"][:, :, :, j] / Q).mean(axis=2)
    C = c.sum(axis=1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        return c / C, dc.sum(axis=1) / C[:, 0]


def divert(d, j, alpha, sites):
    """OS2272-active: alpha of the mass (and flow) passing DIVERT_FROM leaves the WT1420 branch for OS2272."""
    A, dA = d["A"][:, :, j].copy(), d["dA"][:, :, j].copy()
    ix = {s: i for i, s in enumerate(sites)}
    src = ix[DIVERT_FROM]
    # Sites downstream of OS1629 on the WT1420 branch, other than the plant: those whose arriving
    # mass of the zone that dominates at OS1629 includes OS1629's.
    z01 = int(np.argmax(d["A"][src, :, 0]))
    downstream = [s for s in sites if s not in (DIVERT_FROM, "WT6011", "OS2272")
                  and d["A"][ix[s], z01, 0] >= 0.99 * d["A"][src, z01, 0]]
    for s in downstream:
        A[ix[s]] -= alpha * d["A"][src, :, j]
        dA[ix[s]] -= alpha * d["dA"][src, :, j]
    A[ix["OS2272"]] += alpha * d["A"][src, :, j]
    dA[ix["OS2272"]] += alpha * d["dA"][src, :, j]
    C = A.sum(axis=1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        return A / C, dA.sum(axis=1) / C[:, 0], downstream


def hypothesis_zones(zones, W_plant):
    """Indices of the hypothesis zones: rest is one when it carries at least greenway_design.REST_MIN
    of the plant composite (the rule of greenway_design.load). W_plant is the plant row (sites[0])."""
    import scenarios.greenway_design as gd

    return [i for i, n in enumerate(zones) if n != "rest" or W_plant[i] >= gd.REST_MIN]


def design(W_all, dk_all, sites, zones, base_plan):
    """Design summary from greenway_design's functions (flow-proportional, current sigma, k prior)."""
    import scenarios.greenway_design as gd

    z = hypothesis_zones(zones, W_all[0])
    ok = np.isfinite(W_all).all(axis=1)
    s_ok = [s for s, k in zip(sites, ok) if k]
    W, dk = W_all[ok][:, z], dk_all[ok]
    zn = [zones[i] for i in z]
    sigma = np.array([gd.NOISE["sigma_ln_plant"] if s in gd.NOISE["plant_sites"] else gd.NOISE["sigma_ln_upstream"]
                      for s in s_ok])
    J, H = gd.rows(W, dk)
    contrasts = [f"d{i + 1:02d}" for i in range(len(zn) - 1)]
    names = contrasts + ["m", "log_k"]
    ix = {s: i for i, s in enumerate(s_ok)}
    inlets = [s for s in INLETS if s in ix]

    def summ(counts):
        F = gd.fisher(J, counts, sigma)
        Ds, rank, S = gd.score(F, names, contrasts, np.vstack([J[sorted(counts)], gd.prior_row(J.shape[1])]))
        D = gd.discrimination(W, counts, sigma)
        off = D[~np.eye(len(D), dtype=bool)]
        sd = gd.zone_std(S, H) if rank == len(contrasts) else np.full(len(zn), np.nan)
        return dict(rank=rank, median_zone_sd=np.nanmedian(sd) if np.isfinite(sd).any() else np.nan,
                    max_zone_sd=np.nanmax(sd) if np.isfinite(sd).any() else np.nan,
                    pairs_separable=float((off >= gd.SEPARATION).mean()), min_separation=off.min())

    res = {}
    for label, counts in {
        "WWTP_7d": {ix["WT6011"]: 7},
        "inlets_7d": {ix[s]: 7 for s in inlets},
        "WWTP+inlets_7d": {**{ix["WT6011"]: 7}, **{ix[s]: 7 for s in inlets}},
        "all15_7d": {ix[s]: 7 for s in s_ok if s != "OS2272" or "OS2272" not in ix},
        "all_finite_7d": {i: 7 for i in range(len(s_ok))},
    }.items():
        for k, v in summ(counts).items():
            res[f"{label}:{k}"] = v
    res["n_inlets_with_signal"] = len(inlets)
    # Baseline greedy hot-spot plan (scenarios/greenway/greedy_hotspot.csv) evaluated on this W.
    bp = {ix[s]: n for s, n in base_plan.items() if s in ix}
    r = summ(bp)
    res["base_hotspot_plan:pairs_separable"] = r["pairs_separable"]
    res["base_hotspot_plan:min_separation"] = r["min_separation"]
    # Greedy hot-spot rerun on this W (same rule as greenway_design.main).
    def objective(counts):
        D = gd.discrimination(W, counts, sigma)
        off = D[~np.eye(len(D), dtype=bool)]
        return (int((off >= gd.SEPARATION).sum()), float(np.minimum(off / gd.SEPARATION, 1.0).sum()), float(off.min()))

    counts, n_pairs, best = {ix["WT6011"]: 1}, len(zn) * (len(zn) - 1), None
    for _ in range(60):
        best = max(((objective({**counts, c: counts.get(c, 0) + 1}), c) for c in range(len(s_ok))), key=lambda x: x[0])
        counts[best[1]] = counts.get(best[1], 0) + 1
        if best[0][0] == n_pairs:
            break
    res["greedy_hotspot:site_days"] = sum(counts.values())
    res["greedy_hotspot:pairs_separable"] = best[0][0] / n_pairs
    res["greedy_hotspot:distinct_sites"] = len(counts)
    res["greedy_hotspot:plan"] = "; ".join(f"{s_ok[c]}x{n}" for c, n in sorted(counts.items(), key=lambda x: -x[1]))
    return res


def analyse(cache: str) -> None:
    cache = Path(cache)
    base = dict(np.load(cache / "base.npz"))
    sites, zones = list(base["sites"]), list(base["zones"])
    ref = np.load(ROOT / "scenarios" / "greenway" / "sensitivities.npz")
    main = [i for i, s in enumerate(sites) if s in set(ref["sites"])]  # drops the auxiliary DIVERT_FROM
    all_sites, sites = sites, [sites[i] for i in main]
    trim = lambda W, dk: (W[main], dk[main])
    zi = hypothesis_zones(zones, w_dk(base, int(np.argmin(np.abs(np.array(base["ks"]) - K0))))[0][0])
    zn = [zones[i] for i in zi]
    ps = np.load(cache / "pshare.npz") if (cache / "pshare.npz").exists() else base
    p, p_dup = ps["p_share"], ps["p_share_dup"] if "p_share_dup" in ps else base["p_share"]
    pop_share = pd.read_csv(ROOT / "scenarios" / "zones" / "zones_summary.csv").set_index("zone")["share"]
    ks = list(base["ks"])
    jk0 = int(np.argmin(np.abs(np.array(ks) - K0)))
    hs = pd.read_csv(ROOT / "scenarios" / "greenway" / "greedy_hotspot.csv")["plan"].iloc[-1]
    base_plan = {a.split("x")[0]: int(a.split("x")[1]) for a in hs.split("; ")}

    # Check: reproduces scenarios/greenway/sensitivities.npz at the model k.
    assert sites == list(ref["sites"])
    chk = {}
    for mode in ("flow", "time"):
        W, dk = trim(*w_dk(base, jk0, mode))
        chk[f"W_{mode}"] = np.nanmax(np.abs(W - ref[f"W_{mode}"]))
        chk[f"dk_{mode}"] = np.nanmax(np.abs(dk - ref[f"dk_{mode}"]))
    print("max |difference| from scenarios/greenway/sensitivities.npz:", chk)

    # ---- Decay / apparent loss ------------------------------------------------------------
    plant_rows, site_rows, dk_rows, design_rows, plant_zone = [], {}, {}, [], {}
    p, p_dup = p[main], p_dup[main]
    for j, k in enumerate(ks):
        W, dk = trim(*w_dk(base, j))
        Wp = W[0, zi]
        ratio = Wp / p[0, zi]
        plant_zone[f"{k:.3g}"] = ratio
        plant_rows.append(dict(k_per_day=k, plant_max_abs_W_minus_pop=np.max(np.abs(Wp - p[0, zi])),
                               plant_min_ratio=ratio.min(), plant_min_ratio_zone=zn[int(ratio.argmin())],
                               plant_max_ratio=ratio.max(), plant_max_ratio_zone=zn[int(ratio.argmax())],
                               plant_max_abs_log_ratio=np.max(np.abs(np.log(ratio))),
                               plant_dk=dk[0], dk_min=np.nanmin(dk), dk_max=np.nanmax(dk),
                               plant_mean_attenuation=base["A"][0, zi, j].sum() / base["A"][0, zi, 0].sum()))
        site_rows[f"{k:.3g}"] = np.nanmax(np.abs(W - p), axis=1)
        if j == jk0:
            site_rows["k0_vs_duplicated_pop_share"] = np.nanmax(np.abs(W - p_dup), axis=1)
        dk_rows[f"{k:.3g}"] = dk
        if k > 1e-6:
            design_rows.append(dict(case=f"k={k:.3g}", **design(W, dk, sites, zones, base_plan)))
    item7_plant = pd.DataFrame(plant_rows)
    item7_sites = pd.DataFrame(site_rows, index=sites).rename_axis("site")
    item7_dk = pd.DataFrame(dk_rows, index=sites).rename_axis("site")
    item7_plant_zone = pd.DataFrame(plant_zone, index=zn).rename_axis("zone")
    item7_plant_zone.insert(0, "population_share", p[0, zi])
    item7_plant.to_csv(OUT / "transport_sensitivity_k_plant.csv", index=False, float_format="%.4f")
    item7_sites.to_csv(OUT / "transport_sensitivity_k_max_abs_W_minus_pop.csv", float_format="%.4f")
    item7_dk.to_csv(OUT / "transport_sensitivity_k_dlnC_dlnk.csv", float_format="%.4f")
    item7_plant_zone.to_csv(OUT / "transport_sensitivity_k_plant_ratio_by_zone.csv", float_format="%.4f")

    # ---- Flow splits ----------------------------------------------------------------------
    W0, dk0 = trim(*w_dk(base, jk0))
    split_rows = []
    cases = {"base (k=0.247)": (W0, dk0)}
    for name in ("split_plus20", "split_minus20", "split_random20"):
        d = dict(np.load(cache / f"{name}.npz"))
        cases[name] = trim(*w_dk(d, 0))
    for a in ALPHAS:
        W, dk, ds = divert(base, jk0, a, all_sites)
        cases[f"OS2272_active_alpha{a:g}"] = trim(W, dk)
    zdiv = int(np.argmax(base["A"][all_sites.index(DIVERT_FROM), :, 0]))
    print(f"diversion removes {DIVERT_FROM} mass (zone {zones[zdiv]}) from:", ds)
    i72 = sites.index("OS2272")
    for name, (W, dk) in cases.items():
        dW = np.abs(np.nan_to_num(W) - np.nan_to_num(W0))
        dW[i72] = 0.0  # OS2272: no zone signal in the base case; its new row is reported separately
        row = dict(case=name, max_abs_dW_any_site=dW.max(),
                   max_abs_dW_plant=dW[0].max(), max_abs_dW_WT1392=dW[1].max(), max_abs_dW_WT1420=dW[2].max(),
                   OS2272_has_signal=bool(np.isfinite(W[i72]).all()))
        row[f"OS2272_W_{zones[zdiv]}"] = W[i72, zdiv]
        for s in ds:
            if s in sites:
                row[f"max_abs_dW_{s}"] = dW[sites.index(s)].max()
        split_rows.append(row)
        if name != "base (k=0.247)":
            design_rows.append(dict(case=name, **design(W, dk, sites, zones, base_plan)))
    item14 = pd.DataFrame(split_rows)
    item14.to_csv(OUT / "transport_sensitivity_splits_dW.csv", index=False, float_format="%.4f")
    Wa, _, _ = divert(base, jk0, 1.0, all_sites)
    pd.DataFrame(Wa[:4][:, zi], index=sites[:4], columns=zn).rename_axis("site").to_csv(
        OUT / "transport_sensitivity_OS2272_active_inlet_W.csv", float_format="%.4f")
    designs = pd.DataFrame(design_rows)
    designs.to_csv(OUT / "transport_sensitivity_design.csv", index=False, float_format="%.4f")

    # ---- Release window -------------------------------------------------------------------
    e = dict(np.load(cache / "extended.npz"))
    je = int(np.argmin(np.abs(e["ks"] - K0)))
    A_full = e["A"][main][:, :, je]
    hist = e["hist"][main]
    over24 = hist[:, :, 24:].sum(axis=2)
    over48 = hist[:, :, 48:].sum(axis=2)
    rows = []
    for i, s in enumerate(sites):
        tot = A_full[i].sum()
        if tot <= 0:
            rows.append(dict(site=s))
            continue
        frac_z = np.where(A_full[i, zi] > 0, over24[i, zi] / np.where(A_full[i, zi] > 0, A_full[i, zi], 1), np.nan)
        W_full = A_full[i] / tot
        rows.append(dict(site=s, share_tau_gt_24h=over24[i].sum() / tot, share_tau_gt_48h=over48[i].sum() / tot,
                         share_dropped_by_baseline=e["trunc"][main[i], :, je].sum() / tot,
                         max_zone_share_tau_gt_24h=np.nanmax(frac_z), zone_of_max=zn[int(np.nanargmax(frac_z))],
                         max_abs_W_baseline_minus_W_full=np.nanmax(np.abs(W0[i] - W_full))))
    item15 = pd.DataFrame(rows)
    # Plant mass balance at k -> 0: share of the released mass that reaches WT6011 within 4 days.
    j0 = int(np.argmin(e["ks"]))
    bal = e["A"][0, :, j0].sum() / e["released"].sum()
    item15.to_csv(OUT / "transport_sensitivity_release_window.csv", index=False, float_format="%.5f")
    zone_over24 = pd.DataFrame(np.where(A_full[:, zi] > 0, over24[:, zi] / np.where(A_full[:, zi] > 0, A_full[:, zi], 1), np.nan),
                               index=sites, columns=zn).rename_axis("site")
    zone_over24.to_csv(OUT / "transport_sensitivity_release_window_by_zone.csv", float_format="%.5f")
    # tau distribution at the plant, mass-weighted, for the figure / md.
    tau_plant = hist[0, zi].sum(axis=0) / A_full[0, zi].sum()
    cum = np.cumsum(tau_plant)
    q = {f"tau_q{int(x * 100)}_h": int(np.searchsorted(cum, x)) + 1 for x in (0.5, 0.9, 0.99, 0.999)}
    print("plant mass reaching WT6011 within 4 d (k->0):", bal, q)

    figure(item7_plant_zone, item7_sites, item15, item14, sites)
    with pd.option_context("display.width", 250, "display.max_columns", 50, "display.max_colwidth", 200):
        for title, df in (("ITEM 7 plant", item7_plant), ("ITEM 7 max|W-p| by site", item7_sites),
                          ("ITEM 7 dlnC/dlnk", item7_dk), ("ITEM 7 plant W/p by zone", item7_plant_zone),
                          ("ITEM 14 dW", item14), ("DESIGN", designs.drop(columns=["greedy_hotspot:plan"])),
                          ("ITEM 15", item15)):
            print(f"\n== {title}\n{df.to_string(float_format=lambda x: f'{x:.4f}')}")
        print("\nplans:\n" + "\n".join(f"{c}: {p_}" for c, p_ in zip(designs["case"], designs["greedy_hotspot:plan"])))


def figure(plant_zone, site_dev, item15, item14, sites):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    seq = ["#c6dbef", "#6baed6", "#2171b5", "#08306b"]
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.6), constrained_layout=True)
    a = ax[0]
    x = np.arange(len(plant_zone))
    cols = [c for c in plant_zone.columns if c != "population_share" and float(c) > 1e-6]
    show = [c for c in cols if c in ("0.1", "1.2", "5", "13")]
    a.axhline(1.0, color="#888", lw=0.8)
    a.plot(x, plant_zone[f"{K0:.3g}"], color="#444", lw=1.5, marker="o", ms=3, label=f"k = {K0:.3g} (model)")
    for c, col in zip(show, seq):
        a.plot(x, plant_zone[c], color=col, lw=1.5, marker="o", ms=3, label=f"k = {c}")
    a.set_xticks(x, plant_zone.index, rotation=90)
    a.set_ylabel("plant W / population share")
    a.set_title("(a) Plant representation against k (d⁻¹)", loc="left", fontsize=10)
    a.legend(frameon=False, fontsize=8)
    a = ax[1]
    keep = [s for s in sites if s != "OS2272"]
    xs = np.arange(len(keep))
    a.plot(xs, site_dev.loc[keep, f"{K0:.3g}"], color="#444", lw=0, marker="o", ms=5, label=f"k = {K0:.3g}")
    for c, col in zip(show, seq):
        a.plot(xs, site_dev.loc[keep, c], color=col, lw=0, marker="o", ms=5, label=f"k = {c}")
    a.set_xticks(xs, keep, rotation=90)
    a.set_ylabel("max over zones |W − population share|")
    a.set_title("(b) Largest W departure at each site", loc="left", fontsize=10)
    a.legend(frameon=False, fontsize=8)
    a = ax[2]
    t15 = item15.set_index("site").loc[keep]
    a.bar(xs - 0.2, 100 * t15["share_tau_gt_24h"], 0.4, color="#2171b5", label="mass with τ > 24 h")
    a.bar(xs + 0.2, 100 * t15["share_dropped_by_baseline"], 0.4, color="#fd8d3c", label="dropped by the baseline window")
    a.set_xticks(xs, keep, rotation=90)
    a.set_ylabel("% of the site's day-3 mass")
    a.set_title("(c) Release window (k = 0.247 d⁻¹)", loc="left", fontsize=10)
    a.legend(frameon=False, fontsize=8)
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
    fig.savefig(OUT / "transport_sensitivity.png", dpi=150)


if __name__ == "__main__":
    if sys.argv[1] == "build":
        build(sys.argv[2], sys.argv[3])
    elif sys.argv[1] == "pshare":
        pshare(sys.argv[2], sys.argv[3])
    elif sys.argv[1] == "analyse":
        analyse(sys.argv[2])
    else:
        raise SystemExit(__doc__)
