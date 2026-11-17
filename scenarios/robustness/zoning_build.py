"""Candidate sites and zonings that do not depend on each other, and their population-incidence W.

In the coupled design the zones are cut at the candidate sites, so the results mix the effect of
the zoning with that of the site set; here each is defined without reference to the other.

Candidate sets
- "current<m>": the m sites of scenarios/greenway/sensitivities.npz that receive flow (the plant, the
  sewers sampled at the plant, and the cut nodes of the paper's zoning). This is the coupled baseline.
- "large": maintenance holes with no drop structure (DSRM 3.15.17; has_drop == False, unknown
  excluded) and access not 'Private', that are either a flow-monitor maintenance hole with >= 1,000 people
  upstream or have 2-25 % of the catchment population upstream; thinned so that no two kept sites
  are nested with upstream populations within 10 % of each other (flow monitors kept first, then
  the band in order of decreasing upstream population); plus the plant WT6011 and zoning_common.INLETS
  (plant noise of config/params.yaml). Defined without reference to any zoning.

Zonings (hypothesis zones; a 'rest' zone below REST_MIN of the population, scenarios/common.py, is not
a hypothesis and stays in the background, as in greenway_design.load)
- cur<n>: scenarios/zones/zones_proposed.csv, the paper's zoning, n its hypothesis zones
  (zoning_common.current_names).
- da13, n4, n8, n20, n26: the propose_zones rule (the most uniform partition of each sampled sewer
  arriving at the plant) with 13, 4, 8, 20, and 26 zones. At 4 zones each arriving sewer is one zone.
- ct13: a planning-area proxy blind to the network: whole 2021 census tracts (CensusMapper 'ruid' of
  each DA) grouped into 13 compact, population-balanced zones by recursive bisection of the tract
  centroids (each split along the longer axis, at the population quantile that gives the halves
  their share of zones). A node's people are split by DA, so a node can belong to several zones.
- onm14: the ON-Marg material-resources zoning of scenarios/equity/zoning_onm_material (14 zones),
  which already exists, so it is plugged in as is.

W: population incidence with SWMM max-flow split fractions (zoning_common, mode "split"); checked
against the transport W_flow at the paper's sites.

Reads: the network and census through zoning_common, scenarios/zones/zones_proposed.csv,
scenarios/equity/zoning_onm_material/zones_proposed.csv, and scenarios/greenway/sensitivities.npz.
Writes (scenarios/robustness/): zoning_candidates.csv, zoning_<name>.csv (membership; cur<n> is the
paper's zoning), zoning_summary.csv, zoning_W_check.csv, zoning_W.npz. zoning_W.npz is also read by
scenarios/greenway_localization.py and make_paper_values.py (the incidence check of the paper's sites);
zoning_summary.csv feeds the zone counts of the zoning-resolution values of the SI (ZoneRes*N).
Run: python scenarios/robustness/zoning_build.py (minutes: one zone search per rule zoning).
"""

import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import zoning_common as zc  # noqa: E402
from scenarios.common import REST_MIN  # noqa: E402 (zoning_common puts the repository root on sys.path)

OUT = zc.OUT
BAND = (0.02, 0.25)
FM_MIN_PEOPLE = 1000.0
NEST_RATIO = 0.90


def candidates() -> pd.DataFrame:
    net, G, nodes, ix = zc.network()
    anc = zc.ancestors()
    pop = zc.node_population().to_numpy()
    tot = pop.sum()
    up = np.array([pop[a].sum() for a in anc])
    N = net.nodes.loc[nodes]
    ok = (N.node_type.eq("maintenance_hole") & N.has_drop.eq(False).fillna(False)
          & ~N.access.isin(["Private"])).to_numpy()
    fm = N.flow_monitor.eq(True).fillna(False).to_numpy()
    band = (up / tot >= BAND[0]) & (up / tot <= BAND[1])
    sets = {}

    def aset(i):
        if i not in sets:
            sets[i] = set(anc[i].tolist())
        return sets[i]

    kept = [i for i in np.flatnonzero(fm & ok & (up >= FM_MIN_PEOPLE))]
    reason = {i: "flow_monitor" for i in kept}
    for i in sorted(np.flatnonzero(band & ok & ~np.isin(np.arange(len(nodes)), kept)), key=lambda i: -up[i]):
        if any((i in aset(k) or k in aset(i)) and min(up[i], up[k]) / max(up[i], up[k]) >= NEST_RATIO for k in kept):
            continue
        kept.append(i)
        reason[i] = "band"
    for s in [zc.OUTLET] + zc.INLETS:
        if ix[s] not in reason:
            kept.insert(0, ix[s])
        reason[ix[s]] = "plant" if s == zc.OUTLET else "inlet"
    df = pd.DataFrame({"node": [nodes[i] for i in kept], "reason": [reason[i] for i in kept],
                       "people_upstream": up[kept], "share_upstream": up[kept] / tot})
    df["access"] = N.access.reindex(df.node).to_numpy()
    df["sigma"] = zc.site_sigma(df.node)
    stats = dict(band_nodes=int(band.sum()), band_ok=int((band & ok).sum()), flow_monitors=int(fm.sum()),
                 flow_monitors_ok=int((fm & ok).sum()), flow_monitors_kept=int((df.reason == "flow_monitor").sum()))
    return df.sort_values("people_upstream", ascending=False).reset_index(drop=True), stats


def ct_zoning(n_zones: int = 13) -> pd.Series:
    """DA id -> zone by recursive bisection of census-tract centroids."""
    t = zc.node_da_population()
    cen = zc.da_centroids()
    da_pop = t.groupby("da")["population"].sum()
    d = cen.reindex(da_pop.index).assign(pop=da_pop)
    ct = d.groupby("ct").apply(lambda g: pd.Series({"x": np.average(g.x, weights=g["pop"]),
                                                     "y": np.average(g.y, weights=g["pop"]),
                                                     "pop": g["pop"].sum()}))
    groups = []

    def split(cts: pd.DataFrame, k: int):
        if k == 1 or len(cts) == 1:
            groups.append(list(cts.index))
            return
        axis = "x" if np.ptp(cts.x) >= np.ptp(cts.y) else "y"
        s = cts.sort_values(axis)
        k1 = k // 2
        cum = s["pop"].cumsum() / s["pop"].sum()
        cut = int(np.clip(np.searchsorted(cum.to_numpy(), k1 / k) + 1, 1, len(s) - 1))
        # choose the cut that best matches the share among neighbours
        best = min(range(max(1, cut - 2), min(len(s) - 1, cut + 2) + 1),
                   key=lambda c: abs(cum.iloc[c - 1] - k1 / k))
        split(s.iloc[:best], k1)
        split(s.iloc[best:], k - k1)

    split(ct, n_zones)
    ct_zone = {c: f"C{i + 1:02d}" for i, g in enumerate(groups) for c in g}
    return d["ct"].map(ct_zone).rename("zone")


# Zonings by the propose_zones rule: name -> number of zones.
RULE_ZONES = {"da13": 13, "n4": 4, "n8": 8, "n20": 20, "n26": 26}
# Worker processes for the zone searches, which are independent (each is the same computation as in one process).
WORKERS = int(os.environ.get("ZONING_WORKERS", min(len(RULE_ZONES), max(1, (os.cpu_count() or 2) // 2))))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    net, G, nodes, ix = zc.network()
    pop = zc.node_population()
    tot = pop.sum()
    cand, stats = candidates()
    cand.to_csv(OUT / "zoning_candidates.csv", index=False, float_format="%.4f")
    print(stats, "large candidate set:", len(cand), cand.reason.value_counts().to_dict())

    d = np.load(zc.ROOT / "scenarios" / "greenway" / "sensitivities.npz")
    ok = np.isfinite(d[f"W_{zc.gd.COMPOSITE}"]).all(axis=1)
    current = [s for s, k in zip(d["sites"], ok) if k]
    sets = {zc.CURRENT_SITES: list(map(str, current)), "large": list(cand.node)}

    zonings, summary = {}, []
    cur = pd.read_csv(zc.ROOT / "scenarios" / "zones" / "zones_proposed.csv", index_col="node")["zone"]
    zonings[zc.CUR] = ("node", cur)
    if WORKERS > 1:  # the longest searches (most zones) first
        with ProcessPoolExecutor(max_workers=WORKERS) as ex:
            futures = {name: ex.submit(zc.propose_cuts, k) for name, k in sorted(RULE_ZONES.items(), key=lambda x: -x[1])}
            found = {name: futures[name].result() for name in RULE_ZONES}
    else:
        found = {name: zc.propose_cuts(k) for name, k in RULE_ZONES.items()}
    for name, k in RULE_ZONES.items():
        z, cuts = found[name]
        print(f"{name}:", [c for _, c, _ in cuts[:-1]], flush=True)
        zonings[name] = ("node", z)
        for zn, n, p in cuts:
            summary.append(dict(zoning=name, zone=zn, cut_node=n, population=p, share=p / tot))
    eq = pd.read_csv(zc.ROOT / "scenarios" / "equity" / "zoning_onm_material" / "zones_proposed.csv", index_col="node")["zone"]
    zonings["onm14"] = ("node", eq)
    zonings["ct13"] = ("da", ct_zoning(13))

    Wout = {}
    for name, (kind, memb) in zonings.items():
        memb.rename_axis(kind).rename("zone").to_csv(OUT / f"zoning_{name}.csv")
        Z, zones = zc.zone_matrix(memb) if kind == "node" else zc.zone_matrix_da(memb)
        share = Z.sum(axis=0) / tot
        keep = [k for k, (zn, s) in enumerate(zip(zones, share)) if not (zn == "rest" and s < REST_MIN)]
        if name in (zc.CUR, "onm14", "ct13"):
            for k, zn in enumerate(zones):
                summary.append(dict(zoning=name, zone=zn, cut_node="", population=Z[:, k].sum(), share=share[k]))
        for sname, sites in sets.items():
            for mode in ("split", "full"):
                A = zc.incidence(sites, mode)
                W = zc.W_from(A, Z)[:, keep]
                Wout[f"{name}|{sname}|{mode}"] = W
        Wout[f"{name}|zones"] = np.array([zones[k] for k in keep])
        Wout[f"{name}|Z"] = Z[:, keep]
        print(f"{name}: {len(keep)} hypothesis zones, shares {np.round(share[keep], 3).tolist()}")
    for sname, sites in sets.items():
        Wout[f"sites|{sname}"] = np.array(sites)
    Wout["nodes"] = np.array(nodes)
    np.savez_compressed(OUT / "zoning_W.npz", **Wout)
    summ = pd.DataFrame(summary)
    summ["nodes"] = [int((zonings[r.zoning][1] == r.zone).sum()) if zonings[r.zoning][0] == "node" else np.nan
                     for r in summ.itertuples()]
    summ.to_csv(OUT / "zoning_summary.csv", index=False, float_format="%.4f")

    # Check against the transport W at the paper's sites, on the paper's zoning.
    zn_t = list(d["zones"])
    Z, _ = zc.zone_matrix(cur, zn_t)
    rows = []
    for mode in ("split", "full"):
        W = zc.W_from(zc.incidence(sets[zc.CURRENT_SITES], mode), Z)
        diff = np.abs(W - d[f"W_{zc.gd.COMPOSITE}"][ok])
        for s, r in zip(sets[zc.CURRENT_SITES], diff):
            rows.append(dict(mode=mode, site=s, max_abs_diff_vs_W_flow=r.max()))
    rows += [dict(mode="p_share (sensitivities.npz)", site=s, max_abs_diff_vs_W_flow=r.max())
             for s, r in zip(sets[zc.CURRENT_SITES], np.abs(d["p_share"][ok] - d[f"W_{zc.gd.COMPOSITE}"][ok]))]
    chk = pd.DataFrame(rows)
    chk.to_csv(OUT / "zoning_W_check.csv", index=False, float_format="%.4f")
    print(chk.groupby("mode").max_abs_diff_vs_W_flow.agg(["max", "median"]))


if __name__ == "__main__":
    main()
