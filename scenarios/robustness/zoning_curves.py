"""Resolution against budget with zones and candidate sites decoupled (each defined without
reference to the other), from the population-incidence W of scenarios/robustness/zoning_W.npz (zoning_build.py).

For every zoning x candidate set (W = population incidence, max-flow split fractions):

1. Greedy hot-spot plan by site-days: the rule of greenway_localization.greedy_hotspot (start with
   WT6011 x 1; add the site-day that separates the most zone pairs at >= 2 sigma, then the largest
   sum of min(D/2, 1), then the largest minimum separation), continued to BUDGET site-days, with an
   incremental version of greenway_design.discrimination (checked against it).
2. Probability of correct localization (Monte Carlo, accuracy(), the Gaussian case of
   greenway_localization.accuracy: hot spot = one whole zone x HOT, Gaussian errors with the design
   noise of config/params.yaml, unknown common level, ML over the zone hypotheses) along the greedy plan.
3. Identifiability by distinct sites (1 day each): greedy on (contrast rank, Ds) with the Fisher
   information of J = [W H, 1] (no decay nuisance: incidence W has none); records the sites needed
   for full contrast rank (greenway_design._rank, rtol 1e-4), the max zone sd there, and the sites
   needed for every zone sd <= 1.0 (ln units, 1 day each).
4. Sub-zone hot spots: a random cluster of contiguous DAs (seed DA, then nearest DA centroids,
   until 2,000-5,000 people) or a random subtree (a node with 2,000-5,000 people upstream). Its
   people shed (a) HOT x, or (b) as much excess as a whole-zone hot spot of the mean zone size.
   Observations come from the cluster; the classifier still chooses among whole-zone hypotheses.
   Scored as correct when the named zone holds the plurality of the cluster's people; also the
   mean share of the cluster's people inside the named zone.
Random numbers (stream STREAM_ZONING of scenarios/common.py): the accuracy of each zoning, site set,
budget, and hot-spot zone; the clusters of each kind (the same clusters for every zoning and site set);
and the noise of each zoning, site set, cluster kind, intensity, budget, and cluster each draw from
their own generator, with the ids of ZONING_ID, SET_ID, CLUSTER_ID, and INTENSITY_ID.

Reads: scenarios/robustness/zoning_W.npz, zoning_<name>.csv, zoning_candidates.csv, and the network and
census through zoning_common.
Writes (scenarios/robustness/): zoning_curves.csv, zoning_resolution.csv, zoning_rank.csv,
zoning_subzone.csv, zoning_plans.csv, zoning_curves.png, zoning_resolution.png,
zoning_subzone.png, zoning_maps.png.
Feeds the zoning-resolution and sub-zone values of the SI (make_paper_values.py, ZoneRes*, ZoneLarge*,
and SubZone*: zoning_resolution.csv and zoning_subzone.csv).
Run: python scenarios/robustness/zoning_curves.py (about four minutes).
"""

import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from scipy.linalg import null_space

sys.path.insert(0, str(Path(__file__).resolve().parent))
import zoning_common as zc  # noqa: E402
import scenarios.greenway_design as gd  # noqa: E402 (zoning_common puts the repository root on sys.path)
from scenarios.common import METRIC_CRS, STREAM_ZONING, generator  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUT = zc.OUT
MODE = "split"
BUDGET = 100
CHECK = [1, 2, 3, 4, 5, 7, 10, 13, 15, 20, 25, 30, 40, 50, 60, 70, 80, 100]
N_REP = 400
SUB_BUDGETS = [10, 20, 30, 50, 100]
N_CLUSTERS, N_NOISE = 300, 20
SD_TARGET = 1.0
CUR, CURRENT_SITES = zc.CUR, zc.CURRENT_SITES  # the paper's zoning and site set, named with their counts
N_CUR, N_CURRENT_SITES = int(CUR[3:]), int(CURRENT_SITES[7:])
ZONINGS = ["n4", "n8", CUR, "da13", "ct13", "onm14", "n20", "n26"]
LABEL = {"n4": "4 zones (one per arriving sewer)", "n8": "8 zones (rule)", CUR: f"{N_CUR} zones (paper)", "da13": "13 zones (rule)",
         "ct13": "13 census-tract zones", "onm14": "ON-Marg zones", "n20": "20 zones (rule)", "n26": "26 zones (rule)"}
COLOUR = dict(zip(ZONINGS, ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]))
MARKER = dict(zip(ZONINGS, ["o", "s", "^", "v", "D", "P", "X", "*"]))
N_LARGE = len(pd.read_csv(OUT / "zoning_candidates.csv"))
SETS = {CURRENT_SITES: f"{N_CURRENT_SITES} sites of the paper (cut nodes + plant + inlets)",
        "large": f"{N_LARGE} decoupled candidates"}
# Fixed identifiers of the cases in the random stream.
ZONING_ID = {zn: k for k, zn in enumerate(["n4", "n8", "cur", "da13", "ct13", "onm14", "n20", "n26"])}
ZONING_ID[CUR] = ZONING_ID.pop("cur")
SET_ID = {CURRENT_SITES: 0, "large": 1}
CLUSTER_ID = {"da": 0, "subtree": 1}
INTENSITY_ID = {"x5": 0, "equal_load": 1}


class Disc:
    """Incremental weighted, level-profiled separations D_ij (= greenway_design.discrimination)."""

    def __init__(self, W, sigma):
        self.Y = zc.predictions(W)  # sites x zones
        self.w = 1.0 / sigma**2
        self.d = self.Y[:, :, None] - self.Y[:, None, :]  # sites x nz x nz
        nz = W.shape[1]
        self.S0, self.S1, self.S2 = 0.0, np.zeros((nz, nz)), np.zeros((nz, nz))

    def add(self, c):
        self.S0 += self.w[c]; self.S1 += self.w[c] * self.d[c]; self.S2 += self.w[c] * self.d[c] ** 2

    def trial(self):
        """D for adding each candidate: (sites, nz, nz)."""
        S0 = self.S0 + self.w[:, None, None]
        S1 = self.S1[None] + self.w[:, None, None] * self.d
        S2 = self.S2[None] + self.w[:, None, None] * self.d**2
        return np.sqrt(np.clip(S2 - S1**2 / S0, 0, None))


def greedy(W, sigma, plant, budget=BUDGET):
    nz = W.shape[1]
    off = ~np.eye(nz, dtype=bool)
    g = Disc(W, sigma)
    g.add(plant)
    counts, steps = {plant: 1}, [(1, {plant: 1}, 0.0)]
    for _ in range(budget - 1):
        D = g.trial()[:, off]  # sites x pairs
        k1 = (D >= gd.SEPARATION).sum(axis=1)
        k2 = np.minimum(D / gd.SEPARATION, 1).sum(axis=1)
        k3 = D.min(axis=1)
        c = int(np.lexsort((-k3, -k2, -k1))[0])
        g.add(c)
        counts[c] = counts.get(c, 0) + 1
        steps.append((sum(counts.values()), dict(counts), k1[c] / off.sum()))
    return steps


def accuracy(W, sigma, counts, ids, n_rep=N_REP):
    """Confusion matrix of the whole-zone hot spot with Gaussian errors and an unknown common level (the
    Gaussian case of greenway_localization.accuracy). The hot spot in zone i draws from
    generator(STREAM_ZONING, 0, *ids, i)."""
    idx = np.array([c for c, n in counts.items() for _ in range(n)])
    Y, s = zc.predictions(W)[idx], sigma[idx]
    nz = W.shape[1]
    conf = np.zeros((nz, nz))
    for i in range(nz):
        rng = generator(STREAM_ZONING, 0, *ids, i)
        y = Y[:, i][None, :] + rng.normal(size=(n_rep, len(idx))) * s[None, :] + rng.normal(0, 1.0, (n_rep, 1))
        conf[i] = np.bincount(zc.classify(y, Y, 1.0 / s**2), minlength=nz) / n_rep
    return conf


def rank_greedy(W, sigma):
    nz = W.shape[1]
    H = null_space(np.ones((1, nz)))
    J = np.column_stack([W @ H, np.ones(len(W))])
    chosen, out = [], dict(full_rank_sites=np.nan, max_sd_at_full_rank=np.nan, sites_sd_target=np.nan)
    achievable = gd._rank(J) - 1
    F = np.zeros((nz, nz))
    for step in range(len(W)):
        best = None
        for c in range(len(W)):
            if c in chosen:
                continue
            Ft = F + np.outer(J[c], J[c]) / sigma[c] ** 2
            Jp = J[chosen + [c]]
            r = gd._rank(Jp) - gd._rank(Jp[:, nz - 1:])
            S = Ft[:nz - 1, :nz - 1] - np.outer(Ft[:nz - 1, -1], Ft[-1, :nz - 1]) / max(Ft[-1, -1], 1e-12)
            key = (r, np.linalg.slogdet(S + 1e-9 * np.eye(nz - 1))[1])
            if best is None or key > best[0]:
                best = (key, c, Ft, S)
        (r, _), c, F, S = best
        chosen.append(c)
        if r == nz - 1:
            sd = gd.zone_std(S, H)
            if np.isnan(out["full_rank_sites"]):
                out["full_rank_sites"] = len(chosen)
                out["max_sd_at_full_rank"] = float(np.nanmax(sd))
                out["median_sd_at_full_rank"] = float(np.nanmedian(sd))
            if np.nanmax(sd) <= SD_TARGET:
                out["sites_sd_target"] = len(chosen)
                break
    Fall = (J / sigma[:, None]).T @ (J / sigma[:, None])
    Sall = Fall[:nz - 1, :nz - 1] - np.outer(Fall[:nz - 1, -1], Fall[-1, :nz - 1]) / Fall[-1, -1]
    sd_all = gd.zone_std(Sall, H) if achievable == nz - 1 else np.full(nz, np.nan)
    out["max_sd_all_candidates_1day"] = float(np.nanmax(sd_all)) if np.isfinite(sd_all).any() else np.nan
    out["achievable_contrast_rank"] = achievable
    out["contrasts"] = nz - 1
    return out


def cluster_tables(zoning, zones, memb_kind, memb):
    """Long table (node index, da, population, zone index) for the zoning."""
    _, _, nodes, ix = zc.network()
    t = zc.node_da_population().copy()
    t["i"] = t["node"].map(ix)
    zi = {z: k for k, z in enumerate(zones)}
    key = t["node"] if memb_kind == "node" else t["da"]
    t["z"] = key.map(memb).map(zi).fillna(-1).astype(int)
    return t


def draw_clusters(t, kind, n):
    """n random clusters of the kind; the draws depend on the kind only (generator(STREAM_ZONING, 1, kind))."""
    rng = generator(STREAM_ZONING, 1, CLUSTER_ID[kind])
    anc = zc.ancestors()
    pop = zc.node_population().to_numpy()
    out = []
    if kind == "da":
        cen = zc.da_centroids()
        da_pop = t.groupby("da")["population"].sum()
        da_pop = da_pop[da_pop >= 50]
        xy = cen.reindex(da_pop.index)[["x", "y"]].to_numpy()
        ids = da_pop.index.to_numpy()
        for _ in range(n):
            s = rng.integers(len(ids))
            order = np.argsort(np.hypot(*(xy - xy[s]).T))
            target = rng.uniform(2000, 5000)
            cum = np.cumsum(da_pop.to_numpy()[order])
            k = int(np.searchsorted(cum, target)) + 1
            out.append(t["da"].isin(set(ids[order[:k]])).to_numpy())
    else:
        up = np.array([pop[a].sum() for a in anc])
        pool = np.flatnonzero((up >= 2000) & (up <= 5000))
        for _ in range(n):
            members = set(anc[rng.choice(pool)].tolist())
            out.append(t["i"].isin(members).to_numpy())
    return out


def subzone(W, sigma, A, t, nz, plans, clusters, factor_mode, ids):
    """Sub-zone hot spots; the noise of budget b and cluster j draws from
    generator(STREAM_ZONING, 2, *ids, INTENSITY_ID[factor_mode], b, j)."""
    pop_up = A @ zc.node_population().to_numpy()
    Yall = zc.predictions(W)
    tot = zc.node_population().sum()
    res = {b: [] for b in plans}
    for j, mask in enumerate(clusters):
        sub = t[mask]
        zc_vec = np.zeros(A.shape[1])
        np.add.at(zc_vec, sub["i"].to_numpy(), sub["population"].to_numpy())
        cp = zc_vec.sum()
        share = (A @ zc_vec) / pop_up
        f = gd.HOT if factor_mode == "x5" else 1 + (gd.HOT - 1) * (tot / nz) / cp
        mu_all = np.log1p((f - 1) * share)
        zpop = np.bincount(sub["z"].clip(0), weights=sub["population"] * (sub["z"] >= 0), minlength=nz)
        truth = int(np.argmax(zpop))
        for b, counts in plans.items():
            idx = np.array([c for c, n in counts.items() for _ in range(n)])
            w = 1 / sigma[idx] ** 2
            rng = generator(STREAM_ZONING, 2, *ids, INTENSITY_ID[factor_mode], b, j)
            y = mu_all[idx][None, :] + rng.normal(size=(N_NOISE, len(idx))) * sigma[idx][None, :] \
                + rng.normal(0, 1, (N_NOISE, 1))
            k = zc.classify(y, Yall[idx], w)
            res[b].append(((k == truth).mean(), (zpop[k] / cp).mean(), zpop[truth] / cp, cp))
    return res


def main() -> None:
    d = np.load(OUT / "zoning_W.npz")
    # Check the incremental separation against greenway_design.discrimination.
    W0 = d[f"{CUR}|large|{MODE}"]
    sig0 = zc.site_sigma(list(d["sites|large"]))
    counts = {0: 2, 5: 1, 9: 3}
    g = Disc(W0, sig0)
    for c, n in counts.items():
        for _ in range(n):
            g.add(c)
    D_ref = gd.discrimination(W0, counts, sig0)
    D_inc = np.sqrt(np.clip(g.S2 - g.S1**2 / g.S0, 0, None))
    assert np.allclose(D_ref, D_inc, atol=1e-8), np.abs(D_ref - D_inc).max()

    curves, rankrows, subrows, planrows = [], [], [], []
    for zn in ZONINGS:
        zones = list(d[f"{zn}|zones"])
        nz = len(zones)
        memb_kind = "da" if zn == "ct13" else "node"
        memb = pd.read_csv(OUT / f"zoning_{zn}.csv", index_col=0, dtype={0: str})["zone"]
        if memb_kind == "da":
            memb.index = memb.index.astype(str)
        t = cluster_tables(zn, zones, memb_kind, memb)
        for sname in SETS:
            sites = list(d[f"sites|{sname}"])
            W = d[f"{zn}|{sname}|{MODE}"]
            sigma = zc.site_sigma(sites)
            plant = sites.index(zc.OUTLET)
            steps = greedy(W, sigma, plant)
            for sd, cnt, frac in steps:
                if sd in CHECK:
                    conf = accuracy(W, sigma, cnt, (ZONING_ID[zn], SET_ID[sname], sd))
                    acc = np.diag(conf)
                    curves.append(dict(zoning=zn, zones=nz, sites=sname, site_days=sd, distinct_sites=len(cnt),
                                       pairs_2sigma=frac, correct_mean=acc.mean(), correct_min=acc.min(),
                                       worst_zone=zones[int(acc.argmin())]))
                    planrows.append(dict(zoning=zn, sites=sname, site_days=sd,
                                         plan="; ".join(f"{sites[c]}x{n}" for c, n in sorted(cnt.items(), key=lambda x: -x[1]))))
            r = rank_greedy(W, sigma)
            all_pairs = next((sd for sd, _, f in steps if f >= 1.0), np.nan)
            rankrows.append(dict(zoning=zn, zones=nz, sites=sname, candidates=len(sites), **r,
                                 greedy_all_pairs_2sigma_site_days=all_pairs))
            print(zn, sname, rankrows[-1])
            A = zc.incidence(sites, MODE)
            plans = {b: steps[b - 1][1] for b in SUB_BUDGETS}
            for ckind in ("da", "subtree"):
                clusters = draw_clusters(t, ckind, N_CLUSTERS)
                for fm in ("x5", "equal_load"):
                    res = subzone(W, sigma, A, t, nz, plans, clusters, fm,
                                  (ZONING_ID[zn], SET_ID[sname], CLUSTER_ID[ckind]))
                    for b, v in res.items():
                        v = np.array(v)
                        subrows.append(dict(zoning=zn, zones=nz, sites=sname, cluster=ckind, intensity=fm,
                                            site_days=b, correct_zone=v[:, 0].mean(),
                                            share_in_named_zone=v[:, 1].mean(),
                                            plurality_share=v[:, 2].mean(), cluster_people=np.median(v[:, 3]),
                                            straddling=(v[:, 2] < 0.9).mean()))
    cur = pd.DataFrame(curves)
    cur.to_csv(OUT / "zoning_curves.csv", index=False, float_format="%.4f")
    pd.DataFrame(planrows).to_csv(OUT / "zoning_plans.csv", index=False)
    rk = pd.DataFrame(rankrows)
    sub = pd.DataFrame(subrows)
    sub.to_csv(OUT / "zoning_subzone.csv", index=False, float_format="%.4f")

    # Resolution table: site-days to reach P(correct) thresholds (linear interpolation on the curve).
    res = []
    for (zn, sname), g in cur.groupby(["zoning", "sites"], sort=False):
        row = dict(zoning=zn, zones=int(g.zones.iloc[0]), sites=sname)
        for thr in (0.8, 0.9, 0.95):
            hit = g[g.correct_mean >= thr]
            row[f"site_days_{int(thr * 100)}"] = hit.site_days.min() if len(hit) else np.nan
        for b in (10, 30, 100):
            row[f"correct_at_{b}"] = float(g.loc[g.site_days == b, "correct_mean"].iloc[0])
            row[f"distinct_at_{b}"] = int(g.loc[g.site_days == b, "distinct_sites"].iloc[0])
        res.append(row)
    res = pd.DataFrame(res).merge(rk, on=["zoning", "zones", "sites"])
    res.to_csv(OUT / "zoning_resolution.csv", index=False, float_format="%.4f")
    rk.to_csv(OUT / "zoning_rank.csv", index=False, float_format="%.4f")
    print(res.to_string())
    figures(cur, res, sub)
    maps(d)


def figures(cur, res, sub):
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                         "grid.color": "0.9", "grid.linewidth": 0.6, "font.size": 9})
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, (sname, title) in zip(axes, SETS.items()):
        for zn in ZONINGS:
            g = cur[(cur.zoning == zn) & (cur.sites == sname)]
            ax.plot(g.site_days, g.correct_mean, color=COLOUR[zn], lw=2, marker=MARKER[zn], ms=5, label=LABEL[zn])
        ax.set_xscale("log")
        ax.set_xticks([1, 3, 10, 30, 100]); ax.set_xticklabels(["1", "3", "10", "30", "100"])
        ax.axhline(0.9, color="0.5", lw=0.8, ls="--")
        ax.set_title(title, loc="left", fontsize=10)
        ax.set_xlabel("site-days (greedy hot-spot plan, plant first)")
    axes[0].set_ylabel("P(correct zone), whole-zone hot spot")
    axes[1].legend(frameon=False, fontsize=8, loc="lower right")
    fig.suptitle("Localization against budget: zones decoupled from sites (population-incidence W, "
                 f"σ {zc.SIG_PLANT:g} plant/inlets, {zc.SIG_UP:g} upstream, hot spot ×{gd.HOT:g})",
                 fontsize=10, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(OUT / "zoning_curves.png", dpi=150)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    rule = ["n4", "n8", "da13", "n20", "n26"]
    budget_colour = {10: "#2a78d6", 30: "#eb6834", 100: "#1baf7a"}
    for sname, ls, mk in ((CURRENT_SITES, "--", "o"), ("large", "-", "s")):
        short = SETS[sname].split(" (")[0]
        g = res[(res.sites == sname) & res.zoning.isin(rule)].sort_values("zones")
        for b, colr in budget_colour.items():
            axes[0].plot(g.zones, g[f"correct_at_{b}"], ls=ls, marker=mk, color=colr, lw=2, ms=5,
                         label=f"{b} site-days, {short}")
        sd = g.max_sd_at_full_rank.where(g.max_sd_at_full_rank.notna())
        axes[1].plot(g.zones, g.max_sd_all_candidates_1day, ls=ls, marker=mk, color="#6250d6", lw=2, ms=5,
                     label=f"every candidate 1 day, {short}")
        axes[1].plot(g.zones, sd, ls=ls, marker=mk, color="#e87ba4", lw=2, ms=5,
                     label=f"first full-rank plan (sites = zones), {short}")
    for r in res[res.zoning.isin([CUR, "ct13", "onm14"])].itertuples():
        mk = "o" if r.sites == CURRENT_SITES else "s"
        axes[0].scatter(r.zones + (0.25 if r.zoning == "onm14" else 0), r.correct_at_30, marker=mk,
                        facecolor="white", edgecolor="#eb6834", zorder=5, s=28)
    axes[0].text(26, 0.03, f"open markers: {CUR} ({N_CUR}), ct13 (13) and onm14 (14) at 30 site-days", fontsize=7,
                 color="0.3", ha="right")
    axes[0].set_xlabel("number of zones (propose_zones rule)")
    axes[0].set_ylabel("P(correct zone), greedy plan")
    axes[0].set_ylim(0, 1.03); axes[0].legend(frameon=False, fontsize=7, loc="lower left")
    axes[0].set_title("Resolution against budget", loc="left", fontsize=10)
    axes[1].set_yscale("log"); axes[1].axhline(1.0, color="0.6", lw=0.8, ls=":")
    axes[1].set_xlabel("number of zones (propose_zones rule)")
    axes[1].set_ylabel("worst zone sd of ln f (Cramér-Rao, 1 day/site)")
    axes[1].legend(frameon=False, fontsize=7, loc="upper left")
    axes[1].set_title("Conditioning, not rank: worst zone sd (missing = rank-deficient)", loc="left", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "zoning_resolution.png", dpi=150)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, fm in zip(axes, ("x5", "equal_load")):
        g = sub[(sub.sites == "large") & (sub.intensity == fm) & (sub.cluster == "da")]
        for zn in ZONINGS:
            h = g[g.zoning == zn]
            ax.plot(h.site_days, h.correct_zone, color=COLOUR[zn], marker=MARKER[zn], lw=2, ms=5, label=LABEL[zn])
        ax.set_xscale("log"); ax.set_xticks(SUB_BUDGETS); ax.set_xticklabels(map(str, SUB_BUDGETS))
        ax.set_xlabel("site-days (greedy plan, large candidate set)")
        ax.set_title("cluster people shed ×5" if fm == "x5" else "cluster sheds the excess of a mean-size zone hot spot",
                     loc="left", fontsize=10)
    axes[0].set_ylabel("P(named zone holds most of the cluster)")
    axes[1].legend(frameon=False, fontsize=8)
    fig.suptitle("Sub-zone hot spots: random DA clusters of 2,000–5,000 people", fontsize=10, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(OUT / "zoning_subzone.png", dpi=150)


def maps(d):
    net, G, nodes, _ = zc.network()
    N = net.nodes.loc[nodes].to_crs(METRIC_CRS)
    x, y = N.geometry.x.to_numpy(), N.geometry.y.to_numpy()
    cand = pd.read_csv(OUT / "zoning_candidates.csv")
    C = N.loc[cand.node]
    tab = plt.get_cmap("tab20").colors + plt.get_cmap("tab20b").colors
    fig, axes = plt.subplots(2, 4, figsize=(16, 8.5))
    for ax, zn in zip(axes.flat, ZONINGS):
        Z = d[f"{zn}|Z"]
        dom = np.where(Z.sum(axis=1) > 0, Z.argmax(axis=1), -1)
        cols = np.array([tab[k % len(tab)] if k >= 0 else (0.85, 0.85, 0.85) for k in dom])
        ax.scatter(x, y, s=1.2, c=cols, linewidths=0)
        ax.scatter(C.geometry.x, C.geometry.y, s=9, facecolor="none", edgecolor="k", linewidths=0.5)
        ax.set_title(LABEL[zn], fontsize=9, loc="left"); ax.set_aspect("equal"); ax.axis("off")
    fig.suptitle("Zonings (nodes coloured by dominant zone; grey: no population) and the "
                 f"{len(cand)} decoupled candidate sites (circles)", fontsize=10, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(OUT / "zoning_maps.png", dpi=130)


if __name__ == "__main__":
    main()
