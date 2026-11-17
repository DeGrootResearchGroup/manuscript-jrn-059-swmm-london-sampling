"""Adaptive sampling for a hot spot, with a posterior that allows for heavy-tailed errors, a background
between zones, and an unknown hot-spot factor.

Hypotheses. h = (set g of hot zones, factor kappa) for every set and kappa in KAPPAS. In the one-zone
analyses the sets are the single zones, with equal prior. In "robust, two hot zones" they are every
single zone and every pair of zones, the zones of a pair sharing one kappa, with prior P_TWO on the
pairs and 1 - P_TWO on the single zones, spread evenly within each. The variants "robust + null" add
h = null (no zone above the others) with prior P_NULL or 0.2. Without
an explicit null, a campaign with no hot spot mostly ends inconclusive, because a factor of 2 in one
zone is hard to tell from the background (false localizations are reported).

Observation model of the analysis, for composite c at site s(c) under hypothesis h:
    y_c = level + ln(1 + (kappa - 1) sum_{i in g} W_s,i) + (What_h u)_s + e_c,
    u ~ N(0, TAU_A^2 I) background log shedding of each zone, the same on every day,
    e_c ~ t_nu(scale s_s), nu = NU_PLANT at the plant and inlets and NU_UP upstream (Student-t fits
    to daily N1 residuals after the April 2023 extraction switch, scenarios/noise_scaling.py,
    give nu of about 5 at the plant and about 3 at the hospital site, the small-sewershed case
    taken for upstream sites), with the scale set so that the median absolute deviation
    matches the robust sigma of params.yaml;
What_h = the representation fractions under h (W_s,z f_z / sum_z W_s,z f_z), so u enters through its
linearization. The level has a flat prior. The marginal likelihood of h is the Laplace
approximation at the posterior mode of (level, u), found by iteratively reweighted least squares,
with the expected Fisher information of the t errors in the determinant.

Campaign. Each day the plant and K different upstream sites are sampled (no site twice on one
day). Sites are chosen one at a time to maximize sum_{h,h'} p_h p_h' [set(h) != set(h')]
(1 - exp(-D_hh'^2 / 8)), D the Gaussian separation of the predictions at the robust sigma (the null
counts as its own set; hypotheses that differ only in kappa need not be separated). With one-zone
sets, the campaign stops when one zone's posterior (summed over kappa) reaches STOP ("localized"),
when the null's reaches STOP ("no localized hot spot"), or after MAX_DAYS days ("inconclusive"). With
pairs, a zone is named when its probability of being hot (summed over every set holding it) reaches
STOP, and the campaign goes on until a second zone's does (the pair is named, "localized") or the
named zone alone reaches STOP ("localized"); otherwise it ends at MAX_DAYS with the zone named ("one
named") or none ("inconclusive"); see check_stop. The separation
counts the background: k composites at site s weigh k / (sigma_s^2 + k tau^2 sum_z W_s,z^2), since
the background is the same on every day and does not average out.

Truths simulated: t errors at the fitted nu (or Gaussian), background N(0, tau^2) per zone, a hot
zone at a given kappa (or none, or two: the campaign's zone and one other drawn at random), and
optionally a city-wide level that moves each day.

analysis="naive" is the simpler posterior (Gaussian, kappa = HOT known, no background, and no null),
for comparison.

This module holds the model and the campaign simulator; the analyses that run it are
greenway_localization.py, greenway_adaptive_lag.py, greenway_two_hot.py, and greenway_detection.py.
"""

import sys
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.stats import t as student_t

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import scenarios.greenway_design as gd  # noqa: E402
from scenarios.common import SEED, STREAM_CAMPAIGN, STREAM_FIXED  # noqa: E402

HOT = gd.HOT
KAPPAS = (2.0, 3.0, 5.0, 10.0)
P_NULL = 0.5
# PLACEHOLDER: no data measure the persistent background between zones; 0.3 on the log scale is assumed,
# and the mismatch runs of greenway_adaptive_lag.py test true values from 0.2 to 0.8.
TAU_A = 0.3
TAU_CAUTIOUS = 0.5  # a cautious analysis that allows for a larger background
LEVEL_PRECISION = 1e-8  # prior precision of the level: effectively flat
LEVEL_SD_STRESS = 0.3  # sd of the city-wide level that moves each day, in the stress test
LEVEL_CASE = f"realistic + level moving daily {LEVEL_SD_STRESS:g}"  # the label of that stress test


def campaign_rng(zone, rep: int, stream: int = STREAM_CAMPAIGN) -> np.random.Generator:
    """Random generator for replicate `rep` with the hot spot in `zone` (None: no hot spot). It depends only
    on SEED, the zone, the replicate number, and the stream, so a given campaign is drawn the same way by
    every script and setting, in any order, chunking, or number of worker processes, on any machine. The
    same setting therefore gives the same result wherever it is run, and different settings share their
    random draws."""
    return np.random.default_rng(np.random.SeedSequence([SEED, 0 if zone is None else int(zone) + 1, int(rep), int(stream)]))


NU_PLANT, NU_UP = 5.0, 3.0
STOP, MAX_DAYS = 0.95, 40
K_SWEEP = (1, 2, 3, 4, 6, 8)  # upstream analyses a day in the SI sweep, with every upstream site added
IRLS_STEPS = 20
SPD_MIN_H = 200  # hypotheses from which spd_solve is faster than np.linalg.solve (the two-zone analysis)
CHUNK = 10  # campaigns or fixed-plan replicates per worker job (14 jobs of 100 on 10 workers left 6 idle half the time)
_POOL = None


def pool(workers: int = 10) -> ProcessPoolExecutor:
    """One pool of worker processes for the whole run (starting one costs a few seconds, as every worker
    imports the scripts). Results do not depend on it: every replicate draws from campaign_rng."""
    global _POOL
    if _POOL is None or _POOL._max_workers != workers:
        if _POOL is not None:
            _POOL.shutdown()
        _POOL = ProcessPoolExecutor(max_workers=workers)
    return _POOL


def spd_solve(A: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Solve A x = b for a stack of symmetric positive definite A (H, p, p) and b (H, p) by Cholesky,
    vectorized over the stack (for many small systems, faster than np.linalg.solve, which loops over them)."""
    p = A.shape[1]
    At = np.ascontiguousarray(A.transpose(1, 2, 0))       # (p, p, H): stack index last
    L = np.zeros_like(At)
    for j in range(p):
        L[j, j] = np.sqrt(At[j, j] - (L[j, :j] ** 2).sum(axis=0))
        if j + 1 < p:
            L[j + 1:, j] = (At[j + 1:, j] - np.einsum("ikh,kh->ih", L[j + 1:, :j], L[j, :j])) / L[j, j]
    z = np.empty((p, A.shape[0]))
    for i in range(p):
        z[i] = (b[:, i] - (L[i, :i] * z[:i]).sum(axis=0)) / L[i, i]
    x = np.empty_like(z)
    for i in reversed(range(p)):
        x[i] = (z[i] - (L[i + 1:, i] * x[i + 1:]).sum(axis=0)) / L[i, i]
    return x.T


def t_scale(sigma: np.ndarray, nu: np.ndarray) -> np.ndarray:
    """Scale of a t_nu error whose median absolute deviation equals that of N(0, sigma^2)."""
    return sigma * 0.6745 / student_t.ppf(0.75, nu)


ANALYSES = {
    # The simpler analysis: Gaussian at the robust sigma, kappa known (HOT), no background, and no null.
    "naive": dict(t=False, tau=0.0, kappas=None, p_null=0.0),
    # The base case: t errors, background, and kappa unknown.
    "robust": dict(t=True, tau=TAU_A, kappas=KAPPAS, p_null=0.0),
    # With an explicit hypothesis of no localized hot spot.
    # The same with a larger background allowed for (TAU_CAUTIOUS).
    "robust, cautious background": dict(t=True, tau=TAU_CAUTIOUS, kappas=KAPPAS, p_null=0.0),
    "robust + null 0.5": dict(t=True, tau=TAU_A, kappas=KAPPAS, p_null=P_NULL),
    "robust + null 0.2": dict(t=True, tau=TAU_A, kappas=KAPPAS, p_null=0.2),
    # Decomposition of what each part costs.
    "t only": dict(t=True, tau=0.0, kappas=None, p_null=0.0),
    "background only": dict(t=False, tau=TAU_A, kappas=None, p_null=0.0),
    "kappa unknown only": dict(t=False, tau=0.0, kappas=KAPPAS, p_null=0.0),
    # Up to two hot zones: every single zone and every pair of zones, the zones of a pair sharing one
    # factor from KAPPAS (for tractability; the method does not require a shared factor), with prior
    # P_TWO on two hot zones and 1 - P_TWO on one, spread evenly within each.
    "robust, two hot zones": dict(t=True, tau=TAU_A, kappas=KAPPAS, p_null=0.0, max_hot=2),
}
P_TWO = 0.5


class Model:
    """Hypotheses and the analysis model for one W, sigma and analysis (a key of ANALYSES)."""

    def __init__(self, W, sigma, plant_mask, analysis="robust"):
        a = ANALYSES[analysis]
        self.W, self.sigma, self.analysis = W, sigma, analysis
        n_s, nz = W.shape
        self.nz = nz
        self.nu_true = np.where(plant_mask, NU_PLANT, NU_UP)  # t errors of the simulated truth
        self.scale_true = t_scale(sigma, self.nu_true)        # and their scale at each site
        kappas = a["kappas"] or (HOT,)
        # Hypothesis sets of hot zones: every single zone and, with max_hot = 2, every pair. A hypothesis
        # is a set and a factor; its label is the index of its set in self.sets.
        self.sets = [(i,) for i in range(nz)]
        if a.get("max_hot", 1) >= 2:
            self.sets += list(combinations(range(nz), 2))
        kap = [k for _ in self.sets for k in kappas]
        lab = [g for g in range(len(self.sets)) for _ in kappas]
        n_alt = len(kap)
        size = np.array([len(self.sets[g]) for g in lab])
        if a.get("max_hot", 1) >= 2:
            prior = np.where(size == 1, (1 - P_TWO) / (size == 1).sum(), P_TWO / (size == 2).sum())
        else:
            prior = np.full(n_alt, 1.0 / n_alt)
        if a["p_null"] > 0:
            kap.append(1.0); lab.append(-1)
            self.log_prior = np.r_[np.log((1 - a["p_null"]) * prior), np.log(a["p_null"])]
        else:
            self.log_prior = np.log(prior)
        if a["t"]:
            self.nu = self.nu_true.astype(float)
            self.scale = t_scale(sigma, self.nu)
        else:
            self.nu = np.full(n_s, np.inf)
            self.scale = sigma.copy()
        self.tau = a["tau"] if a["tau"] > 0 else 1e-4
        self.kappa, self.label = np.array(kap), np.array(lab)
        H = len(kap)
        F = np.ones((H, nz))
        for h in range(H):
            if lab[h] >= 0:
                F[h, list(self.sets[lab[h]])] = kap[h]
        mix = W[:, None, :] * F[None, :, :]                   # (sites, H, zones)
        tot = mix.sum(axis=2)
        self.Y = np.log(tot)                                  # (sites, H); the null row is 0
        self.What = mix / tot[:, :, None]                     # (sites, H, zones)
        # Pairs of hypotheses for the site choice of the adaptive campaigns, each pair i < j once: the
        # gain sums a term that is symmetric in i and j and zero for i = j, so each pair is counted twice
        # (the weight 2 in mask). Dsite holds Y_i - Y_j at each site for each pair.
        self.pair_i, self.pair_j = np.triu_indices(H, 1)
        self.Dsite = self.Y[:, self.pair_i] - self.Y[:, self.pair_j]   # (sites, pairs)
        self.var_sel = sigma**2
        # Background variance a site's composites share on every day (persistent, so repeat days
        # don't average it out): tau^2 sum_z W_s,z^2.
        self.var_bg = self.tau**2 * (W**2).sum(axis=1)
        self.mask = 2.0 * (self.label[self.pair_i] != self.label[self.pair_j])
        # Design of the analysis at each site (every composite of a site has the same row): Xs (H, sites, p)
        # = [1, What], and the outer products of its rows, flattened (H, sites, p^2), so that X^T diag(w) X
        # is a sum over sites weighted by each site's summed weight.
        self.Xs = np.concatenate([np.ones((H, n_s, 1)), self.What.transpose(1, 0, 2)], axis=2)
        p = self.Xs.shape[2]
        self.XX = (self.Xs[..., :, None] * self.Xs[..., None, :]).reshape(H, n_s, p * p)
        self.P = np.diag(np.r_[LEVEL_PRECISION, np.full(p - 1, 1 / self.tau**2)])

    def pair_weights(self, post: np.ndarray) -> np.ndarray:
        """Weight of each pair of hypotheses in the site choice: post_i post_j for hypotheses of
        different sets, doubled (see mask)."""
        return post[self.pair_i] * post[self.pair_j] * self.mask

    def log_posterior(self, idx: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Log posterior over hypotheses (normalized) for samples at sites idx with values y."""
        nu, s = self.nu[idx], self.scale[idx]
        gauss = not np.isfinite(nu).any()
        R0 = (y[:, None] - self.Y[idx]).T                     # (H, n)
        H, n_s, p = self.Xs.shape
        # X^T diag(w) X and X^T (w R0) are sums over sites of each site's summed weights (every composite
        # of a site has the same design row): G (n, sites) maps each composite to its site.
        G = (idx[:, None] == np.arange(n_s)).astype(float)
        if gauss:
            info = 1 / s**2
            w = info
        else:
            info = (nu + 1) / ((nu + 3) * s**2)
            w = 1 / s**2
        for _ in range(1 if gauss else IRLS_STEPS):
            wsum = np.broadcast_to(w @ G, (H, n_s)) if w.ndim == 1 else w @ G   # (H, sites)
            A = (wsum[:, None, :] @ self.XX).reshape(H, p, p) + self.P
            b = (((w * R0) @ G)[:, None, :] @ self.Xs)[:, 0]
            theta = spd_solve(A, b) if H >= SPD_MIN_H else np.linalg.solve(A, b[..., None])[..., 0]
            if gauss:
                break
            r = R0 - (self.Xs @ theta[..., None])[..., 0][:, idx]
            w = (nu + 1) / (nu * s**2 + r**2)
        r = R0 - (self.Xs @ theta[..., None])[..., 0][:, idx]
        if gauss:
            nll = 0.5 * (r**2 / s**2).sum(axis=1)
        else:
            nll = ((nu + 1) / 2 * np.log1p(r**2 / (nu * s**2))).sum(axis=1)
        nll += 0.5 * (theta[:, 1:] ** 2).sum(axis=1) / self.tau**2
        A = ((info @ G)[None, None, :] @ self.XX).reshape(H, p, p) + self.P
        lp = self.log_prior - nll - 0.5 * np.linalg.slogdet(A)[1]
        return lp - np.logaddexp.reduce(lp)

    def zone_probs(self, lp: np.ndarray) -> tuple[np.ndarray, float]:
        """Probability of each hypothesis set (summed over kappa), and of the null. With one hot zone
        per hypothesis the sets are the zones, in zone order."""
        post = np.exp(lp)
        pz = np.bincount(self.label[self.label >= 0], weights=post[self.label >= 0], minlength=len(self.sets))
        return pz, float(post[self.label < 0].sum())

    def zone_marginals(self, lp: np.ndarray) -> np.ndarray:
        """Probability that each zone is hot, summed over every set that contains it."""
        ps, _ = self.zone_probs(lp)
        out = np.zeros(self.nz)
        for g, s in enumerate(self.sets):
            out[list(s)] += ps[g]
        return out

    def set_index(self, zones) -> int:
        """Index in self.sets of the set of hot zones (-1 for none, or for a set the model lacks)."""
        key = tuple(sorted(int(z) for z in zones))
        return self.sets.index(key) if key in self.sets else -1


def check_stop(model, lp, first, sd, day):
    """The stopping rule, applied each time new results are known. Returns (the index in model.sets of
    the set named, or None to go on; first), where first records (zone, site-days, day) the first time a
    zone is named.

    With one hot zone per hypothesis, a zone is named, and the campaign stops, when its probability
    reaches STOP. With up to two hot zones, a zone is named when its probability of being hot, summed over
    every set that contains it, reaches STOP; the campaign goes on until a second zone's also reaches STOP
    (the pair is named) or the set holding the named zone alone reaches STOP (one hot zone is decided)."""
    ps, _ = model.zone_probs(lp)
    if len(model.sets) == model.nz:
        if ps.max() >= STOP:
            g = int(ps.argmax())
            return g, first or (g, sd, day)
        return None, first
    marg = model.zone_marginals(lp)
    if first is None and marg.max() >= STOP:
        first = (int(marg.argmax()), sd, day)
    hot = np.flatnonzero(marg >= STOP)
    if len(hot) >= 2:
        return model.set_index(hot[np.argsort(-marg[hot])[:2]]), first
    alone = [g for g, s in enumerate(model.sets) if len(s) == 1 and ps[g] >= STOP]
    if alone:
        return alone[0], first
    return None, first


def simulate(model, truth_lf, rng, plant, upstream, K, noise="t", level_sd=0.0, info=None):
    """One campaign. truth_lf: true log shedding of each zone. Returns (outcome, set named, site-days,
    days); outcome is 'localized' (a set decided by check_stop), 'one named' (a zone named but whether there
    is a second not decided by MAX_DAYS), 'null', or 'inconclusive'. info: a dict that, if given, receives
    "first", the (zone, site-days, day) of the first zone named, or None."""
    W, sig, nu_true = model.W, model.sigma, model.nu_true
    level = rng.normal(0, 1.0)
    idx, y = [], []
    lp = model.log_prior - np.logaddexp.reduce(model.log_prior)
    n = np.zeros(len(W))
    A0, A1, A2 = 0.0, np.zeros_like(model.Dsite[0]), np.zeros_like(model.Dsite[0])

    first = None

    def w_eff(c, k):
        """Information weight of k composites at site c: noise averages over days, background doesn't."""
        return k / (model.var_sel[c] + k * model.var_bg[c])

    def add(c):
        nonlocal A0, A1, A2
        dw = w_eff(c, n[c] + 1) - w_eff(c, n[c])
        dc = model.Dsite[c]
        n[c] += 1
        A0, A1, A2 = A0 + dw, A1 + dw * dc, A2 + dw * dc**2

    for day in range(1, MAX_DAYS + 1):
        post = np.exp(lp)
        pw = model.pair_weights(post)
        todays = [plant]
        add(plant)
        for _ in range(K):
            best, bc = -1.0, None
            for c in upstream:
                if c in todays:
                    continue
                dw = w_eff(c, n[c] + 1) - w_eff(c, n[c])
                dc = model.Dsite[c]
                D2 = (A2 + dw * dc**2) - (A1 + dw * dc) ** 2 / (A0 + dw)
                g = (pw * (1 - np.exp(-np.maximum(D2, 0) / 8))).sum()
                if g > best:
                    best, bc = g, c
            todays.append(bc)
            add(bc)
        shift = rng.normal(0, level_sd) if level_sd else 0.0
        for c in todays:
            mu = np.log(W[c] @ np.exp(truth_lf))
            if noise == "t":
                e = model.scale_true[c] * rng.standard_t(nu_true[c])
            else:
                e = sig[c] * rng.normal()
            idx.append(c); y.append(level + shift + mu + e)
        lp = model.log_posterior(np.array(idx), np.array(y))
        g, first = check_stop(model, lp, first, len(idx), day)
        if info is not None:
            info["first"] = first
        if g is not None:
            return "localized", g, len(idx), day
        if model.zone_probs(lp)[1] >= STOP:
            return "null", -1, len(idx), day
    pz, pn = model.zone_probs(lp)
    return ("one named" if first else "inconclusive"), int(pz.argmax()), len(idx), MAX_DAYS


def outcome(model, true_zones, oc, named, sd, days, first=None):
    """One campaign's result row: (truth, outcome, set named, correct, site-days, days, one of two named
    alone, a wrong zone named, a first zone named, the first zone named is hot, its site-days, its day).
    truth is the index of the true set of hot zones in model.sets, -1 for no hot spot, and -2 for a set the
    model does not hold (two hot zones under a one-zone model). Correct means the set decided is exactly
    the true set. first is (zone, site-days, day) from check_stop, or None."""
    tz = {int(z) for z in true_zones}
    g = -1 if not tz else model.set_index(tz)
    if tz and g < 0:
        g = -2
    named_set = set(model.sets[named]) if named >= 0 else set()
    loc = oc == "localized"
    ok = loc and named_set == tz
    partial = loc and len(tz) == 2 and len(named_set) == 1 and named_set <= tz
    wrong = loc and bool(named_set - tz)
    if first is None:
        f = (0, 0, np.nan, np.nan)
    else:
        f = (1, int(first[0] in tz), first[1], first[2])
    return (g, oc, named, int(ok), sd, days, int(partial), int(wrong), *f)


def fixed_plan(model, truth_lf, rng, counts, noise="t"):
    """Analyse a fixed plan with the model's posterior; returns the zone named (argmax of the
    zone posterior, or -1 if the null is more probable) and whether its posterior reaches STOP."""
    W, sig, nu_true = model.W, model.sigma, model.nu_true
    idx = np.array([c for c, n in counts.items() for _ in range(n)])
    mu = np.log(W[idx] @ np.exp(truth_lf))
    if noise == "t":
        e = model.scale_true[idx] * rng.standard_t(nu_true[idx])
    else:
        e = sig[idx] * rng.normal(size=len(idx))
    lp = model.log_posterior(idx, rng.normal() + mu + e)
    pz, pn = model.zone_probs(lp)
    g, first = check_stop(model, lp, None, len(idx), 0)
    return (int(pz.argmax()) if pz.max() >= pn else -1), g is not None and g == int(pz.argmax()), first


def second_zone(rng, nz, zone) -> int:
    """With two hot zones, the second: one of the other zones, drawn at random. Every zone is then the
    first hot zone of the same number of campaigns, and the pairs are equally likely."""
    return int(rng.choice([q for q in range(nz) if q != zone]))


def truth(rng, nz, hot=None, kappa=HOT, tau=0.0, second=None):
    lf = rng.normal(0, tau, nz) if tau else np.zeros(nz)
    for z in (hot, second):
        if z is not None:
            lf[z] += np.log(kappa)
    return lf


def _campaigns(args):
    (W, sigma, plant_mask, analysis, plant, upstream, K, zone, n_rep, rep0, kw) = args
    model = Model(W, sigma, plant_mask, analysis)
    out = []
    for r in range(n_rep):
        rng = campaign_rng(zone, rep0 + r)
        z, z2 = zone, second_zone(rng, W.shape[1], zone) if kw.get("two_hot") else None
        lf = truth(rng, W.shape[1], hot=z, kappa=kw.get("kappa", HOT), tau=kw.get("tau", 0.0), second=z2)
        info = {}
        oc, named, sd, days = simulate(model, lf, rng, plant, upstream, K, noise=kw.get("noise", "t"),
                                       level_sd=kw.get("level_sd", 0.0), info=info)
        out.append(outcome(model, [q for q in (z, z2) if q is not None], oc, named, sd, days, info.get("first")))
    return out


def run_campaigns(W, sigma, plant_mask, plant, upstream, K, n_rep, analysis="robust", null=False,
                  workers=10, **kw):
    """Campaigns for every true zone (or n_rep per zone under the null). Returns a list of
    (true zone, outcome, zone named, localized correctly, site-days, days)."""
    nz = W.shape[1]
    zones = [None] * nz if null else list(range(nz))
    # Replicates are numbered per zone; the null campaigns (no zone) are numbered on through the jobs.
    jobs = [(W, sigma, plant_mask, analysis, plant, upstream, K, z, min(CHUNK, n_rep - c),
             (j * n_rep if null else 0) + c, kw)
            for j, z in enumerate(zones) for c in range(0, n_rep, CHUNK)]
    return [r for part in pool(workers).map(_campaigns, jobs) for r in part]


def summarise(rows) -> dict:
    """Summary of result rows from outcome(). truth -1 marks campaigns with no hot spot."""
    a = np.array([(r[0], r[1] == "localized", r[1] == "null", r[1] in ("inconclusive", "one named"), r[3], r[4],
                   r[5], r[6], r[7], r[8], r[9], r[10], r[11]) for r in rows], dtype=float)
    zone, loc, nul, inc, ok, sd, days, partial, wrong, fn, fok, fsd, fdays = a.T
    d = dict(site_days_median=np.median(sd), site_days_mean=sd.mean(), site_days_p90=np.quantile(sd, 0.9),
             days_median=np.median(days), localized=loc.mean(), null_declared=nul.mean(), inconclusive=inc.mean())
    if (zone != -1).any():
        d["correct"] = ok.mean()
        d["correct_given_localized"] = ok.sum() / max(loc.sum(), 1)
        d["correct_min_zone"] = min(ok[zone == z].mean() for z in np.unique(zone))
        d["one_of_two_alone"] = partial.mean()
        d["wrong_zone_named"] = wrong.mean()
        # The first zone named (with one hot zone per hypothesis, the zone the campaign stops on).
        d["first_named"] = fn.mean()
        d["first_correct"] = fok.mean()
        d["first_correct_given_named"] = fok.sum() / max(fn.sum(), 1)
        d["first_site_days_median"] = np.nanmedian(fsd) if fn.any() else np.nan
        d["first_days_median"] = np.nanmedian(fdays) if fn.any() else np.nan
    else:
        d["false_localization"] = loc.mean()
    return d


def _fixed(args):
    (W, sigma, plant_mask, analysis, counts, zone, rep0, n_rep, kw) = args
    model = Model(W, sigma, plant_mask, analysis)
    hits = conf = first_ok = 0
    for r in range(rep0, rep0 + n_rep):
        rng = campaign_rng(zone, r, STREAM_FIXED)
        z, z2 = zone, second_zone(rng, W.shape[1], zone) if kw.get("two_hot") else None
        lf = truth(rng, W.shape[1], hot=z, kappa=kw.get("kappa", HOT), tau=kw.get("tau", 0.0), second=z2)
        named, sure, first = fixed_plan(model, lf, rng, counts, noise=kw.get("noise", "t"))
        tz = {int(q) for q in (z, z2) if q is not None}
        ok = named >= 0 and set(model.sets[named]) == tz
        hits += ok
        conf += sure and ok
        first_ok += first is not None and first[0] in tz
    return zone, hits, conf, first_ok


def fixed_accuracy(W, sigma, plant_mask, counts, n_rep, analysis="robust", workers=10, **kw):
    """Per zone: P(the most probable set is the true one), P(it is and check_stop decides it), and
    P(a zone is named by check_stop and is hot)."""
    jobs = [(W, sigma, plant_mask, analysis, counts, z, c, min(CHUNK, n_rep - c), kw)
            for z in range(W.shape[1]) for c in range(0, n_rep, CHUNK)]
    tot = np.zeros((W.shape[1], 3), dtype=int)
    for z, *k in pool(workers).map(_fixed, jobs):
        tot[z] += k
    return [tuple(int(k) / n_rep for k in t) for t in tot]
