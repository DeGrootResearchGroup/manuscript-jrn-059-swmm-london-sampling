"""Adaptive sampling for a hot spot, with a posterior that carries the model's known weaknesses.

The first version (scenarios/greenway_localisation.py, before this file) used a Gaussian likelihood
at the robust sigma, a hot-spot factor fixed at the value that generated the data, no background
variation between zones, and no hypothesis of "no localized hot spot". Its stopping rule was then
calibrated only when the data followed that model exactly, and it could sample one site twice on the
same day as if the two were independent composites.

Hypotheses. h = (zone i, factor kappa) for every zone and kappa in KAPPAS, with equal prior. The
variants "robust + null" add h = null (no zone above the others) with prior P_NULL or 0.2. Without
an explicit null, a campaign with no hot spot mostly ends inconclusive, because a factor of 2 in one
zone is hard to tell from the background (false localizations are reported).

Observation model of the analysis, for composite c at site s(c) under hypothesis h:
    y_c = level + ln(1 + (kappa - 1) W_s,i) + (What_h u)_s + e_c,
    u ~ N(0, TAU_A^2 I) background log shedding of each zone, the same on every day,
    e_c ~ t_nu(scale s_s), nu = NU_PLANT at the plant and inlets and NU_UP upstream (Student-t fits
    to daily N1 residuals after the April 2023 extraction switch, scenarios/review/noise_scaling.py,
    give nu of about 5-6 at the plant and about 3 at a hospital site, the small-sewershed case
    taken for upstream sites), with the scale set so that the median absolute deviation
    matches the robust sigma of params.yaml;
What_h = the representation fractions under h (W_s,z f_z / sum_z W_s,z f_z), so u enters through its
linearization. The level has a flat prior. The marginal likelihood of h is the Laplace
approximation at the posterior mode of (level, u), found by iteratively reweighted least squares,
with the expected Fisher information of the t errors in the determinant.

Campaign. Each day the plant and K different upstream sites are sampled (no site twice on one
day). Sites are chosen one at a time to maximize sum_{h,h'} p_h p_h' [zone(h) != zone(h')]
(1 - exp(-D_hh'^2 / 8)), D the Gaussian separation of the predictions at the robust sigma (the null
counts as its own zone; hypotheses that differ only in kappa need not be separated). The campaign
stops when one zone's posterior (summed over kappa) reaches STOP ("localised"), when the null's
reaches STOP ("no localized hot spot"), or after MAX_DAYS days ("inconclusive"). The separation
counts the background: k composites at site s weigh k / (sigma_s^2 + k tau^2 sum_z W_s,z^2), since
the background is the same on every day and does not average out.

Truths simulated: t errors at the fitted nu (or Gaussian), background N(0, tau^2) per zone, a hot
zone at a given kappa (or none, or two), and optionally a city-wide level that moves each day.

analysis="naive" reproduces the first version's posterior (Gaussian, kappa = HOT known, no
background, and no null) for comparison.
"""

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.stats import t as student_t

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import scenarios.greenway_design as gd  # noqa: E402

HOT = gd.HOT
KAPPAS = (2.0, 3.0, 5.0, 10.0)
P_NULL = 0.5
TAU_A = 0.3
TAU_CAUTIOUS = 0.5  # a cautious analysis that allows for a larger background
NU_PLANT, NU_UP = 5.0, 3.0
STOP, MAX_DAYS = 0.95, 40
IRLS_STEPS = 20


def t_scale(sigma: np.ndarray, nu: np.ndarray) -> np.ndarray:
    """Scale of a t_nu error whose median absolute deviation equals that of N(0, sigma^2)."""
    return sigma * 0.6745 / student_t.ppf(0.75, nu)


ANALYSES = {
    # The first version: Gaussian at the robust sigma, kappa known (HOT), no background, and no null.
    "naive": dict(t=False, tau=0.0, kappas=None, p_null=0.0),
    # The analysis the robustness checks call for (base case): t errors, background, and kappa unknown.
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
}


class Model:
    """Hypotheses and the analysis model for one W, sigma and analysis (a key of ANALYSES)."""

    def __init__(self, W, sigma, plant_mask, analysis="robust"):
        a = ANALYSES[analysis]
        self.W, self.sigma, self.analysis = W, sigma, analysis
        n_s, nz = W.shape
        self.nz = nz
        self.nu_true = np.where(plant_mask, NU_PLANT, NU_UP)  # t errors of the simulated truth
        kappas = a["kappas"] or (HOT,)
        kap, lab = [k for _ in range(nz) for k in kappas], [i for i in range(nz) for _ in kappas]
        n_alt = len(kap)
        if a["p_null"] > 0:
            kap.append(1.0); lab.append(-1)
            self.log_prior = np.r_[np.full(n_alt, np.log((1 - a["p_null"]) / n_alt)), np.log(a["p_null"])]
        else:
            self.log_prior = np.full(n_alt, -np.log(n_alt))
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
                F[h, lab[h]] = kap[h]
        mix = W[:, None, :] * F[None, :, :]                   # (sites, H, zones)
        tot = mix.sum(axis=2)
        self.Y = np.log(tot)                                  # (sites, H); the null row is 0
        self.What = mix / tot[:, :, None]                     # (sites, H, zones)
        D = self.Y[:, :, None] - self.Y[:, None, :]           # (sites, H, H)
        self.Dsite, self.var_sel = D, sigma**2
        # Background variance a site's composites share on every day (persistent, so repeat days
        # don't average it out): tau^2 sum_z W_s,z^2.
        self.var_bg = self.tau**2 * (W**2).sum(axis=1)
        self.mask = (self.label[:, None] != self.label[None, :]).astype(float)

    def log_posterior(self, idx: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Log posterior over hypotheses (normalized) for samples at sites idx with values y."""
        nu, s = self.nu[idx], self.scale[idx]
        gauss = not np.isfinite(nu).any()
        R0 = (y[:, None] - self.Y[idx]).T                     # (H, n)
        X = np.concatenate([np.ones((len(self.kappa), len(idx), 1)),
                            self.What[idx].transpose(1, 0, 2)], axis=2)  # (H, n, p)
        p = X.shape[2]
        P = np.diag(np.r_[1e-8, np.full(p - 1, 1 / self.tau**2)])
        if gauss:
            info = 1 / s**2
            w = np.broadcast_to(info, R0.shape)
        else:
            info = (nu + 1) / ((nu + 3) * s**2)
            w = np.broadcast_to(1 / s**2, R0.shape)
        theta = np.zeros((len(self.kappa), p))
        for _ in range(1 if gauss else IRLS_STEPS):
            A = np.einsum("hnp,hn,hnq->hpq", X, w, X) + P
            b = np.einsum("hnp,hn->hp", X, w * R0)
            theta = np.linalg.solve(A, b[..., None])[..., 0]
            if gauss:
                break
            r = R0 - np.einsum("hnp,hp->hn", X, theta)
            w = (nu + 1) / (nu * s**2 + r**2)
        r = R0 - np.einsum("hnp,hp->hn", X, theta)
        if gauss:
            nll = 0.5 * (r**2 / s**2).sum(axis=1)
        else:
            nll = ((nu + 1) / 2 * np.log1p(r**2 / (nu * s**2))).sum(axis=1)
        nll += 0.5 * (theta[:, 1:] ** 2).sum(axis=1) / self.tau**2
        A = np.einsum("hnp,n,hnq->hpq", X, np.broadcast_to(info, (len(idx),)), X) + P
        lp = self.log_prior - nll - 0.5 * np.linalg.slogdet(A)[1]
        return lp - np.logaddexp.reduce(lp)

    def zone_probs(self, lp: np.ndarray) -> tuple[np.ndarray, float]:
        post = np.exp(lp)
        pz = np.bincount(self.label[self.label >= 0], weights=post[self.label >= 0], minlength=self.nz)
        return pz, float(post[self.label < 0].sum())


def simulate(model, truth_lf, rng, plant, upstream, K, noise="t", level_sd=0.0):
    """One campaign. truth_lf: true log shedding of each zone. Returns (outcome, zone named,
    site-days, days); outcome is 'localised', 'null', or 'inconclusive'."""
    W, sig, nu_true = model.W, model.sigma, model.nu_true
    level = rng.normal(0, 1.0)
    idx, y = [], []
    lp = model.log_prior - np.logaddexp.reduce(model.log_prior)
    H = len(model.kappa)
    n = np.zeros(len(W))
    A0, A1, A2 = 0.0, np.zeros((H, H)), np.zeros((H, H))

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
        pw = post[:, None] * post[None, :] * model.mask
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
                e = t_scale(sig[c], nu_true[c]) * rng.standard_t(nu_true[c])
            else:
                e = sig[c] * rng.normal()
            idx.append(c); y.append(level + shift + mu + e)
        lp = model.log_posterior(np.array(idx), np.array(y))
        pz, pn = model.zone_probs(lp)
        if pz.max() >= STOP:
            return "localised", int(pz.argmax()), len(idx), day
        if pn >= STOP:
            return "null", -1, len(idx), day
    pz, pn = model.zone_probs(lp)
    return "inconclusive", int(pz.argmax()), len(idx), MAX_DAYS


def fixed_plan(model, truth_lf, rng, counts, noise="t"):
    """Analyse a fixed plan with the model's posterior; returns the zone named (argmax of the
    zone posterior, or -1 if the null is more probable) and whether its posterior reaches STOP."""
    W, sig, nu_true = model.W, model.sigma, model.nu_true
    idx = np.array([c for c, n in counts.items() for _ in range(n)])
    mu = np.log(W[idx] @ np.exp(truth_lf))
    if noise == "t":
        e = t_scale(sig[idx], nu_true[idx]) * rng.standard_t(nu_true[idx])
    else:
        e = sig[idx] * rng.normal(size=len(idx))
    pz, pn = model.zone_probs(model.log_posterior(idx, rng.normal() + mu + e))
    return (int(pz.argmax()) if pz.max() >= pn else -1), bool(pz.max() >= STOP)


def truth(rng, nz, hot=None, kappa=HOT, tau=0.0, second=None):
    lf = rng.normal(0, tau, nz) if tau else np.zeros(nz)
    for z in (hot, second):
        if z is not None:
            lf[z] += np.log(kappa)
    return lf


def _campaigns(args):
    (W, sigma, plant_mask, analysis, plant, upstream, K, zone, n_rep, seed, kw) = args
    model = Model(W, sigma, plant_mask, analysis)
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_rep):
        z, z2 = zone, None
        if kw.get("two_hot"):
            z, z2 = rng.choice(W.shape[1], 2, replace=False)
        lf = truth(rng, W.shape[1], hot=z, kappa=kw.get("kappa", HOT), tau=kw.get("tau", 0.0), second=z2)
        oc, named, sd, days = simulate(model, lf, rng, plant, upstream, K, noise=kw.get("noise", "t"),
                                       level_sd=kw.get("level_sd", 0.0))
        ok = named in (z, z2) if z is not None else False
        out.append((-1 if z is None else int(z), oc, named, int(oc == "localised" and ok), sd, days))
    return out


def run_campaigns(W, sigma, plant_mask, plant, upstream, K, n_rep, analysis="robust", null=False,
                  seed=0, workers=10, **kw):
    """Campaigns for every true zone (or n_rep per zone under the null). Returns a list of
    (true zone, outcome, zone named, localized correctly, site-days, days)."""
    nz = W.shape[1]
    zones = [None] * nz if null else list(range(nz))
    jobs = [(W, sigma, plant_mask, analysis, plant, upstream, K, z, n_rep, seed * 1000 + j, kw)
            for j, z in enumerate(zones)]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        return [r for part in ex.map(_campaigns, jobs) for r in part]


def summarise(rows) -> dict:
    a = np.array([(r[0], r[1] == "localised", r[1] == "null", r[1] == "inconclusive", r[3], r[4], r[5])
                  for r in rows], dtype=float)
    zone, loc, nul, inc, ok, sd, days = a.T
    d = dict(site_days_median=np.median(sd), site_days_mean=sd.mean(), site_days_p90=np.quantile(sd, 0.9),
             days_median=np.median(days), localised=loc.mean(), null_declared=nul.mean(), inconclusive=inc.mean())
    if (zone >= 0).any():
        d["correct"] = ok.mean()
        d["correct_given_localised"] = ok.sum() / max(loc.sum(), 1)
        d["correct_min_zone"] = min(ok[zone == z].mean() for z in np.unique(zone))
    else:
        d["false_localisation"] = loc.mean()
    return d


def _fixed(args):
    (W, sigma, plant_mask, analysis, counts, zone, n_rep, seed, kw) = args
    model = Model(W, sigma, plant_mask, analysis)
    rng = np.random.default_rng(seed)
    hits = conf = 0
    for _ in range(n_rep):
        lf = truth(rng, W.shape[1], hot=zone, kappa=kw.get("kappa", HOT), tau=kw.get("tau", 0.0))
        named, sure = fixed_plan(model, lf, rng, counts, noise=kw.get("noise", "t"))
        hits += named == zone
        conf += sure and named == zone
    return hits / n_rep, conf / n_rep


def fixed_accuracy(W, sigma, plant_mask, counts, n_rep, analysis="robust", seed=0, workers=10, **kw):
    """Per zone: P(the most probable zone is the hot one), P(it is and its posterior reaches STOP)."""
    jobs = [(W, sigma, plant_mask, analysis, counts, z, n_rep, seed * 1000 + z, kw) for z in range(W.shape[1])]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(_fixed, jobs))
