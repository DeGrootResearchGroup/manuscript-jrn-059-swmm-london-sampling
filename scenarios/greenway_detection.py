"""Localization near the laboratory's detection limits.

Question. How low can the N1 concentration at the plant be before upstream localization of a hot spot
fails because composites fall below the laboratory's limits?

Anchor. Results are stated against C_p, the plant's composite N1 concentration with uniform shedding
(no hot spot): a quantity a program reads from its own plant data. No shedding rate or prevalence
enters. Every other site's concentration follows from the transport model,
    C_s(f) = C_p * sum_z f_z c_{s,z} / sum_z c_{plant,z},
with c_{s,z} the absolute contribution of zone z to the flow-proportional composite at site s at
f = 1 (sensitivities.npz, c_flow; all zones including the small residual one). rho_s = C_s(1)/C_p is
reported; it differs from 1 because flow per person (infiltration) and decay differ between sites.
Prevalence enters only as an illustration: C_p = c_plant * s / 86 400 * prevalence for a shedding
rate s per infected person per day (params.yaml sensitivity.s_rna_gc_per_infected_day, 2e8 and 2e10).

Detection rule (params.yaml detection, from the ODM AssayMethod sheet). A composite's reported log
value y is classified as
    quantified          y >= ln sLOQ           value known;
    detected, not quantified   ln sLOD <= y < ln sLOQ   known only to lie in [ln sLOD, ln sLOQ);
    non-detect          y < ln sLOD            known only to lie below ln sLOD.
The rule is applied to the composite's value (the mean of its replicates), not to single wells.

Truth (as greenway_adaptive.py, realistic case): y = ln C_p + ln rho_s + ln(sum_z What f) + level
shift 0 + e, with t errors (nu 5 at the plant and inlets, 3 upstream) scaled to the robust sigma, a
background N(0, 0.3^2) per zone persistent over the campaign, and a 5-fold hot spot in one zone.

Analysis. The robust posterior of greenway_adaptive.py (t errors, background tau 0.3 integrated out,
kappa in ga.KAPPAS, equal prior over the zone and kappa hypotheses) with the censored observations entering
through the t distribution function: log[F(hi) - F(lo)] for a detected, not quantified composite and
log F(lo) for a non-detect. The site offsets ln rho_s are known from the model. The level has a wide
normal prior, N(ln sLOQ, 5^2), so that a campaign with no quantified value has a proper posterior.
The marginal likelihood of each hypothesis is the Laplace approximation at the posterior mode of
(level, background), found by damped Newton steps with exact derivatives (JAX), using the observed
Hessian. The search starts at the best level on a grid with the background at zero and takes Newton
steps on the absolute eigenvalues of the Hessian, because the censored t terms are not log-concave; a
hypothesis whose final Hessian is not positive definite is counted as not finite and given no weight.
A start at the median of the quantified values, with plain Newton steps, would often stay far above the
level when most composites are censored, so that the evidence would be taken at a point that is not a
maximum; scenarios/greenway_detection_laplace_check.py checks the Laplace evidence against importance
sampling. The t distribution function is computed in closed form, which is exact for the 3 and 5 degrees of freedom used, and the gradient and
Hessian use the linearity of the mean in (level, background), so only each composite's first two
derivatives in its mean are needed. With no censoring this differs from greenway_adaptive.py only in using the observed rather
than the expected Hessian of the t errors and in the level prior, so the reference without limits is
rerun here with the same code.

Plans. (1) Fixed: the greedy hot-spot plan (the first row of greedy_hotspot.csv that separates every
pair of zones) and all sites x 7 days; the best guess and whether it reaches 0.95. (2) Adaptive, held composites with a two-day turnaround and K = 2
(greenway_adaptive_lag.py, mode "held"); the site choice uses the separation as there and does not
account for censoring. N_REP (gl.N_REP_ADAPT) campaigns or plan replicates per true zone and plant
concentration.

Sensitivity (--loq-only): the sLOD is the theoretical one copy per reaction, not a measured limit, so
every composite below the tested sLOQ is treated as known only to lie below the sLOQ,
without using the sLOD. Outputs then carry the suffix _loq_only, and the no-limit case is not rerun.

Random numbers: replicate r with the hot spot in zone z draws from ga.campaign_rng(z, r, STREAM_DETECTION),
the same truths and errors at every plant concentration.

Reads: config/params.yaml (detection limits, shedding rates), scenarios/greenway/sensitivities.npz and the
zones and sites through scenarios/greenway_design.load, and scenarios/greenway/greedy_hotspot.csv.
Writes (scenarios/greenway/): detection_sites.csv (rho_s), detection_prevalence.csv (the illustration),
detection.csv (one row per plan and plant concentration), detection_runs.csv (one row per replicate), and
detection_counts.csv (item, value: posterior_evaluations, the number of posterior evaluations;
hypotheses_per_evaluation, the hypotheses scored in each; hypothesis_evaluations, their product; and
nonfinite_evidences, the hypotheses whose Laplace evidence was not finite). With --loq-only every name
except detection_sites.csv and detection_prevalence.csv carries the suffix _loq_only.
Used by fig_si_limits.pdf (figures/paper_figures.py) and the Supplementary Section on
detection limits.
Run: python scenarios/greenway_detection.py [--loq-only] (about 2 h on 10 processes; JAX is required).
"""

import os
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import scenarios.greenway_adaptive as ga  # noqa: E402
import scenarios.greenway_adaptive_lag as gal  # noqa: E402
import scenarios.greenway_design as gd  # noqa: E402
import scenarios.greenway_localization as gl  # noqa: E402
from scenarios.common import PLANT, STREAM_DETECTION  # noqa: E402

DET = gd.PARAMS["detection"]
LN_LOD, LN_LOQ = np.log(DET["slod_gc_L"]), np.log(DET["sloq_gc_L"])
PLANT_CONC = [300, 600, 1000, 2000, 4000, 8000, 16000, np.inf]  # C_p, gc/L
LEVEL_PRIOR_SD = 5.0
NEWTON_STEPS = 25
N_MAX = 130          # largest number of composites in one posterior evaluation
N_PAD = 16           # composites are padded (zero weight) to a multiple of this, at most N_MAX: one compiled
                     # shape per multiple, and an evaluation costs about in proportion to its padded length
N_REP = gl.N_REP_ADAPT  # campaigns per zone and plant level, as in every campaign script
TAU = gl.TAU
LOQ_ONLY = False  # set by --loq-only (and in each worker by _job)


def load_concentrations():
    """Sites, zones, W, dk as gd.load(), and ln rho_s for the same sites."""
    d = np.load(gd.OUT / "sensitivities.npz")
    sites_all = list(d["sites"])
    c = d[f"c_{gd.COMPOSITE}"]
    ok = np.isfinite(d[f"W_{gd.COMPOSITE}"]).all(axis=1)
    sites, zones, W, dk = gd.load()
    plant = sites_all.index(PLANT)
    ln_rho = np.log(c.sum(axis=1)[ok] / c[plant].sum())
    return sites, zones, W, dk, ln_rho, c[plant].sum()


class CensoredModel:
    """The robust analysis model of greenway_adaptive.py with censored composites (JAX)."""
    n_bad = 0   # hypotheses whose Laplace evidence was not finite in this process (reset by _job)
    n_eval = 0  # posterior evaluations in this process (reset by _job)

    def __init__(self, W, sigma, plant_mask, ln_rho):
        # JAX is imported here, after _job has set XLA_FLAGS in the worker process, because the flags are
        # read when JAX is first imported.
        import jax
        import jax.numpy as jnp
        from jax.scipy.special import gammaln
        jax.config.update("jax_enable_x64", True)
        base = ga.Model(W, sigma, plant_mask, "robust")
        self.base = base
        self.W, self.sigma, self.nu_true = W, sigma, base.nu_true
        self.Dsite, self.var_sel, self.var_bg, self.mask = base.Dsite, base.var_sel, base.var_bg, base.mask
        self.pair_weights = base.pair_weights
        self.kappa, self.label, self.nz = base.kappa, base.label, base.nz
        if not np.isin(base.nu, (3.0, 5.0)).all():
            raise ValueError("t_logcdf is exact only for 3 and 5 degrees of freedom; extend it for others")
        self.log_prior = base.log_prior
        Y = jnp.asarray(base.Y + ln_rho[:, None])            # (sites, H), known offsets included
        What = jnp.asarray(base.What)                         # (sites, H, zones)
        nu, s = jnp.asarray(base.nu), jnp.asarray(base.scale)
        tau = base.tau
        p = 1 + self.nz
        STEPS = jnp.asarray(0.5 ** np.arange(8))

        @jax.custom_jvp
        def t_logcdf(x, v):
            # Exact t CDF for 3 and 5 degrees of freedom (odd nu: arctangent and a polynomial).
            # Tail Q(a) = P(T > a), a = |x|, phi = atan(sqrt(nu)/a): Q = (phi - cos(phi) S(sin(phi)))/pi,
            # S(c) = c (nu = 3), c + 2c^3/3 (nu = 5). Small phi uses the series, which avoids cancellation.
            a = jnp.abs(x)
            phi = jnp.arctan2(jnp.sqrt(v), a)
            sn, cs = jnp.sin(phi), jnp.cos(phi)
            S = jnp.where(v == 3, sn, sn + 2.0 / 3.0 * sn**3)
            q_direct = (phi - cs * S) / jnp.pi
            # series in phi: nu = 3, (2phi - sin 2phi)/2 = 2phi^3/3 - 2phi^5/15 + 4phi^7/315;
            #                nu = 5, 8phi^5/15 - 16phi^7/63 + ...
            p2 = phi**2
            q3 = phi**3 * (2.0 / 3.0 - p2 * (2.0 / 15.0 - p2 * (4.0 / 315.0 - p2 * 2.0 / 2835.0)))
            q5 = phi**5 * (8.0 / 15.0 - p2 * (16.0 / 63.0 - p2 * (8.0 / 135.0 - p2 * 16.0 / 1925.0)))
            q_series = jnp.where(v == 3, q3, q5) / jnp.pi
            Q = jnp.where(phi < 0.05, q_series, q_direct)
            return jnp.where(x < 0, jnp.log(jnp.maximum(Q, 1e-300)), jnp.log1p(-Q))

        @t_logcdf.defjvp
        def _t_logcdf_jvp(primals, tangents):
            x, v = primals
            dx, _ = tangents
            out = t_logcdf(x, v)
            return out, jnp.exp(t_logpdf(x, v) - out) * dx   # d log F / dx = f / F

        def t_logpdf(x, v):
            return (gammaln((v + 1) / 2) - gammaln(v / 2) - 0.5 * jnp.log(v * jnp.pi)
                    - (v + 1) / 2 * jnp.log1p(x**2 / v))

        def ll_vec(mu, y, lo, hi, kind, v, sc):
            """Log likelihood of each composite: quantified (0), detected not quantified (1), non-detect (2)."""
            zl, zh = (lo - mu) / sc, (hi - mu) / sc
            exact = t_logpdf((y - mu) / sc, v) - jnp.log(sc)
            left = t_logcdf(zl, v)
            Fh, Fl = jnp.exp(t_logcdf(zh, v)), jnp.exp(left)
            inter = jnp.log(jnp.maximum(Fh - Fl, 1e-300))
            return jnp.where(kind == 0, exact, jnp.where(kind == 1, inter, left))

        def nll(theta, h, idx, y, lo, hi, kind, w):
            mu = theta[0] + Y[idx, h] + What[idx, h, :] @ theta[1:]
            ll = ll_vec(mu, y, lo, hi, kind, nu[idx], s[idx])
            prior = 0.5 * (theta[0] - LN_LOQ) ** 2 / LEVEL_PRIOR_SD**2 + 0.5 * (theta[1:] ** 2).sum() / tau**2
            return -(w * ll).sum() + prior

        # The mean is linear in theta (mu = a + X theta, X = [1, What[idx, h]]), so the gradient and
        # Hessian of nll need only the first two derivatives of each composite's log likelihood in mu.
        def derivs(theta, h, idx, y, lo, hi, kind, w):
            X = jnp.concatenate([jnp.ones((idx.shape[0], 1)), What[idx, h, :]], axis=1)
            mu = Y[idx, h] + X @ theta
            v, sc = nu[idx], s[idx]
            f = lambda m: ll_vec(m, y, lo, hi, kind, v, sc)
            d1f = lambda m: jax.jvp(f, (m,), (jnp.ones_like(m),))[1]
            d1, d2 = jax.jvp(d1f, (mu,), (jnp.ones_like(mu),))
            pg = jnp.concatenate([jnp.array([(theta[0] - LN_LOQ) / LEVEL_PRIOR_SD**2]), theta[1:] / tau**2])
            ph = jnp.diag(jnp.concatenate([jnp.array([1 / LEVEL_PRIOR_SD**2]), jnp.full(p - 1, 1 / tau**2)]))
            g = -X.T @ (w * d1) + pg
            H = -(X * (w * d2)[:, None]).T @ X + ph
            return g, H

        hess = lambda *a: derivs(*a)[1]

        def fit(h, idx, y, lo, hi, kind, w, start):
            """Posterior mode of (level, background) under hypothesis h and the Hessian of nll there."""
            def step(theta, _):
                g, H = derivs(theta, h, idx, y, lo, hi, kind, w)
                # Newton step on the absolute eigenvalues of the Hessian, so that the direction is downhill
                # where the objective is not convex (censored t terms are not log-concave).
                ev, V = jnp.linalg.eigh(0.5 * (H + H.T))
                d = V @ ((V.T @ g) / jnp.maximum(jnp.abs(ev), 1e-3))
                # damped step: try step lengths 1, 1/2, ..., 1/128 at once and take the best that lowers
                # the objective; stay if none does.
                f0 = nll(theta, h, idx, y, lo, hi, kind, w)
                cand = theta[None, :] - STEPS[:, None] * d[None, :]
                fc = jax.vmap(lambda th: nll(th, h, idx, y, lo, hi, kind, w))(cand)
                fc = jnp.where(jnp.isfinite(fc), fc, jnp.inf)
                j = jnp.argmin(fc)
                new = cand[j]
                take = (fc[j] <= f0) & jnp.all(jnp.isfinite(new))
                return jnp.where(take, new, theta), None
            # Start at the best level on a grid (background zero), which includes the median of the
            # quantified values; that median alone lies far above the level when most composites are censored.
            levels = jnp.concatenate([jnp.array([start]), jnp.linspace(LN_LOD - 8.0, LN_LOQ + 10.0, 73)])
            grid = jnp.concatenate([levels[:, None], jnp.zeros((len(levels), p - 1))], axis=1)
            fg = jax.vmap(lambda th: nll(th, h, idx, y, lo, hi, kind, w))(grid)
            theta0 = grid[jnp.argmin(jnp.where(jnp.isfinite(fg), fg, jnp.inf))]
            theta, _ = jax.lax.scan(step, theta0, None, length=NEWTON_STEPS)
            return theta, hess(theta, h, idx, y, lo, hi, kind, w)

        def one(h, idx, y, lo, hi, kind, w, start):
            theta, H = fit(h, idx, y, lo, hi, kind, w, start)
            sign, logdet = jnp.linalg.slogdet(H)
            # not a maximum (Hessian not positive definite): not finite, so counted and given no weight
            return jnp.where(sign > 0, -nll(theta, h, idx, y, lo, hi, kind, w) - 0.5 * logdet, jnp.nan)

        self._post = jax.jit(jax.vmap(one, in_axes=(0, None, None, None, None, None, None, None)))
        # For checks of the Laplace approximation (greenway_detection_laplace_check.py): the mode and
        # Hessian of every hypothesis, and nll at many parameter values under one hypothesis.
        self._fit = jax.jit(jax.vmap(fit, in_axes=(0, None, None, None, None, None, None, None)))
        self._nll_many = jax.jit(jax.vmap(nll, in_axes=(0, None, None, None, None, None, None, None)))
        self._H = jnp.arange(len(self.kappa))
        self._jnp = jnp

    def inputs(self, idx, y, kind):
        """Padded arguments of the posterior for composites idx, y, kind (as log_posterior)."""
        n = len(idx)
        if n > N_MAX:
            raise ValueError("raise N_MAX")
        pad = min(-(-n // N_PAD) * N_PAD, N_MAX) - n
        kind = np.asarray(kind)
        # Finite bounds for every composite (unused ones too, so that no gradient is NaN): a
        # non-detect uses only lo, a detected-not-quantified composite lo and hi.
        lo = np.full(n, LN_LOQ if LOQ_ONLY else LN_LOD)
        # With the sLOQ only, no composite is detected-not-quantified; its unused upper bound is set
        # above lo so that the unused interval term has non-zero width (equal bounds give a NaN Hessian).
        hi = np.full(n, LN_LOQ + 1.0 if LOQ_ONLY else LN_LOQ)
        yq = np.where(kind == 0, y, 0.0)
        w = np.r_[np.ones(n), np.zeros(pad)]
        P = lambda a, v=0: np.r_[a, np.full(pad, v)]
        q = yq[kind == 0]
        start = float(np.median(q)) if len(q) else LN_LOD
        return (P(np.asarray(idx), 0).astype(int), P(yq, 0.0), P(lo, LN_LOD), P(hi, LN_LOQ), P(kind, 0).astype(int), w, start)

    def log_posterior(self, idx, y, kind):
        """idx: sites; y: log values (used for quantified composites); kind 0/1/2 as in the module doc."""
        lm = np.asarray(self._post(self._H, *self.inputs(idx, y, kind)))
        bad = ~np.isfinite(lm)
        if bad.any():  # counted and reported; such a hypothesis is given no weight
            CensoredModel.n_bad += int(bad.sum())
            lm = np.where(bad, -np.inf, lm)
        CensoredModel.n_eval += 1
        lp = self.log_prior + lm
        return lp - np.logaddexp.reduce(lp)

    def zone_probs(self, lp):
        return self.base.zone_probs(lp)


def observe(model, truth_lf, rng, c, ln_cp, ln_rho):
    mu = np.log(model.W[c] @ np.exp(truth_lf))
    e = ga.t_scale(model.sigma[c], model.nu_true[c]) * rng.standard_t(model.nu_true[c])
    if not np.isfinite(ln_cp):
        # No limits: every composite quantified, at a plant level of e^12 (about 1.6e5 gc/L), inside the
        # level prior, so the reference differs from the censored runs only in the censoring.
        return 12.0 + ln_rho[c] + mu + e, 0
    y = ln_cp + ln_rho[c] + mu + e
    if LOQ_ONLY:
        return y, (0 if y >= LN_LOQ else 2)
    return y, (0 if y >= LN_LOQ else (1 if y >= LN_LOD else 2))


def campaign(model, truth_lf, rng, plant, upstream, ln_cp, ln_rho, K=2):
    """Held composites, two-day turnaround (greenway_adaptive_lag.simulate, mode 'held')."""
    lp0 = model.log_prior - np.logaddexp.reduce(model.log_prior)
    n = np.zeros(len(model.W))
    acc = [0.0, np.zeros_like(model.Dsite[0]), np.zeros_like(model.Dsite[0])]
    started = []

    def w_eff(cc, k):
        return k / (model.var_sel[cc] + k * model.var_bg[cc])

    def gain(cc, pw):
        dw = w_eff(cc, n[cc] + 1) - w_eff(cc, n[cc])
        dc = model.Dsite[cc]
        D2 = (acc[2] + dw * dc**2) - (acc[1] + dw * dc) ** 2 / (acc[0] + dw)
        return (pw * (1 - np.exp(-np.maximum(D2, 0) / 8))).sum()

    def add(cc):
        dw = w_eff(cc, n[cc] + 1) - w_eff(cc, n[cc])
        dc = model.Dsite[cc]
        n[cc] += 1
        acc[0] += dw; acc[1] += dw * dc; acc[2] += dw * dc**2

    held = {cc: [] for cc in upstream}
    last_lab = ga.MAX_DAYS + 1
    lp, n_known = lp0, 0
    for t in range(1, last_lab + gal.TURNAROUND + 1):
        known = [(cc, y, k) for a, cc, y, k in started if a + gal.TURNAROUND <= t]
        if len(known) > n_known:
            n_known = len(known)
            idx, y, kind = map(np.array, zip(*known))
            lp = model.log_posterior(idx, y, kind)
            pz, _ = model.zone_probs(lp)
            if pz.max() >= ga.STOP:
                return "localized", int(pz.argmax()), sum(1 for a, *_ in started if a < t), t - 1
        post = np.exp(lp)
        pw = model.pair_weights(post)
        for cc in upstream:
            if t >= 2:
                held[cc].append(t - 1)
            held[cc] = [d for d in held[cc] if d >= t - gal.HOLD]
        if t < 2 or t > last_lab:
            continue
        add(plant)
        started.append((t, plant, *observe(model, truth_lf, rng, plant, ln_cp, ln_rho)))
        for _ in range(K):
            avail = [cc for cc in upstream if held[cc]]
            bc = max(avail, key=lambda cc: gain(cc, pw))
            held[bc].pop()
            add(bc)
            started.append((t, bc, *observe(model, truth_lf, rng, bc, ln_cp, ln_rho)))
    pz, _ = model.zone_probs(lp)
    return "inconclusive", int(pz.argmax()), len(started), last_lab + gal.TURNAROUND - 1


def fixed(model, truth_lf, rng, counts, ln_cp, ln_rho):
    obs = [(c, *observe(model, truth_lf, rng, c, ln_cp, ln_rho)) for c, k in counts.items() for _ in range(k)]
    idx, y, kind = map(np.array, zip(*obs))
    pz, _ = model.zone_probs(model.log_posterior(idx, y, kind))
    return int(pz.argmax()), bool(pz.max() >= ga.STOP), np.bincount(kind, minlength=3)


_MODELS = {}


def _job(args):
    global LOQ_ONLY
    (W, sigma, plant_mask, ln_rho, plant, upstream, plans, zone, cp, loq_only) = args
    LOQ_ONLY = loq_only
    # The counters are class attributes and a worker process runs several jobs: count this job only.
    CensoredModel.n_bad = CensoredModel.n_eval = 0
    os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")
    # One model, compiled once, per worker process: every job of a run has the same W, sigma, and ln_rho.
    key = (W.tobytes(), sigma.tobytes(), plant_mask.tobytes(), ln_rho.tobytes())
    if key not in _MODELS:
        _MODELS[key] = CensoredModel(W, sigma, plant_mask, ln_rho)
    model = _MODELS[key]
    ln_cp = np.log(cp)
    rows = []
    for r in range(N_REP):
        rng = ga.campaign_rng(zone, r, STREAM_DETECTION)  # the same truths and errors at every plant level
        lf = ga.truth(rng, W.shape[1], hot=zone, kappa=ga.HOT, tau=TAU)
        for name, counts in plans.items():
            named, sure, kinds = fixed(model, lf, rng, counts, ln_cp, ln_rho)
            rows.append(dict(plan=name, zone=zone, plant_conc=cp, correct=named == zone, confident=sure and named == zone,
                             site_days=sum(counts.values()), n_quant=kinds[0], n_dnq=kinds[1], n_nd=kinds[2]))
        oc, named, sd, days = campaign(model, lf, rng, plant, upstream, ln_cp, ln_rho)
        rows.append(dict(plan="adaptive, held, K=2", zone=zone, plant_conc=cp, correct=oc == "localized" and named == zone,
                         confident=oc == "localized" and named == zone, localized=oc == "localized",
                         site_days=sd, days=days))
    rows.append(dict(plan="_diagnostics", zone=zone, plant_conc=cp, n_bad=CensoredModel.n_bad,
                     n_eval=CensoredModel.n_eval, n_hyp=len(model.kappa)))
    return rows


def main() -> None:
    loq_only = "--loq-only" in sys.argv
    suffix = "_loq_only" if loq_only else ""
    levels = [c for c in PLANT_CONC if np.isfinite(c)] if loq_only else PLANT_CONC
    sites, zones, W, dk, ln_rho, c_plant = load_concentrations()
    ix = {s: k for k, s in enumerate(sites)}
    sigma = gd.site_sigma(sites)
    plant = ix[PLANT]
    upstream = [k for k in range(len(sites)) if k != plant]
    plant_mask = np.array([s in gd.NOISE["plant_sites"] for s in sites])

    # Site concentrations relative to the plant, and the prevalence illustration.
    s_lo, s_hi = (float(v) for v in gd.PARAMS["sensitivity"]["s_rna_gc_per_infected_day"])  # YAML reads 2.0e8 as text
    srows = [dict(site=s, rho=float(np.exp(ln_rho[k]))) for k, s in enumerate(sites)]
    pd.DataFrame(srows).to_csv(gd.OUT / "detection_sites.csv", index=False, float_format="%.4f")
    # c_plant: person-equivalents per m3 at the plant (each person shedding one unit per second on average).
    # C_p [gc/L] = c_plant * (s / 86 400 s/d) * prevalence / (1000 L/m3).
    per_prev = c_plant / 86_400 / 1000.0
    illus = [dict(plant_conc=cp, prevalence_at_s_2e8=cp / (per_prev * s_lo), prevalence_at_s_2e10=cp / (per_prev * s_hi))
             for cp in PLANT_CONC if np.isfinite(cp)]
    pd.DataFrame(illus).to_csv(gd.OUT / "detection_prevalence.csv", index=False, float_format="%.3e")
    print(pd.DataFrame(srows).round(3).to_string(index=False))
    print(pd.DataFrame(illus).to_string(index=False))

    hot = pd.read_csv(gd.OUT / "greedy_hotspot.csv")
    full = hot[hot.pairs_separable >= 1.0].iloc[0]
    greedy = {ix[n]: int(k) for n, k in re.findall(r"(\w+)x(\d+)", full.plan)}
    plans = {f"greedy hot-spot, {sum(greedy.values())} site-days": greedy,
             f"all {len(sites)} sites, 7 days": {k: 7 for k in range(len(sites))}}

    jobs = [(W, sigma, plant_mask, ln_rho, plant, upstream, plans, z, cp, loq_only)
            for cp in levels for z in range(W.shape[1])]
    # Progress: one line per finished job (level, zone), with the elapsed time and a projected finish.
    t0, parts = time.time(), [None] * len(jobs)
    print(f"{len(jobs)} jobs ({len(levels)} plant levels x {W.shape[1]} zones, {N_REP} replicates each)", flush=True)
    with ProcessPoolExecutor(max_workers=10) as ex:
        futs = {ex.submit(_job, j): k for k, j in enumerate(jobs)}
        for done, fu in enumerate(as_completed(futs), 1):
            k = futs[fu]
            parts[k] = fu.result()
            el = time.time() - t0
            print(f"[{time.strftime('%H:%M:%S')}] job {done}/{len(jobs)} done (C_p={jobs[k][8]:g}, zone {jobs[k][7]}), "
                  f"elapsed {el / 60:.1f} min, about {el / done * (len(jobs) - done) / 60:.0f} min left", flush=True)
    rows = [r for part in parts for r in part]
    d = pd.DataFrame(rows)
    diag = d[d.plan == "_diagnostics"]
    n_eval, n_bad, n_hyp = int(diag.n_eval.sum()), int(diag.n_bad.sum()), int(diag.n_hyp.iloc[0])
    pd.Series(dict(posterior_evaluations=n_eval, hypotheses_per_evaluation=n_hyp,
                   hypothesis_evaluations=n_eval * n_hyp, nonfinite_evidences=n_bad)).to_csv(
        gd.OUT / f"detection_counts{suffix}.csv", header=["value"], index_label="item")
    print(f"posterior evaluations {n_eval} of {n_hyp} hypotheses each, non-finite hypothesis evidences {n_bad}")
    d = d[d.plan != "_diagnostics"].drop(columns=["n_bad", "n_eval", "n_hyp"])
    d.to_csv(gd.OUT / f"detection_runs{suffix}.csv", index=False)
    g = d.groupby(["plan", "plant_conc"])
    out = g.agg(correct=("correct", "mean"), confident=("confident", "mean"), site_days_median=("site_days", "median"),
                quantified=("n_quant", "sum"), dnq=("n_dnq", "sum"), nd=("n_nd", "sum")).reset_index()
    zmin = d.groupby(["plan", "plant_conc", "zone"]).correct.mean().groupby(level=[0, 1]).min().rename("correct_min_zone")
    out = out.merge(zmin.reset_index(), on=["plan", "plant_conc"])
    tot = out[["quantified", "dnq", "nd"]].sum(axis=1).replace(0, np.nan)
    for k in ("quantified", "dnq", "nd"):
        out[f"share_{k}"] = out[k] / tot
    out.to_csv(gd.OUT / f"detection{suffix}.csv", index=False, float_format="%.3f")
    print(out.to_string(index=False, float_format=lambda x: f"{x:.3f}"))


if __name__ == "__main__":
    main()
