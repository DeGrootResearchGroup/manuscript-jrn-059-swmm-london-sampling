"""Check of the Laplace approximation in greenway_detection.py at low plant concentrations.

When most composites are censored, two numerical steps of the censored analysis could fail. Both are
checked on the same simulated composites under both detection rules (sLOD and sLOQ, and sLOQ only), with
the fixed plan of all sites x 7 days, at plant concentrations LEVELS:
  1. the Laplace approximation of each hypothesis' marginal likelihood: the evidence is recomputed by
     importance sampling (multivariate t proposal, 5 degrees of freedom, centred at the mode with the
     inverse Hessian inflated by 1.5^2 as its scale), and the effective sample size is reported;
  2. the interval term of a detected-not-quantified composite, log[F(hi) - F(lo)], which loses precision
     when both F are near 1 (the level far below the interval) or near 0: the share of such terms at the
     mode of the true hypothesis is counted, with F from scipy in double precision.

Random numbers: replicate r with the hot spot in zone z draws from generator(STREAM_LAPLACE, z, r), so the
truths and errors are the same at every plant concentration.

Reads: the sites, zones, and representation matrix through scenarios/greenway_detection.load_concentrations,
and config/params.yaml (detection limits).
Writes: scenarios/greenway/detection_laplace_check.csv (one row per plant concentration, zone, replicate,
and rule) and a printed summary. No paper value or figure uses it; it supports the method of the
Supplementary Section on detection limits.
Run: python scenarios/greenway_detection_laplace_check.py [replicates per zone, default 6]
(about 6 min; JAX is required).
"""

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import gammaln, logsumexp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import scenarios.greenway_adaptive as ga  # noqa: E402
import scenarios.greenway_design as gd  # noqa: E402
import scenarios.greenway_detection as gdt  # noqa: E402
from scenarios.common import STREAM_LAPLACE, generator  # noqa: E402

# JAX after the scenario modules: aquakin (imported by greenway_design) sets JAX to 64-bit and warns if
# JAX was imported first.
import jax.numpy as jnp  # noqa: E402

LEVELS = (300.0, 1000.0)
N_PER_ZONE = int(sys.argv[1]) if len(sys.argv) > 1 else 6
M = 4000          # importance samples per hypothesis
NU_Q, INFLATE = 5.0, 1.5


def mvt_sample_logq(rng, mean, cov, n):
    p = len(mean)
    L = np.linalg.cholesky(cov)
    z = rng.standard_normal((n, p))
    g = rng.chisquare(NU_Q, n) / NU_Q
    x = mean + (z @ L.T) / np.sqrt(g)[:, None]
    u = np.linalg.solve(L, (x - mean).T)
    m = (u**2).sum(axis=0)
    logdet = 2 * np.log(np.diag(L)).sum()
    logq = _mvt_const(p) - 0.5 * logdet - (NU_Q + p) / 2 * np.log1p(m / NU_Q)
    return x, logq


def _mvt_const(p):
    return gammaln((NU_Q + p) / 2) - gammaln(NU_Q / 2) - p / 2 * np.log(NU_Q * np.pi)


def evidences(model, args, rng):
    """Laplace and importance-sampled log evidence for every hypothesis, and the ESS share."""
    H_idx = model._H
    theta, Hs = map(np.asarray, model._fit(H_idx, *args))
    p = theta.shape[1]
    lap, imp, ess = [], [], []
    for h in range(len(H_idx)):
        th, H = theta[h], Hs[h]
        f0 = float(np.asarray(model._nll_many(jnp.asarray(th[None, :]), int(h), *args[:-1]))[0])
        sign, ld = np.linalg.slogdet(H)
        lap.append(-f0 - 0.5 * ld + p / 2 * np.log(2 * np.pi) if sign > 0 else -np.inf)
        try:
            cov = np.linalg.inv(H) * INFLATE**2
            cov = 0.5 * (cov + cov.T)
            x, logq = mvt_sample_logq(rng, th, cov, M)
        except np.linalg.LinAlgError:
            imp.append(np.nan); ess.append(np.nan); continue
        f = np.asarray(model._nll_many(jnp.asarray(x), int(h), *args[:-1]))
        lw = -f - logq
        lw = np.where(np.isfinite(lw), lw, -np.inf)
        imp.append(logsumexp(lw) - np.log(M))
        wn = np.exp(lw - logsumexp(lw))
        ess.append(1.0 / (wn**2).sum() / M)
    return np.array(lap), np.array(imp), np.array(ess), theta


def cancellation_share(model, theta_true, h_true, idx, kind):
    """Share of detected-not-quantified composites whose interval probability, at the mode of the true
    hypothesis, has both F within 1e-8 of 1 or of 0 (where F(hi) - F(lo) loses precision)."""
    sel = kind == 1
    if not sel.any():
        return np.nan, 0
    Y = np.asarray(model.base.Y) + 0  # (sites, H) without the offsets; offsets added below
    mu = (theta_true[0] + Y[idx, h_true] + model.ln_rho[idx] + np.asarray(model.base.What)[idx, h_true, :] @ theta_true[1:])
    sc, v = np.asarray(model.base.scale)[idx], np.asarray(model.base.nu)[idx]
    Fl = stats.t.cdf((gdt.LN_LOD - mu) / sc, v)
    Fh = stats.t.cdf((gdt.LN_LOQ - mu) / sc, v)
    bad = sel & (((1 - Fl) < 1e-8) | (Fh < 1e-8))
    return bad.sum() / sel.sum(), int(sel.sum())


def main() -> None:
    sites, zones, W, dk, ln_rho, _ = gdt.load_concentrations()
    sigma = gd.site_sigma(sites)
    plant_mask = np.array([s in gd.NOISE["plant_sites"] for s in sites])
    model = gdt.CensoredModel(W, sigma, plant_mask, ln_rho)
    model.ln_rho = ln_rho
    counts = {k: 7 for k in range(len(sites))}
    rows = []
    n_steps, step, t0 = len(LEVELS) * W.shape[1], 0, time.time()
    for cp in LEVELS:
        for zone in range(W.shape[1]):
            for r in range(N_PER_ZONE):
                rng = generator(STREAM_LAPLACE, zone, r)
                lf = ga.truth(rng, W.shape[1], hot=zone, kappa=ga.HOT, tau=gdt.TAU)
                gdt.LOQ_ONLY = False
                obs = [(c, *gdt.observe(model, lf, rng, c, np.log(cp), ln_rho)) for c, k in counts.items() for _ in range(k)]
                idx, y, kind_both = map(np.array, zip(*obs))
                kind_loq = np.where(kind_both == 0, 0, 2)
                for rule, kind, flag in (("both limits", kind_both, False), ("sLOQ only", kind_loq, True)):
                    gdt.LOQ_ONLY = flag
                    args = model.inputs(idx, y, kind)
                    lap, imp, ess, theta = evidences(model, args, rng)
                    res = dict(plant_conc=cp, zone=zone, rep=r, rule=rule, n_nd=int((kind == 2).sum()),
                               n_dnq=int((kind == 1).sum()), ess_min=np.nanmin(ess), ess_median=np.nanmedian(ess))
                    for name, lm in (("laplace", lap), ("is", imp)):
                        lp = model.log_prior + np.where(np.isfinite(lm), lm, -np.inf)
                        lp = lp - logsumexp(lp)
                        pz, _ = model.zone_probs(lp)
                        res[f"{name}_named"] = int(pz.argmax())
                        res[f"{name}_correct"] = int(pz.argmax() == zone)
                        res[f"{name}_confident"] = int(pz.argmax() == zone and pz.max() >= ga.STOP)
                        res[f"{name}_p_true"] = float(pz[zone])
                    lpl = model.log_prior + np.where(np.isfinite(lap), lap, -np.inf)
                    h_true = int(np.argmax(np.where(np.asarray(model.label) == zone, lpl, -np.inf)))
                    share, n1 = cancellation_share(model, theta[h_true], h_true, idx, kind) if not flag else (np.nan, 0)
                    res["dnq_cancel_share"] = share
                    rows.append(res)
            step += 1
            el = time.time() - t0
            print(f"[{time.strftime('%H:%M:%S')}] {step}/{n_steps} done (C_p={cp:g}, zone {zone}), elapsed "
                  f"{el / 60:.1f} min, about {el / step * (n_steps - step) / 60:.0f} min left", flush=True)
    d = pd.DataFrame(rows)
    d.to_csv(gd.OUT / "detection_laplace_check.csv", index=False, float_format="%.4f")
    g = d.groupby(["plant_conc", "rule"])
    print(g[["laplace_correct", "is_correct", "laplace_confident", "is_confident", "laplace_p_true", "is_p_true",
             "ess_min", "ess_median", "dnq_cancel_share", "n_nd", "n_dnq"]].mean().round(3).to_string())
    d["absdiff"] = (d.laplace_p_true - d.is_p_true).abs()
    print(g.absdiff.describe().round(3).to_string())
    print("named differs:", g.apply(lambda x: (x.laplace_named != x.is_named).mean()).round(3).to_string())


if __name__ == "__main__":
    main()
