"""Worked example of the posterior of the adaptive campaigns, for the Supplementary Information.

The held-composite campaign shown in fig_example_campaign.pdf (scenarios/greenway_adaptive_lag.py
--example: K = 2, a HOT-fold hot spot in EX_ZONE, the realistic truth) is replayed from the same
generator, ga.campaign_rng(zone, replicate), with the replicate kept there, so it collects the same
composites; the replay is checked against that campaign's analyses (lab day and site) and morning
probabilities. On three mornings, the log posterior of every hypothesis is split into its terms,

    ln p_h = ln pi_h - L_h(theta_hat_h) - 0.5 ln det A_h - ln Z,

where L_h is the misfit at the posterior mode of (level, backgrounds), A_h the expected Fisher information
of (level, backgrounds) with the prior precision, and Z the normalizing constant (Supplementary Section
"Posterior of the adaptive campaigns"). The sum of the terms is checked against Model.log_posterior.
The script draws no random numbers of its own.

Reads: scenarios/greenway/example_campaign.csv (zone and replicate kept), example_campaign_analyses.csv and
example_campaign_probs.csv (the campaign to reproduce), and the zones, sites, and representation matrix
through scenarios/greenway_design.load.
Writes (scenarios/greenway/):
  worked_example_composites.csv  the composites known on the first morning with results: lab day, site,
                                 measured log concentration relative to the plant composite, and the
                                 site's representation fraction of each zone above 1 %.
  worked_example_terms.csv       for the first and second mornings with results and the morning the zone
                                 is named, and each zone: the zone's probability P_z and, for the zone's
                                 most probable kappa, the misfit, half the log determinant, and the
                                 posterior probability of that hypothesis.
  worked_example.csv             the zone, the replicate, the mornings, and the check of the decomposition.
Run: python scenarios/greenway_worked_example.py (a few seconds). Rerun after greenway_adaptive_lag.py --example.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import scenarios.greenway_adaptive as ga  # noqa: E402
import scenarios.greenway_adaptive_lag as gal  # noqa: E402
import scenarios.greenway_design as gd  # noqa: E402


def terms(model, idx, y):
    """Terms of the log posterior of every hypothesis, as Model.log_posterior computes them."""
    nu, s = model.nu[idx], model.scale[idx]
    R0 = (y[:, None] - model.Y[idx]).T
    X = np.concatenate([np.ones((len(model.kappa), len(idx), 1)),
                        model.What[idx].transpose(1, 0, 2)], axis=2)
    p = X.shape[2]
    P = np.diag(np.r_[1e-8, np.full(p - 1, 1 / model.tau**2)])
    info = (nu + 1) / ((nu + 3) * s**2)
    w = np.broadcast_to(1 / s**2, R0.shape)
    for _ in range(ga.IRLS_STEPS):
        A = np.einsum("hnp,hn,hnq->hpq", X, w, X) + P
        b = np.einsum("hnp,hn->hp", X, w * R0)
        theta = np.linalg.solve(A, b[..., None])[..., 0]
        r = R0 - np.einsum("hnp,hp->hn", X, theta)
        w = (nu + 1) / (nu * s**2 + r**2)
    r = R0 - np.einsum("hnp,hp->hn", X, theta)
    misfit = ((nu + 1) / 2 * np.log1p(r**2 / (nu * s**2))).sum(axis=1)
    penalty = 0.5 * (theta[:, 1:] ** 2).sum(axis=1) / model.tau**2
    A = np.einsum("hnp,n,hnq->hpq", X, info, X) + P
    half_logdet = 0.5 * np.linalg.slogdet(A)[1]
    lp = model.log_prior - (misfit + penalty) - half_logdet
    return misfit + penalty, half_logdet, lp - np.logaddexp.reduce(lp)


def main() -> None:
    info = pd.read_csv(gd.OUT / "example_campaign.csv", index_col=0)["value"]
    seed, ex_zone = int(info["seed"]), info["zone"]
    sites, zones, W, sigma, plant, upstream, plant_mask = gd.setup()
    model = ga.Model(W, sigma, plant_mask, "robust")
    zone = zones.index(ex_zone)
    # The same generator and calls as greenway_adaptive_lag.example_campaign, for the replicate kept there.
    rng = ga.campaign_rng(zone, seed)
    lf = ga.truth(rng, W.shape[1], hot=zone, kappa=ga.HOT, tau=gal.TAU)
    rec = {}
    oc, named, sd, days = gal.simulate(model, lf, rng, plant, upstream, 2, "held", record=rec)
    started = rec["started"]
    # The replay must be the campaign of fig_example_campaign.pdf: the same analyses, day by day, and the
    # same morning probabilities.
    an = pd.read_csv(gd.OUT / "example_campaign_analyses.csv")
    replay = [(int(a), sites[c]) for a, c, _ in started]
    assert replay == list(zip(an.lab_day.astype(int), an.site)), "campaign not reproduced: analyses differ"
    probs = pd.read_csv(gd.OUT / "example_campaign_probs.csv")
    assert np.allclose(np.array(rec["probs"]), probs[zones].to_numpy(), atol=1e-5), \
        "campaign not reproduced: morning probabilities differ"
    assert oc == "localized" and model.sets[named] == (zone,) and sd == int(info["site_days"]), \
        "campaign not reproduced: outcome differs"
    first = min(a for a, _, _ in started) + gal.TURNAROUND
    named_morning = len(rec["probs"])
    mornings = [first, first + 1, named_morning]
    rows, worst = [], 0.0
    for t in mornings:
        known = [(c, y) for a, c, y in started if a + gal.TURNAROUND <= t]
        idx, y = map(np.array, zip(*known))
        misfit, hld, lp = terms(model, idx, y)
        worst = max(worst, float(np.abs(lp - model.log_posterior(idx, y)).max()))
        post = np.exp(lp)
        for z in range(len(zones)):
            hs = np.flatnonzero(model.label == z)
            h = hs[np.argmax(post[hs])]
            rows.append(dict(morning=t, composites=len(idx), zone=zones[z], P_zone=post[hs].sum(),
                             kappa=model.kappa[h], misfit=misfit[h], half_logdet=hld[h], p_h=post[h]))
    pd.DataFrame(rows).to_csv(gd.OUT / "worked_example_terms.csv", index=False, float_format="%.5f")
    known = [(a, c, y) for a, c, y in started if a + gal.TURNAROUND <= first]
    y_plant = next(y for _, c, y in known if c == plant)
    comp = [dict(lab_day=a, site=sites[c], y_rel=y - y_plant,
                 shares="; ".join(f"{zones[z]} {W[c, z]:.2f}" for z in np.argsort(-W[c]) if W[c, z] > 0.01))
            for a, c, y in known]
    pd.DataFrame(comp).to_csv(gd.OUT / "worked_example_composites.csv", index=False, float_format="%.4f")
    pd.Series(dict(zone=ex_zone, seed=seed, morning_first=first, morning_second=first + 1,
                   morning_named=named_morning, max_abs_check=worst)).to_csv(
        gd.OUT / "worked_example.csv", header=["value"], index_label="item")
    print(f"mornings {mornings}; decomposition matches Model.log_posterior to {worst:.2e}")


if __name__ == "__main__":
    main()
