"""Adaptive campaigns and fixed plans with an analysis that allows up to two hot zones.

The analysis "robust, two hot zones" of scenarios/greenway_adaptive.py holds every single zone and every
pair of zones as a hypothesis set, the zones of a pair sharing one factor from KAPPAS, with prior P_TWO on
two hot zones and 1 - P_TWO on one, spread evenly within each. A campaign names the set of hot zones
whose probability reaches STOP, which may be one zone (deciding there is only one) or a pair. A campaign
is correct when the named set is exactly the true set; for two hot zones, naming one of them alone and
naming a set with a wrong zone are reported too (one_of_two_alone, wrong_zone_named).

The runs are those of the one-zone analysis, with the same seeds, and with campaigns with two hot zones
added. Every output carries the suffix _multi, so the one-zone results are kept.

  --lag       held and lag campaigns (greenway_adaptive_lag.main)    localisation_adaptive_lag_multi.csv
  --kappa     hot-spot factor and background sweep                    localisation_kappa_multi.csv
  --mismatch  truth departing from the analysis model                 localisation_mismatch_multi.csv
  --example   the example campaign of Fig. 10 (after --lag)           example_campaign*_multi.csv
  --stress    same-day campaigns, stress tests, and fixed plans      localisation_adaptive_multi.csv,
              (section 2 of greenway_localisation.py)                 localisation_adaptive_stress_multi.csv,
                                                                      localisation_fixed_robust_multi.csv
  --compare   the one-zone analysis with two hot zones in the truth   localisation_two_hot_onezone.csv
              (held campaign, K = 2, the kappa sweep's settings and seeds at background 0.3)
  --time      time one held campaign with each analysis

Run: python -u scenarios/greenway_two_hot.py --lag (and the others; long runs, use the background)
"""

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import scenarios.greenway_adaptive as ga  # noqa: E402
import scenarios.greenway_adaptive_lag as gal  # noqa: E402
import scenarios.greenway_design as gd  # noqa: E402
import scenarios.greenway_localisation as gl  # noqa: E402

ANALYSIS, TAG = "robust, two hot zones", "_multi"


def setup():
    sites, zones, W, _ = gd.load("flow")
    ix = {s: k for k, s in enumerate(sites)}
    sigma = gl.site_sigma(sites, gd.NOISE["sigma_ln_plant"], gd.NOISE["sigma_ln_upstream"])
    plant = ix["WT6011"]
    upstream = [k for k in range(len(sites)) if k != plant]
    plant_mask = np.array([s in gd.NOISE["plant_sites"] for s in sites])
    return sites, list(zones), W, sigma, plant, upstream, plant_mask


def stress() -> None:
    """Section 2 of greenway_localisation.main() with the two-zone analysis: same-day campaigns under the
    realistic truth (K = 1, 2, 4), the stress tests with K = 2, and fixed plans analysed with the same
    posterior, each with one and with two hot zones."""
    sites, zones, W, sigma, plant, upstream, plant_mask = setup()
    real = dict(tau=gl.TAU)

    def campaign_row(label, K, n_rep, null=False, **kw):
        rows = ga.run_campaigns(W, sigma, plant_mask, plant, upstream, K, n_rep, analysis=ANALYSIS, null=null,
                                seed=K, **kw)
        d = dict(case=label, K=K, analysis=ANALYSIS, **ga.summarise(rows))
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in d.items()}, flush=True)
        return d

    arows = [campaign_row("realistic", K, gl.N_REP_ADAPT, **real) for K in (1, 2, 4)]
    pd.DataFrame(arows).to_csv(gd.OUT / f"localisation_adaptive{TAG}.csv", index=False, float_format="%.3f")
    srows = [
        campaign_row("ideal (Gaussian, no background)", 2, gl.N_REP_STRESS, noise="gauss"),
        campaign_row("realistic + level moving daily 0.3", 2, gl.N_REP_STRESS, level_sd=0.3, **real),
        campaign_row("background 0.5", 2, gl.N_REP_STRESS, tau=0.5),
        *[campaign_row(f"hot-spot factor {k:g}", 2, gl.N_REP_STRESS, kappa=k, **real) for k in (2.0, 3.0, 10.0)],
        campaign_row("no hot spot", 2, gl.N_REP_STRESS, null=True, **real),
        campaign_row("two hot zones", 2, gl.N_REP_STRESS, two_hot=True, **real),
        *[campaign_row(f"two hot zones, factor {k:g}", 2, gl.N_REP_STRESS, two_hot=True, kappa=k, **real)
          for k in (2.0, 3.0, 10.0)],
    ]
    pd.DataFrame(srows).to_csv(gd.OUT / f"localisation_adaptive_stress{TAG}.csv", index=False, float_format="%.3f")
    old = pd.read_csv(gd.OUT / "localisation_fixed_robust.csv")
    hot = pd.read_csv(gd.OUT / "greedy_hotspot.csv")
    ix = {s: k for k, s in enumerate(sites)}
    greedy = {}
    for part in hot.plan.iloc[-1].split("; "):
        s, n = part.split("x"); greedy[ix[s]] = int(n)
    plans = {f"greedy hot-spot, {int(hot.site_days.iloc[-1])} site-days": greedy,
             **{f"all {len(sites)} sites, {n} days": {k: n for k in range(len(sites))} for n in (3, 7, 14)}}
    assert set(plans) == set(old.plan), "fixed plans differ from localisation_fixed_robust.csv"
    frows = []
    for name, counts in plans.items():
        for hot_zones in (1, 2):
            th = dict(two_hot=True) if hot_zones == 2 else {}
            res = np.array(ga.fixed_accuracy(W, sigma, plant_mask, counts, gl.N_REP_ADAPT, analysis=ANALYSIS,
                                             **real, **th))
            frows.append(dict(plan=name, site_days=sum(counts.values()), analysis=ANALYSIS, truth="realistic",
                              hot_zones=hot_zones, correct=res[:, 0].mean(), correct_min_zone=res[:, 0].min(),
                              correct_confident=res[:, 1].mean(), first_correct=res[:, 2].mean()))
            print(frows[-1], flush=True)
    pd.DataFrame(frows).to_csv(gd.OUT / f"localisation_fixed_robust{TAG}.csv", index=False, float_format="%.3f")


def compare() -> None:
    """The one-zone analysis ("robust") on campaigns with two hot zones, for comparison with the two-zone
    analysis. Its campaigns with one hot zone are those of localisation_kappa.csv."""
    sites, zones, W, sigma, plant, upstream, plant_mask = setup()
    settings = [(tau, kappa) for tau in gal.TAU_SWEEP for kappa in gal.KAPPA_SWEEP]
    rows = []
    for i, (tau, kappa) in enumerate(settings):
        if tau != gl.TAU:
            continue
        r = ga.summarise(gal.run(W, sigma, plant_mask, plant, upstream, 2, "held", gal.N_REP,
                                 seed=gal.KAPPA_SEED + 10 * i, kappa=kappa, tau=tau, analysis="robust", two_hot=True))
        rows.append(dict(plan="adaptive, held, K=2", analysis="robust", hot_zones=2, kappa=kappa, tau=tau, **r))
        print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(gd.OUT / "localisation_two_hot_onezone.csv", index=False, float_format="%.3f")


def timing() -> None:
    sites, zones, W, sigma, plant, upstream, plant_mask = setup()
    for analysis in ("robust", ANALYSIS):
        model = ga.Model(W, sigma, plant_mask, analysis)
        for hot2 in (False, True):
            rng = np.random.default_rng(0)
            t0, sds = time.time(), []
            for _ in range(3):
                z2 = 3 if hot2 else None
                lf = ga.truth(rng, W.shape[1], hot=8, kappa=ga.HOT, tau=gl.TAU, second=z2)
                info = {}
                oc, named, sd, days = gal.simulate(model, lf, rng, plant, upstream, 2, "held", info=info)
                f = info.get("first")
                sds.append((oc, "+".join(zones[q] for q in model.sets[named]), sd,
                            f and (zones[f[0]], f[1])))
            print(f"{analysis}, {'two' if hot2 else 'one'} hot: {(time.time() - t0) / 3:.1f} s per campaign; {sds}",
                  flush=True)


if __name__ == "__main__":
    if "--time" in sys.argv:
        timing()
    if "--lag" in sys.argv:
        gal.main(ANALYSIS, TAG)
    if "--example" in sys.argv:
        gal.example_campaign(ANALYSIS, TAG)
    if "--kappa" in sys.argv:
        gal.kappa_sweep(ANALYSIS, TAG)
    if "--mismatch" in sys.argv:
        gal.mismatch_sweep(ANALYSIS, TAG)
    if "--stress" in sys.argv:
        stress()
    if "--compare" in sys.argv:
        compare()
