"""Adaptive sampling with a laboratory turnaround and fixed samplers.

scenarios/greenway_adaptive.py chooses each day's sites from the results of every earlier day, so it
assumes results are back overnight. Here a result takes two days. Every candidate site has a fixed
sampler, as a programme would install; nothing is moved.

Timing. A 24 h composite of day d runs from the morning of day d to the morning of day d + 1. An
analysis started on lab day a has its result by the end of day a + 1, so it is known on the morning
of day a + 2. A composite of day d therefore steers the composite that starts on day d + 3.

Two versions (the analysis model, the site-choice rule, and the simulated truth are those of
greenway_adaptive.py; the stopping probability and the 40-day horizon too):

  "lag": each morning t, the plant and K different upstream sites are chosen to collect on day t,
         from the results known that morning (analyses started on days <= t - 2). Composite d is
         analysed on day d + 1. Days 1-40 are collected.
  "held": every sampler collects every day from day 1, and composites are held refrigerated for up
         to HOLD days. Each lab day t (from day 2), the plant composite of day t - 1 and K upstream
         composites chosen from those held (collected on days t - HOLD .. t - 1, not yet analysed;
         two of one site may be chosen if both are held) are analysed, from the results known that
         morning. Lab days 2-41 (40 batches) are analysed.

The site choice counts every composite already chosen, whether or not its result is back, and the
background that repeat composites of a site do not average out (as in greenway_adaptive.py).
A campaign stops on the first morning that one zone's posterior reaches 0.95; its site-days are the
analyses started before that morning (those in progress are counted), and its time to answer is the
number of days from the first collection to that morning. A campaign that never reaches 0.95 ends
when its last result is known.

Output: scenarios/greenway/localisation_adaptive_lag.csv.
Run: python scenarios/greenway_adaptive_lag.py
"""

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import scenarios.greenway_adaptive as ga  # noqa: E402
import scenarios.greenway_design as gd  # noqa: E402
import scenarios.greenway_localisation as gl  # noqa: E402

TURNAROUND = 2   # days from the start of an analysis to the morning its result is known
HOLD = 7         # days a composite can be held before analysis
N_REP = gl.N_REP_ADAPT
TAU = gl.TAU


def simulate(model, truth_lf, rng, plant, upstream, K, mode, noise="t", level_sd=0.0, bias=None, record=None,
             info=None):
    """One campaign. Returns (outcome, set named, site-days, days to answer); the stopping rule and the
    outcomes are those of ga.check_stop and ga.simulate. bias: a log offset per site that the truth carries
    on every day and the analysis does not know (None for none). record: a dict that, if given, receives
    each morning's probability of each zone being hot ("probs") and of each set ("set_probs"), and the
    analyses started ("started", as (lab day, site, value)). info: a dict that, if given, receives "first",
    the (zone, site-days, days to answer) of the first zone named, or None."""
    W, sig, nu_true = model.W, model.sigma, model.nu_true
    level = rng.normal(0, 1.0)
    n_days = ga.MAX_DAYS + 2
    shift = rng.normal(0, level_sd, n_days + 1) if level_sd else np.zeros(n_days + 1)
    lp0 = model.log_prior - np.logaddexp.reduce(model.log_prior)
    n = np.zeros(len(W))
    acc = [0.0, np.zeros_like(model.Dsite[0]), np.zeros_like(model.Dsite[0])]
    started = []  # (lab day, site, value)
    if record is not None:
        record["probs"], record["set_probs"], record["started"] = [], [], started

    def w_eff(c, k):
        return k / (model.var_sel[c] + k * model.var_bg[c])

    def gain(c, pw):
        dw = w_eff(c, n[c] + 1) - w_eff(c, n[c])
        dc = model.Dsite[c]
        D2 = (acc[2] + dw * dc**2) - (acc[1] + dw * dc) ** 2 / (acc[0] + dw)
        return (pw * (1 - np.exp(-np.maximum(D2, 0) / 8))).sum()

    def add(c):
        dw = w_eff(c, n[c] + 1) - w_eff(c, n[c])
        dc = model.Dsite[c]
        n[c] += 1
        acc[0] += dw; acc[1] += dw * dc; acc[2] += dw * dc**2

    def measure(c, d):
        mu = np.log(W[c] @ np.exp(truth_lf))
        e = (ga.t_scale(sig[c], nu_true[c]) * rng.standard_t(nu_true[c]) if noise == "t"
             else sig[c] * rng.normal())
        return level + shift[d] + mu + e + (bias[c] if bias is not None else 0.0)

    def posterior(t):
        known = [(c, y) for a, c, y in started if a + TURNAROUND <= t]
        if not known:
            return lp0, 0
        idx, y = map(np.array, zip(*known))
        return model.log_posterior(idx, y), len(known)

    held = {c: [] for c in upstream}  # collection days of unanalysed composites
    last_lab = ga.MAX_DAYS + 1  # last lab day: composites of days 1-40 (lag) or batches on days 2-41 (held)
    lp, n_known, first = lp0, 0, None
    for t in range(1, last_lab + TURNAROUND + 1):
        lp, n_known_t = posterior(t)
        if record is not None:
            record["probs"].append(model.zone_marginals(lp))
            record["set_probs"].append(model.zone_probs(lp)[0])
        if n_known_t > n_known:
            n_known = n_known_t
            g, first = ga.check_stop(model, lp, first, sum(1 for a, _, _ in started if a < t), t - 1)
            if info is not None:
                info["first"] = first
            if g is not None:
                return "localised", g, sum(1 for a, _, _ in started if a < t), t - 1
        post = np.exp(lp)
        pw = model.pair_weights(post)
        if mode == "lag":
            if t > ga.MAX_DAYS:
                continue
            todays = [plant]; add(plant)
            for _ in range(K):
                bc = max((c for c in upstream if c not in todays), key=lambda c: gain(c, pw))
                todays.append(bc); add(bc)
            for c in todays:  # collected on day t, analysed on day t + 1
                started.append((t + 1, c, measure(c, t)))
        else:
            for c in upstream:
                if t >= 2:
                    held[c].append(t - 1)
                held[c] = [d for d in held[c] if d >= t - HOLD]
            if t < 2 or t > last_lab:
                continue
            add(plant)
            started.append((t, plant, measure(plant, t - 1)))
            for _ in range(K):
                avail = [c for c in upstream if held[c]]
                bc = max(avail, key=lambda c: gain(c, pw))
                d = held[bc].pop()  # freshest held composite of that site
                add(bc)
                started.append((t, bc, measure(bc, d)))
    pz, _ = model.zone_probs(lp)
    return ("one named" if first else "inconclusive"), int(pz.argmax()), len(started), last_lab + TURNAROUND - 1


def _campaigns(args):
    (W, sigma, plant_mask, plant, upstream, K, mode, zone, n_rep, seed, kw) = args
    model = ga.Model(W, sigma, plant_mask, kw.get("analysis", "robust"))
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_rep):
        z, z2 = zone, None
        if kw.get("two_hot"):  # two hot zones: zone and one other, drawn at random
            z2 = int(rng.choice([q for q in range(W.shape[1]) if q != zone]))
        lf = ga.truth(rng, W.shape[1], hot=z, kappa=kw.get("kappa", ga.HOT), tau=kw.get("tau", 0.0), second=z2)
        # Upstream site bias (unmeasured flow): one log offset per site for the campaign; the plant and
        # its inlets, whose flows the plant measures, carry none.
        bias = rng.normal(0, kw["bias"], len(W)) * ~plant_mask if kw.get("bias") else None
        info = {}
        oc, named, sd, days = simulate(model, lf, rng, plant, upstream, K, mode, noise=kw.get("noise", "t"),
                                       level_sd=kw.get("level_sd", 0.0), bias=bias, info=info)
        out.append(ga.outcome(model, [q for q in (z, z2) if q is not None], oc, named, sd, days, info.get("first")))
    return out


def run(W, sigma, plant_mask, plant, upstream, K, mode, n_rep, null=False, seed=0, workers=10, **kw):
    zones = [None] * W.shape[1] if null else list(range(W.shape[1]))
    jobs = [(W, sigma, plant_mask, plant, upstream, K, mode, z, n_rep, seed * 1000 + j, kw)
            for j, z in enumerate(zones)]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        return [r for part in ex.map(_campaigns, jobs) for r in part]


def main(analysis: str = "robust", tag: str = "") -> None:
    """analysis: a key of ga.ANALYSES; tag is appended to the output name. With an analysis that allows
    two hot zones, campaigns with two hot zones (the zone and one other at random) are added."""
    two = ga.ANALYSES[analysis].get("max_hot", 1) >= 2
    sites, zones, W, _ = gd.load()
    ix = {s: k for k, s in enumerate(sites)}
    sigma = gl.site_sigma(sites, gd.NOISE["sigma_ln_plant"], gd.NOISE["sigma_ln_upstream"])
    plant = ix["WT6011"]
    upstream = [k for k in range(len(sites)) if k != plant]
    plant_mask = np.array([s in gd.NOISE["plant_sites"] for s in sites])
    real = dict(tau=TAU)
    rows = []

    def row(case, K, mode, null=False, **kw):
        d = dict(case=case, K=K, mode=mode, analysis=analysis,
                 **ga.summarise(run(W, sigma, plant_mask, plant, upstream, K, mode, N_REP, null=null,
                                    seed=K, analysis=analysis, **kw)))
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in d.items()}, flush=True)
        rows.append(d)

    # Upstream analyses a day: 1, 2, and 4 for the main results; the one-zone analysis also runs the
    # longer sweep up to every upstream site each day (SI). Seeds depend on K only, so each row is the same
    # whichever others are run.
    ks = (1, 2, 4) if two else (*ga.K_SWEEP, len(upstream))
    for mode in ("lag", "held"):
        for K in ks:
            row("realistic", K, mode, **real)
        row("no hot spot", 2, mode, null=True, **real)
        row("realistic + level moving daily 0.3", 2, mode, level_sd=0.3, **real)
        if two:
            row("two hot zones", 2, mode, two_hot=True, **real)
    pd.DataFrame(rows).to_csv(gd.OUT / f"localisation_adaptive_lag{tag}.csv", index=False, float_format="%.3f")


KAPPA_SWEEP = (2.0, 3.0, 5.0, 7.0, 10.0)
TAU_SWEEP = (0.3, 0.5)
KAPPA_SEED = 9000  # setting i (tau, kappa in order) uses seed KAPPA_SEED + 10 i; run() and fixed_accuracy() take seed * 1000 + zone


def kappa_sweep(analysis: str = "robust", tag: str = "") -> None:
    """Localization against the hot-spot factor. The main results use kappa = 5, a strong, early
    local outbreak, and this reports the result as a function of kappa. The evidence puts typical excesses
    of a neighbourhood of 10,000-25,000 people over the rest of a city at about 1.5-3 and early local
    outbreaks at 5-10, and the persistent between-zone background at a log SD of about 0.2-0.5, so the
    truth's background is run at 0.3 and 0.5 (the analysis model keeps TAU_A = 0.3 and kappa in KAPPAS).
    Plans: the held-composite adaptive campaign with K = 2 and the two fixed plans of
    greenway_localisation.py (greedy hot-spot plan, all sites x 7 days), analysed with the same posterior.
    Each (tau, kappa) setting has its own seed, KAPPA_SEED + 10 i, shared by its three plans.
    With an analysis that allows two hot zones (a key of ga.ANALYSES), every setting is also run with two
    hot zones, the zone and one other at random. tag is appended to the output name.
    Output: scenarios/greenway/localisation_kappa.csv.
    Run: python -u scenarios/greenway_adaptive_lag.py --kappa"""
    two = ga.ANALYSES[analysis].get("max_hot", 1) >= 2
    import re
    import time
    sites, zones, W, _ = gd.load()
    ix = {s: k for k, s in enumerate(sites)}
    sigma = gl.site_sigma(sites, gd.NOISE["sigma_ln_plant"], gd.NOISE["sigma_ln_upstream"])
    plant = ix["WT6011"]
    upstream = [k for k in range(len(sites)) if k != plant]
    plant_mask = np.array([s in gd.NOISE["plant_sites"] for s in sites])
    hot = pd.read_csv(gd.OUT / "greedy_hotspot.csv")
    full = hot[hot.pairs_separable >= 1.0].iloc[0]
    greedy = {ix[n]: int(k) for n, k in re.findall(r"(\w+)x(\d+)", full.plan)}
    plans = {f"greedy hot-spot, {sum(greedy.values())} site-days": greedy,
             f"all {len(sites)} sites, 7 days": {k: 7 for k in range(len(sites))}}
    rows = []
    settings = [(tau, kappa) for tau in TAU_SWEEP for kappa in KAPPA_SWEEP]
    t0 = time.time()
    for i, (tau, kappa) in enumerate(settings):
            seed = KAPPA_SEED + 10 * i
            for hot_zones in ((1, 2) if two else (1,)):
                th = dict(two_hot=True) if hot_zones == 2 else {}
                r = ga.summarise(run(W, sigma, plant_mask, plant, upstream, 2, "held", N_REP, seed=seed,
                                     kappa=kappa, tau=tau, analysis=analysis, **th))
                rows.append(dict(plan="adaptive, held, K=2", hot_zones=hot_zones, kappa=kappa, tau=tau, **r))
                print(rows[-1], flush=True)
                for name, counts in plans.items():
                    res = np.array(ga.fixed_accuracy(W, sigma, plant_mask, counts, N_REP, analysis=analysis,
                                                     seed=seed, kappa=kappa, tau=tau, **th))
                    rows.append(dict(plan=name, hot_zones=hot_zones, kappa=kappa, tau=tau,
                                     site_days_median=sum(counts.values()), correct=res[:, 1].mean(),
                                     best_guess=res[:, 0].mean(), correct_min_zone=res[:, 1].min(),
                                     first_correct=res[:, 2].mean()))
                    print(rows[-1], flush=True)
            el = time.time() - t0
            print(f"[{time.strftime('%H:%M:%S')}] setting {i + 1}/{len(settings)}, elapsed {el / 60:.1f} min, "
                  f"about {el / (i + 1) * (len(settings) - i - 1) / 60:.0f} min left", flush=True)
    pd.DataFrame(rows).to_csv(gd.OUT / f"localisation_kappa{tag}.csv", index=False, float_format="%.3f")


MIS_TAU = (0.2, 0.3, 0.5, 0.8)
MIS_KAPPA = (2.0, 3.0, 5.0, 10.0)
MIS_BIAS = (0.0, 0.1, 0.2, 0.3)
MIS_REP, MIS_CHUNK = 100, 25


def mismatch_sweep(analysis: str = "robust", tag: str = "") -> None:
    """Reliability when the truth departs from the analysis model. The analysis model (a key of
    ga.ANALYSES) is fixed: by default "robust" (background TAU_A = 0.3, t errors at the fitted nu, kappa in KAPPAS, W and the site flows as modelled).
    The simulated truth varies in its background between zones (MIS_TAU), its hot-spot factor
    (MIS_KAPPA), and a bias at each upstream site that the analysis does not know (MIS_BIAS, the log sd of
    one offset per site per campaign, standing for unmeasured flow). Plan: the held-composite adaptive
    campaign with K = 2. MIS_REP campaigns per zone and setting.
    Outputs: scenarios/greenway/localisation_mismatch.csv (one row per setting, with the Monte Carlo
    standard error of the share correct) and localisation_mismatch_zones.csv (share correct per zone),
    each with tag appended to the name. The same seeds are used for every analysis, so each truth is the same.
    Run: python -u scenarios/greenway_adaptive_lag.py --mismatch
    or, with the cautious analysis (background TAU_CAUTIOUS = 0.5):
    python -u scenarios/greenway_adaptive_lag.py --mismatch-cautious"""
    import time
    from concurrent.futures import as_completed
    sites, zones, W, _ = gd.load()
    ix = {s: k for k, s in enumerate(sites)}
    sigma = gl.site_sigma(sites, gd.NOISE["sigma_ln_plant"], gd.NOISE["sigma_ln_upstream"])
    plant = ix["WT6011"]
    upstream = [k for k in range(len(sites)) if k != plant]
    plant_mask = np.array([s in gd.NOISE["plant_sites"] for s in sites])
    settings = [(t, k, b) for t in MIS_TAU for k in MIS_KAPPA for b in MIS_BIAS]
    jobs, owner = [], []
    for i, (tau, kappa, bias) in enumerate(settings):
        for z in range(W.shape[1]):
            for c in range(MIS_REP // MIS_CHUNK):
                seed = 7_000_000 + i * 10_000 + z * 100 + c
                jobs.append((W, sigma, plant_mask, plant, upstream, 2, "held", z, MIS_CHUNK, seed,
                             dict(tau=tau, kappa=kappa, bias=bias, analysis=analysis)))
                owner.append(i)
    parts = [[] for _ in settings]
    t0 = time.time()
    print(f"analysis {analysis!r}: {len(settings)} settings, {len(jobs)} jobs of {MIS_CHUNK} campaigns", flush=True)
    with ProcessPoolExecutor(max_workers=10) as ex:
        futs = {ex.submit(_campaigns, j): n for n, j in enumerate(jobs)}
        for done, fu in enumerate(as_completed(futs), 1):
            parts[owner[futs[fu]]].extend(fu.result())
            if done % 20 == 0 or done == len(jobs):
                el = time.time() - t0
                print(f"[{time.strftime('%H:%M:%S')}] job {done}/{len(jobs)}, elapsed {el / 60:.1f} min, "
                      f"about {el / done * (len(jobs) - done) / 60:.0f} min left", flush=True)
    rows, zrows = [], []
    for (tau, kappa, bias), part in zip(settings, parts):
        r = ga.summarise(part)
        n = len(part)
        r["correct_se"] = np.sqrt(r["correct"] * (1 - r["correct"]) / n)
        n_loc = r["localised"] * n
        p = r["correct_given_localised"]
        r["correct_given_localised_se"] = np.sqrt(p * (1 - p) / n_loc) if n_loc else np.nan
        rows.append(dict(tau=tau, kappa=kappa, bias=bias, n=n, **r))
        a = np.array([(q[0], q[3]) for q in part])
        for z in range(W.shape[1]):
            zrows.append(dict(tau=tau, kappa=kappa, bias=bias, zone=zones[z], correct=a[a[:, 0] == z, 1].mean()))
    pd.DataFrame(rows).to_csv(gd.OUT / f"localisation_mismatch{tag}.csv", index=False, float_format="%.4f")
    pd.DataFrame(zrows).to_csv(gd.OUT / f"localisation_mismatch{tag}_zones.csv", index=False, float_format="%.4f")
    print(pd.DataFrame(rows)[["tau", "kappa", "bias", "correct", "correct_given_localised", "inconclusive",
                              "site_days_median"]].round(3).to_string(index=False), flush=True)


EX_ZONE, EX_SEEDS = "Z09", 40


def example_campaign(analysis: str = "robust", tag: str = "") -> None:
    """One campaign recorded day by day, for the worked example in the paper: the held-composite
    campaign with K = 2, a HOT-fold hot spot in EX_ZONE, and the realistic truth (background TAU). Of the
    first EX_SEEDS seeds, the one whose campaign names the right zone with the site-days closest to the
    median of the main held K = 2 result (localisation_adaptive_lag.csv) is kept. With two hot zones allowed, the campaign
    rarely confirms that EX_ZONE is the only hot zone, so the seed is chosen by the first zone named, against
    the median site-days to the first naming.
    Outputs: scenarios/greenway/example_campaign_probs.csv (each morning's probability of each zone),
    example_campaign_analyses.csv (each analysis: lab day, site, and the site's share from EX_ZONE), and
    example_campaign.csv (the seed kept and how it was chosen).
    analysis: a key of ga.ANALYSES; tag is appended to every output name, and the target is the median of
    localisation_adaptive_lag<tag>.csv. With two hot zones allowed, the probs file gives each zone's
    probability of being hot and example_campaign_sets<tag>.csv each set's probability.
    Run: python -u scenarios/greenway_adaptive_lag.py --example"""
    sites, zones, W, _ = gd.load()
    ix = {s: k for k, s in enumerate(sites)}
    sigma = gl.site_sigma(sites, gd.NOISE["sigma_ln_plant"], gd.NOISE["sigma_ln_upstream"])
    plant = ix["WT6011"]
    upstream = [k for k in range(len(sites)) if k != plant]
    plant_mask = np.array([s in gd.NOISE["plant_sites"] for s in sites])
    model = ga.Model(W, sigma, plant_mask, analysis)
    zone = list(zones).index(EX_ZONE)
    main_res = pd.read_csv(gd.OUT / f"localisation_adaptive_lag{tag}.csv")
    target = main_res[(main_res.case == "realistic") & (main_res.K == 2) & (main_res["mode"] == "held")]
    two = len(model.sets) > len(zones)
    target = float(target["first_site_days_median" if two else "site_days_median"].iloc[0])
    runs = []
    for seed in range(EX_SEEDS):
        rng = np.random.default_rng(seed)
        lf = ga.truth(rng, W.shape[1], hot=zone, kappa=ga.HOT, tau=TAU)
        rec, info = {}, {}
        oc, named, sd, days = simulate(model, lf, rng, plant, upstream, 2, "held", record=rec, info=info)
        if two:  # the first zone named, as "only one hot zone" is rarely confirmed within the campaign
            f = info.get("first")
            runs.append((seed, f is not None and f[0] == zone, f[1] if f else sd, f[2] if f else days, rec, sd))
        else:
            runs.append((seed, oc == "localised" and model.sets[named] == (zone,), sd, days, rec, sd))
        print(f"seed {seed + 1}/{EX_SEEDS}: {oc}, named {'+'.join(zones[q] for q in model.sets[named])}, "
              f"{sd} site-days", flush=True)
    seed, _, sd, days, rec, sd_total = min((r for r in runs if r[1]), key=lambda r: (abs(r[2] - target), r[0]))
    probs = pd.DataFrame(np.array(rec["probs"]), columns=list(zones))
    probs.insert(0, "morning", np.arange(1, len(probs) + 1))
    probs.to_csv(gd.OUT / f"example_campaign_probs{tag}.csv", index=False, float_format="%.5f")
    if len(model.sets) > len(zones):
        sp = pd.DataFrame(np.array(rec["set_probs"]), columns=["+".join(zones[q] for q in s) for s in model.sets])
        sp.insert(0, "morning", np.arange(1, len(sp) + 1))
        sp.to_csv(gd.OUT / f"example_campaign_sets{tag}.csv", index=False, float_format="%.5f")
    an = pd.DataFrame([(a, sites[c], W[c, zone]) for a, c, _ in rec["started"]],
                      columns=["lab_day", "site", f"share_from_{EX_ZONE}"])
    an.to_csv(gd.OUT / f"example_campaign_analyses{tag}.csv", index=False, float_format="%.4f")
    named_ok = sum(r[1] for r in runs)
    pd.Series(dict(zone=EX_ZONE, seed=seed, seeds=EX_SEEDS, seeds_named_right=named_ok, site_days=sd,
                   target_site_days=target, site_days_total=sd_total, first_named_day=days)).to_csv(gd.OUT / f"example_campaign{tag}.csv", header=["value"],
                                                    index_label="item")
    print(f"kept seed {seed}: {sd} site-days (target {target:g}), named on morning {len(probs)}; "
          f"{named_ok} of {EX_SEEDS} seeds named {EX_ZONE}", flush=True)


if __name__ == "__main__":
    if "--example" in sys.argv:
        example_campaign()
    elif "--mismatch-cautious" in sys.argv:
        mismatch_sweep("robust, cautious background", "_cautious")
    elif "--mismatch" in sys.argv:
        mismatch_sweep()
    elif "--kappa" in sys.argv:
        kappa_sweep()
    else:
        main()
