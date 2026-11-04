"""Fisher information under Student-t errors. The composite errors are heavy-tailed (the classical
sigma is well above the robust one), so the Gaussian information at the robust sigma is the right
design quantity only if the eventual analysis is robust.

For e = s t_nu (scale s), the Fisher information about a location parameter is (nu+1)/((nu+3) s^2).
The design sigma is a robust (MAD-based) sigma, sigma_r = 1.4826 MAD. For t_nu,
MAD = s q_nu with q_nu = the 0.75 quantile of t_nu, so s = sigma_r / (1.4826 q_nu) and
    I_t = (nu+1)/(nu+3) (1.4826 q_nu)^2 / sigma_r^2 = 1 / sigma_eff^2,
    sigma_eff / sigma_r = sqrt((nu+3)/(nu+1)) / (1.4826 q_nu)        (t-likelihood analysis).
A Gaussian least-squares analysis of the same data pays the full variance s^2 nu/(nu-2):
    sigma_LS / sigma_r = sqrt(nu/(nu-2)) / (1.4826 q_nu)               (nu > 2).
Every row of the design Fisher matrix is scaled by the same factor, so (apart from the fixed log k
prior) zone sd scales by sigma_eff/sigma_r and separations by its inverse.

nu: 3 (default; for t_3 the t-likelihood information is about 0.86 / sigma_r^2, close to the
Gaussian value), a sweep 2-30, and the values fitted in scenarios/review/noise_scaling.py, applied
per site. That fit (Student-t on the N1 daily residuals from the leave-one-out trend, post-switch,
calibrated by simulation) gives nu = 5.4 (90 % interval 3.1-10.7) at GRWY, from 278 days, and
nu = 3.0 (1.5-6.4) at VICT, from 93 days.

Outputs: obs_tlik.csv (factors), obs_tlik_plans.csv (zone sd, separation, greedy site-days).
Run: python -W ignore scenarios/review/obs_tlik.py
"""

import numpy as np
import pandas as pd
from scipy import stats

from obs_common import (SIGMA_PAIR, out, GREEDY_LABEL, MODE, GREEDY_HOT, H, J, NOISE, OUT, SIGMA, SITES, W, gd, greedy_hotspot, pairs_stats, schur,
                        sd_summary, sigma_sites)

# Fitted in scenarios/review/noise_scaling.py (N1 post-switch, leave-one-out residual, calibrated by
# simulation): GRWY nu = 5.4 (3.1-10.7), VICT nu = 3.0 (1.5-6.4). Applied as plant/inlets 5.4,
# upstream 3.0.
NU_FIT = None
NU_SITE = {"plant": 5.4, "upstream": 3.0}


def factors(nu: float) -> dict:
    q = stats.t.ppf(0.75, nu) * 1.4826
    eff = (nu + 1) / (nu + 3)
    return dict(nu=nu, s_over_sigma_r=1 / q, efficiency_vs_gaussian_same_scale=eff,
                fisher_times_sigma_r2=eff * q**2, sigma_eff_over_sigma_r=np.sqrt(1 / (eff * q**2)),
                sigma_LS_over_sigma_r=np.sqrt(nu / (nu - 2)) / q if nu > 2 else np.inf)


def plan_stats(counts, sigma):
    F = gd.fisher(J, counts, sigma)
    med, mx = sd_summary(gd.zone_std(schur(F), H))
    mn, frac = pairs_stats(gd.discrimination(W, counts, sigma))
    return med, mx, mn, frac


def main() -> None:
    nus = [2.0, 2.5, 3.0, 4.0, 5.0, 5.4, 7.0, 10.0, 30.0, np.inf]
    if NU_FIT is not None:
        nus = sorted(set(nus + [NU_FIT]))
    f = pd.DataFrame([factors(nu) if np.isfinite(nu) else dict(
        nu=np.inf, s_over_sigma_r=1.0, efficiency_vs_gaussian_same_scale=1.0, fisher_times_sigma_r2=1.0,
        sigma_eff_over_sigma_r=1.0, sigma_LS_over_sigma_r=1.0) for nu in nus])
    f.to_csv(out("obs_tlik.csv"), index=False, float_format="%.4f")
    print(f.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    n = len(SITES)
    plans = {f"all {n} x 7 d": {i: 7 for i in range(n)}, GREEDY_LABEL: GREEDY_HOT}
    cases = [(f"Gaussian at sigma_r {SIGMA_PAIR[0]:.2f}/{SIGMA_PAIR[1]:.2f} (design)", 1.0)]
    for nu in [3.0] + ([NU_FIT] if NU_FIT else []):
        r = factors(nu)
        cases += [(f"t{nu:g}-likelihood analysis", r["sigma_eff_over_sigma_r"]),
                  (f"Gaussian LS analysis of t{nu:g} errors", r["sigma_LS_over_sigma_r"])]
    plant = np.array([s in NOISE["plant_sites"] for s in SITES])
    fp, fu = factors(NU_SITE["plant"]), factors(NU_SITE["upstream"])
    cases += [("t-likelihood, fitted nu (5.4 plant/inlets, 3.0 upstream)",
               np.where(plant, fp["sigma_eff_over_sigma_r"], fu["sigma_eff_over_sigma_r"])),
              ("Gaussian LS, fitted nu (5.4 / 3.0)",
               np.where(plant, fp["sigma_LS_over_sigma_r"], fu["sigma_LS_over_sigma_r"]))]
    rows = []
    for label, fac in cases:
        sigma = SIGMA * fac
        fac = float(np.unique(np.round(fac, 4))[0]) if np.ndim(fac) == 0 or len(np.unique(np.round(fac, 4))) == 1 \
            else "/".join(f"{x:.3f}" for x in (fac[plant][0], fac[~plant][0]))
        steps = greedy_hotspot(sigma, cap=120)
        for p, counts in plans.items():
            med, mx, mn, frac = plan_stats(counts, sigma)
            rows.append(dict(case=label, sigma_factor=fac, plan=p, median_zone_sd=med, max_zone_sd=mx,
                             min_separation=mn, pairs_separable=frac,
                             greedy_site_days_all_pairs=steps[-1]["site_days"] if steps[-1]["pairs_separable"] == 1
                             else np.nan))
    t = pd.DataFrame(rows)
    t.to_csv(out("obs_tlik_plans.csv"), index=False, float_format="%.4f")
    print(t.to_string(index=False, float_format=lambda x: f"{x:.3f}"))


if __name__ == "__main__":
    main()
