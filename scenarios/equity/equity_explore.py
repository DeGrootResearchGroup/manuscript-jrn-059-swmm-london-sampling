"""Exploratory look at the 2021 Census dissemination-area (DA) data for an equity analysis of the
Greenway sampling plans. The single-indicator summaries are exploratory; two outputs feed the
rest of the analysis: da_zone_population.csv (the people of each DA in each zone, read by
equity_indices.py, equity_students.py, and paper/make_paper_values.py) and zone_indicators.csv
(zone populations, read by the design scripts in scenarios/equity/).

Steps:
1. Fetch candidate socio-economic vectors for the DAs of CD 3539 from CensusMapper (cached in
   scenarios/equity/cache/; the CensusMapper API key is read as in scenarios/census_fetch.py).
2. Take the model's own population allocation (hydraulics/greenway_data.py: pipe_population,
   2021 dissemination blocks on the pipes within a set distance, by private drain connections,
   placed at each pipe's upstream node). Each block lies in one DA, so summing the blocks by DA
   gives the people of each DA in each zone, the "rest" zone around the plant included.
3. Aggregate the indicators to zones (count indicators summed, then rates; medians as
   population-weighted means of DA medians), and to sites through W_flow.
4. Report within-zone and between-zone spread of each indicator, and how the zone standard
   deviations of the designed plans (zone_sd.csv) line up with deprivation.

Outputs in scenarios/equity/: da_indicators.csv, da_zone_population.csv, zone_indicators.csv,
site_indicators.csv, zone_spread.csv, and a printed summary.

Run: python scenarios/equity/equity_explore.py
"""

import subprocess
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import yaml
import pycancensus as pc
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]
COMPOSITE = yaml.safe_load((ROOT / "config" / "params.yaml").read_text())["design"]["composite"]  # 24 h composite type
sys.path.insert(0, str(ROOT))
from hydraulics.greenway_data import OUTLET, load_network, pipe_population  # noqa: E402

OUT = ROOT / "scenarios" / "equity"
GREENWAY = ROOT / "scenarios" / "greenway"

# Indicator: (numerator vector, denominator vector); denominator None = a DA statistic (median or rate)
INDICATORS = {
    "lim_at": ("v_CA21_1025", "v_CA21_1010"),          # in low income (LIM-AT), private households
    "no_cert_25_64": ("v_CA21_5868", "v_CA21_5865"),   # no certificate, diploma or degree, 25-64
    "vis_min": ("v_CA21_4875", "v_CA21_4872"),         # visible minority
    "indigenous": ("v_CA21_4204", "v_CA21_4201"),      # Indigenous identity
    "renter": ("v_CA21_4239", "v_CA21_4237"),          # renter households
    "not_suitable": ("v_CA21_4262", "v_CA21_4260"),    # crowding: housing not suitable
    "shelter_30": ("v_CA21_4290", "v_CA21_4288"),      # shelter cost >= 30 % of income
    "major_repairs": ("v_CA21_4274", "v_CA21_4272"),   # dwellings needing major repairs
    "recent_immig": ("v_CA21_4431", "v_CA21_4404"),    # immigrated 2016-2021
    "lone_parent": ("v_CA21_548", "v_CA21_443"),       # one-parent-family households
    "unemployed": ("v_CA21_6501", None),               # rate computed below from 6498 + 6501
    "age_65plus": ("v_CA21_251", "v_CA21_8"),
    "age_0_14": ("v_CA21_11", "v_CA21_8"),
    "med_hh_income_at": ("v_CA21_907", None),          # median after-tax household income ($)
}
EXTRA = ["v_CA21_6498"]


def api_key() -> str:
    """The CensusMapper API key: the CENSUSMAPPER_API_KEY environment variable, or else, on macOS, the
    login Keychain item "censusmapper-api-key". No key is stored in the repository."""
    import os
    if os.environ.get("CENSUSMAPPER_API_KEY"):
        return os.environ["CENSUSMAPPER_API_KEY"]
    return subprocess.run(["security", "find-generic-password", "-a", subprocess.getoutput("whoami"),
                           "-s", "censusmapper-api-key", "-w"], check=True, capture_output=True,
                          text=True).stdout.strip()


def fetch() -> pd.DataFrame:
    vectors = sorted({v for pair in INDICATORS.values() for v in pair if v} | set(EXTRA))
    pc.set_cache_path(str(OUT / "cache"))
    d = pc.get_census(dataset="CA21", regions={"CD": ["3539"]}, vectors=vectors, level="DA",
                      api_key=api_key(), quiet=True)
    # CensusMapper names columns "v_CA21_xxx: label"; keep the vector id only
    d = d.rename(columns={c: c.split(":")[0] for c in d.columns}).rename(columns={"GeoUID": "id"})
    d["id"] = d["id"].astype(str)
    return d.set_index("id")


def da_zone_population() -> pd.DataFrame:
    """People of each DA in each zone (the "rest" zone included), from the model's block allocation,
    and each DA's census population (da_pop)."""
    net = load_network(lambda msg: None)
    G = net.catchment(OUTLET).graph
    pipes = pipe_population(net)  # one row per pipe and block it serves
    zones = pd.read_csv(ROOT / "scenarios" / "zones" / "zones_proposed.csv", index_col="node")["zone"]
    up = pd.Series({k: u for u, _, k in G.edges(keys=True)})  # pipe -> upstream node
    p = pipes[pipes.index.isin(up.index)]
    e = pd.DataFrame({"da": p["da"].astype(str).to_numpy(), "people": p["population"].to_numpy(),
                      "zone": up.reindex(p.index).map(zones).fillna("rest").to_numpy()})
    t = e.groupby(["da", "zone"])["people"].sum().unstack(fill_value=0.0)
    da = gpd.read_file(ROOT / "data" / "census" / "da_2021_cd3539.gpkg")
    t["da_pop"] = pd.to_numeric(da.set_index(da["id"].astype(str))["pop"], errors="coerce").reindex(t.index)
    return t


def rates(counts: pd.DataFrame) -> pd.DataFrame:
    r = pd.DataFrame(index=counts.index)
    for name, (num, den) in INDICATORS.items():
        if den:
            r[name] = counts[num] / counts[den].replace(0, np.nan)
    lf = counts["v_CA21_6498"] + counts["v_CA21_6501"]
    r["unemployed"] = counts["v_CA21_6501"] / lf.replace(0, np.nan)
    return r


def main() -> None:
    d = fetch()
    d.to_csv(OUT / "da_indicators.csv")
    r_da = rates(d)
    print(f"{len(d)} DAs fetched; missing (suppressed) share per indicator:")
    print(r_da.join(d["v_CA21_907"]).isna().mean().round(3).to_string())

    t = da_zone_population()
    t.to_csv(OUT / "da_zone_population.csv", float_format="%.2f")
    zcols = [c for c in t.columns if c != "da_pop"]
    frac = t[zcols].div(t["da_pop"].replace(0, np.nan), axis=0)  # share of each DA's people per zone
    in_zones = t[zcols].sum(axis=1)
    print(f"\nDAs with people on Greenway pipes: {len(t)}; people {in_zones.sum():,.0f}; "
          f"DAs split across >1 zone: {(t[zcols].gt(1).sum(axis=1) > 1).sum()}; "
          f"DAs with <90 % of their people in the catchment: {(in_zones / t['da_pop'] < 0.9).sum()}")

    # Zone indicators: allocate each DA's counts to zones in proportion to its people there.
    num_cols = sorted({v for pair in INDICATORS.values() for v in pair if v} | set(EXTRA))
    num_cols = [c for c in num_cols if c != "v_CA21_907"]
    counts = d.reindex(t.index)[num_cols].fillna(0.0)
    zc = pd.DataFrame({z: (counts.mul(frac[z].fillna(0.0), axis=0)).sum() for z in zcols}).T
    zr = rates(zc)
    inc = d.reindex(t.index)["v_CA21_907"]
    zr["med_hh_income_at"] = [np.nansum(inc * t[z]) / t.loc[inc.notna(), z].sum() for z in zcols]
    zr.insert(0, "population_da", t[zcols].sum().round(0))
    zr.to_csv(OUT / "zone_indicators.csv", float_format="%.4f")
    print("\nZone indicators (block allocation, summed by DA):")
    print(zr.round(3).to_string())

    # Site profiles through the flow-weighted representation fractions.
    s = np.load(GREENWAY / "sensitivities.npz")
    W = pd.DataFrame(s[f"W_{COMPOSITE}"], index=s["sites"], columns=s["zones"]).dropna()[zcols]
    W = W.div(W.sum(axis=1), axis=0)
    site = W @ zr.drop(columns="population_da")
    site.to_csv(OUT / "site_indicators.csv", float_format="%.4f")
    print("\nIndicator profile represented at each site (W_flow-weighted zone rates):")
    print(site[["lim_at", "renter", "vis_min", "med_hh_income_at"]].round(3).to_string())

    # Within-zone vs between-zone spread (population-weighted SD over DAs, as in Saingam et al., 2024).
    rows = []
    for name in list(INDICATORS):
        x = (r_da[name] if name in r_da else d["v_CA21_907"]).reindex(t.index)
        within = []
        for z in zcols:
            w = t[z].where(x.notna(), 0.0)
            if w.sum() > 0:
                m = np.nansum(w * x) / w.sum()
                within.append(np.sqrt(np.nansum(w * (x - m) ** 2) / w.sum()))
        rows.append({"indicator": name, "between_zone_sd": zr[name].std(ddof=0),
                     "median_within_zone_sd": np.median(within),
                     "zone_min": zr[name].min(), "zone_max": zr[name].max(),
                     "da_p10": x.quantile(0.1), "da_p90": x.quantile(0.9)})
    spread = pd.DataFrame(rows).set_index("indicator")
    spread.to_csv(OUT / "zone_spread.csv", float_format="%.4f")
    print("\nSpread of each indicator: between zones vs within zones (DA level):")
    print(spread.round(3).to_string())

    # How plan uncertainty lines up with deprivation (few zones: illustrative only).
    sd = pd.read_csv(GREENWAY / "zone_sd.csv", index_col="zone")
    print(f"\nSpearman rho, zone SD of each full-rank plan vs zone indicator (n = {len(sd)}):")
    for plan in sd.columns[sd.notna().any()]:
        out = {k: spearmanr(sd[plan], zr.loc[sd.index, k]).statistic for k in
               ["lim_at", "renter", "vis_min", "med_hh_income_at"]}
        print(f"  {plan}: " + ", ".join(f"{k} {v:+.2f}" for k, v in out.items()))
    print("\nZone SD (greedy full rank) vs zone population, Spearman: "
          f"{spearmanr(sd.iloc[:, -1], zr.loc[sd.index, 'population_da']).statistic:+.2f}")


if __name__ == "__main__":
    main()
