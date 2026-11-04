"""Apply the 5,000-person floor of the wider candidate pool to the flow each site actually receives.

candidates_min5000.csv counts the people upstream of a site through the network graph, so a site
below a flow split is credited with everyone above the split. In the hydraulic model some of these
sites receive almost no flow (e.g. OS1546, 0.2 L/s, with about 6,900 people "upstream"). Here a
site's population is taken as its share of the plant's mean flow times the catchment population
(infiltration included, so approximate), and new sites below MIN_POP are dropped. The current
sites are kept whatever their flow.

Input: pool_min5000/greenway/sensitivities.npz (all candidates through the transport model).
Output: pool_min5000_flow/greenway/sensitivities.npz (the kept sites, the "pool" case of
equity_alternatives.py) and pool_min5000_flow/sites.csv.

Run: python scenarios/equity/equity_pool_filter.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
EQ = ROOT / "scenarios" / "equity"
MIN_POP = 5000
CURRENT = [str(s) for s in np.load(ROOT / "scenarios" / "greenway" / "sensitivities.npz")["sites"]]


def main() -> None:
    d = dict(np.load(EQ / "pool_min5000" / "greenway" / "sensitivities.npz"))
    sites = list(d["sites"])
    pop = pd.read_csv(ROOT / "hydraulics" / "greenway" / "node_loading.csv")["population"].sum()
    flow_pop = d["Q_mean"] / d["Q_mean"][sites.index("WT6011")] * pop
    c = pd.read_csv(EQ / "candidates_min5000.csv", index_col="node")
    keep = np.array([s in CURRENT or fp >= MIN_POP for s, fp in zip(sites, flow_pop)])
    out = EQ / "pool_min5000_flow" / "greenway"
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / "sensitivities.npz", **{k: (v[keep] if getattr(v, "ndim", 0) >= 1 and len(v) == len(sites) else v)
                                          for k, v in d.items()})
    pd.DataFrame({"node": sites, "kind": c["kind"].reindex(sites).fillna("trunk maintenance hole").to_numpy(),
                  "graph_pop": c["upstream_pop"].reindex(sites).to_numpy(), "flow_pop": flow_pop, "kept": keep}
                 ).to_csv(EQ / "pool_min5000_flow" / "sites.csv", index=False, float_format="%.0f")
    print(f"kept {keep.sum()} of {len(sites)} sites; dropped: {[s for s, k in zip(sites, keep) if not k]}")


if __name__ == "__main__":
    main()
