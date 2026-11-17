"""How SWMM applies the two kinds of load used in the Greenway model (Supplementary Information).

A three-node model, each node draining to its own outfall, is run for six hours:
- A: a dry-weather flow ([DWF]) of 1 L/s with an hourly pattern whose multiplier is hour + 1;
- B: an external inflow ([INFLOWS]) from a time series rising linearly from 0 at 0 h to 2 at 2 h;
- C: an external inflow with a baseline of 1 L/s and the same hourly pattern.

The checks: a [DWF] pattern and a baseline pattern hold each multiplier for the whole hour; a time
series is interpolated linearly between its points and taken as zero after its last point.
"""

import pytest

pyswmm = pytest.importorskip("pyswmm")

PATTERN = " ".join(str(float(h + 1)) for h in range(24))
INP = f"""[OPTIONS]
FLOW_UNITS LPS
FLOW_ROUTING DYNWAVE
START_DATE 10/01/2016
START_TIME 00:00:00
REPORT_START_DATE 10/01/2016
REPORT_START_TIME 00:00:00
END_DATE 10/01/2016
END_TIME 06:00:00
REPORT_STEP 00:05:00
ROUTING_STEP 5
[JUNCTIONS]
A 10 3 0 0 0
B 10 3 0 0 0
C 10 3 0 0 0
[OUTFALLS]
OA 9 FREE NO
OB 9 FREE NO
OC 9 FREE NO
[CONDUITS]
CA A OA 100 0.013 0 0 0 0
CB B OB 100 0.013 0 0 0 0
CC C OC 100 0.013 0 0 0 0
[XSECTIONS]
CA CIRCULAR 1 0 0 0 1
CB CIRCULAR 1 0 0 0 1
CC CIRCULAR 1 0 0 0 1
[DWF]
A FLOW 1.0 "hourly"
[PATTERNS]
hourly HOURLY {PATTERN}
[INFLOWS]
B FLOW ts FLOW 1.0 1.0 0.0
C FLOW "" FLOW 1.0 1.0 1.0 hourly
[TIMESERIES]
ts 0 0.0
ts 2 2.0
"""


@pytest.fixture(scope="module")
def lateral(tmp_path_factory):
    """{hours from the start: (A, B, C) lateral inflow, L/s}, every 15 minutes."""
    path = tmp_path_factory.mktemp("swmm") / "loading.inp"
    path.write_text(INP)
    out = {}
    with pyswmm.Simulation(str(path)) as sim:
        sim.step_advance(900)
        nodes = pyswmm.Nodes(sim)
        for _ in sim:
            t = round((sim.current_time - sim.start_time).total_seconds() / 3600, 2)
            out[t] = tuple(nodes[n].lateral_inflow for n in "ABC")
    return out


@pytest.mark.parametrize("t", [0.25, 0.75, 1.25, 1.75, 3.5, 5.75])
def test_patterns_hold_for_the_hour(lateral, t):
    multiplier = int(t) + 1
    assert lateral[t][0] == pytest.approx(multiplier)  # [DWF] x hourly pattern
    assert lateral[t][2] == pytest.approx(multiplier)  # [INFLOWS] baseline x hourly pattern


@pytest.mark.parametrize("t", [0.25, 0.5, 1.25, 1.75])
def test_time_series_is_linear(lateral, t):
    assert lateral[t][1] == pytest.approx(t, abs=0.01)


@pytest.mark.parametrize("t", [2.25, 3.0, 5.75])
def test_time_series_is_zero_after_its_last_point(lateral, t):
    assert lateral[t][1] == pytest.approx(0.0)
