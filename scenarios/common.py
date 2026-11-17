"""Settings and helpers shared by the analysis, figure, and value scripts, defined once here.

Random numbers: every random draw in the repository comes from `generator`, which builds a generator
from the project seed SEED, a stream that names the kind of draw, and the identity of the replicate.
A replicate is therefore drawn the same way whatever the order, chunking, number of worker processes,
or machine, and a setting that appears in several analyses gives the same result in each.
"""

import os
import subprocess
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]

# --- Random numbers -------------------------------------------------------------------------------
SEED = 20261103  # the project seed

# One stream per kind of draw, so adding one kind of run never shifts another.
STREAM_CAMPAIGN = 0       # simulated adaptive campaigns
STREAM_FIXED = 1          # fixed sampling plans
STREAM_DETECTION = 2      # detection limits
STREAM_WORKED_EXAMPLE = 3  # the worked example of the SI
STREAM_LAPLACE = 4        # the check of the Laplace approximation
STREAM_OBS = 5            # the robustness analyses of the observation model
STREAM_TRANSPORT = 6      # the transport sensitivity
STREAM_ODM = 7            # the resampling of the monitoring data
STREAM_ZONING = 8         # the zoning curves
STREAM_VALUES = 9         # summary statistics computed for the paper (bootstrap intervals)
STREAM_ACCURACY = 10      # Gaussian accuracy of fixed plans (greenway_localization.accuracy)
STREAM_NOISE_TAILS = 11   # calibration and bootstrap of the Student-t fits (noise_scaling.py)


def generator(stream: int, *ids: int) -> np.random.Generator:
    """Random generator for one replicate: the project seed, the stream, and the integers that identify
    the replicate (for example a case number and the replicate number)."""
    return np.random.default_rng(np.random.SeedSequence([SEED, int(stream), *(int(i) for i in ids)]))


# --- Zones and sites ------------------------------------------------------------------------------
# A zone has a site of its own when its outlet takes more than this share of its biomarker from the zone;
# otherwise it is a pass-through zone, found only by differencing.
OWN_SHARE = 0.99
# The 'rest' zone (what no cut takes, around the plant) is a hypothesis zone like the others when it carries
# at least this share of the plant composite; below it, it is negligible and sits at the overall level.
REST_MIN = 0.01
PLANT = "WT6011"  # the node of the treatment plant
INLETS = ("WT2203", "WT1420", "OS2272")  # the sampled sewers arriving at the plant

# --- Flows ----------------------------------------------------------------------------------------
# Dry-day rule for the reference plant flow, a key of scenarios/dry_weather_flow.RULES: less than 1 mm of
# rain on each of the sampling day and the three days before it, and no snow on the ground.
DRY_RULE = "4d_1mm"

# --- Maps -----------------------------------------------------------------------------------------
METRIC_CRS = 32617  # UTM zone 17N; all distances and maps are in metres


# --- Census ---------------------------------------------------------------------------------------
def census_api_key() -> str:
    """The CensusMapper API key: the CENSUSMAPPER_API_KEY environment variable or, on macOS, the login
    Keychain item "censusmapper-api-key". No key is stored in the repository."""
    if os.environ.get("CENSUSMAPPER_API_KEY"):
        return os.environ["CENSUSMAPPER_API_KEY"]
    return subprocess.run(["security", "find-generic-password", "-a", subprocess.getoutput("whoami"),
                           "-s", "censusmapper-api-key", "-w"], check=True, capture_output=True,
                          text=True).stdout.strip()
