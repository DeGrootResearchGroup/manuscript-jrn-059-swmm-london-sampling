"""Biomarker decay kinetics: config loading and the aquakin model.

All numeric values come from ``config/params.yaml``. The aquakin model is
rendered from ``config/biomarkers.model.yaml`` so the YAML holds structure
only and the rate constants exist in exactly one place.
"""

from __future__ import annotations

from pathlib import Path
from string import Template

import yaml

ROOT = Path(__file__).resolve().parents[1]
PARAMS_FILE = ROOT / "config" / "params.yaml"
MODEL_TEMPLATE = ROOT / "config" / "biomarkers.model.yaml"
BUILD_DIR = ROOT / "build"

SPECIES = ("RNA", "PMMoV")


def load_params(path: str | Path = PARAMS_FILE) -> dict:
    with open(path, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def rate_constant(params: dict, species: str, T_C: float | None = None) -> float:
    """First-order decay rate (1/d) at temperature ``T_C`` (default: sewer temperature).

    ``k = k_ref * theta ** (T - T_ref)``, the same form aquakin applies.
    """
    kin = params["kinetics"]
    T = kin["sewer_temperature_C"] if T_C is None else T_C
    sp = kin[species]
    return sp["k_ref_per_day"] * sp["theta"] ** (T - kin["ref_temperature_C"])


def render_model_yaml(params: dict, out_dir: str | Path = BUILD_DIR) -> Path:
    kin = params["kinetics"]
    text = Template(MODEL_TEMPLATE.read_text(encoding="utf-8")).substitute(
        T_sewer_K=kin["sewer_temperature_C"] + 273.15,
        T_ref_K=kin["ref_temperature_C"] + 273.15,
        k_RNA=kin["RNA"]["k_ref_per_day"],
        theta_RNA=kin["RNA"]["theta"],
        k_PMMoV=kin["PMMoV"]["k_ref_per_day"],
        theta_PMMoV=kin["PMMoV"]["theta"],
    )
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "biomarkers.yaml"
    path.write_text(text, encoding="utf-8")
    return path


def load_aquakin_model(params: dict, out_dir: str | Path = BUILD_DIR):
    """Render the YAML from ``params`` and compile it with aquakin.

    Note: ``import aquakin`` enables JAX float64 globally.
    """
    import aquakin

    model = aquakin.load_model_from_file(render_model_yaml(params, out_dir))
    if model.time_unit != "d":
        raise ValueError(f"expected model time unit 'd', got {model.time_unit!r}")
    return model
