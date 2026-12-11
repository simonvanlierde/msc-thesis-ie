"""Input readers for the cooling demand model.

@author: Simon van Lierde
"""

from __future__ import annotations

import csv
import json
import tomllib
from pathlib import Path

import geopandas as gpd

from cdm.constants import REQUIRED_GLOBAL_PARAMETERS

# The stock we model: in-use residential and office buildings with a known energy label.
# Handed to GDAL as an attribute filter so the ~60% of rows we would immediately drop are
# never decoded. `IS NOT NULL` is the SQL spelling of the .dropna() this replaces.
MODELLED_END_USE_FILTER = "end_use IN ('woonfunctie', 'kantoorfunctie', 'residential', 'office')"
BUILDING_ROW_FILTER = f"status = 'Pand in gebruik' AND energy_label IS NOT NULL AND {MODELLED_END_USE_FILTER}"


# Relative to the repository root, where the scripts and the Snakefile run.
PARAMETER_DIR = Path("data/input/parameters")
PARAMETERS_TOML = PARAMETER_DIR / "parameters.toml"
PARAMETER_TABLES = {
    kind: PARAMETER_DIR / f"parameters_{kind}.csv" for kind in ("building_type", "energy_class", "cooling_technology")
}
SOLAR_FRACTIONS_CSV = PARAMETER_DIR / "multidirectional_solar_radiation_fractions.csv"
PRESENCE_LOAD_FACTORS_CSV = PARAMETER_DIR / "presence_load_factors.csv"


def load_parameters(scenario: str) -> dict:
    """Load the global parameters and the per-group parameter tables for a scenario."""
    return {
        "global": read_global_parameters(PARAMETERS_TOML, scenario),
        **{kind: read_parameter_specific_data(path, scenario) for kind, path in PARAMETER_TABLES.items()},
    }


def read_buildings(buildings_path: Path, layer_name: str = "BAG_buildings") -> gpd.GeoDataFrame:
    """Reads the buildings for which the cooling demand is calculated from a GeoPackage file.

    Rows outside the modelled stock are excluded by ``BUILDING_ROW_FILTER`` during the read itself.

    Args:
        buildings_path (Path): The path to the GeoPackage file containing the buildings for which the cooling demand is calculated.
        layer_name (str, optional): The name of the layer in the GeoPackage file containing the buildings for which the cooling demand is calculated. Defaults to "BAG_buildings".

    Returns:
        gpd.GeoDataFrame: The GeoDataFrame containing the buildings for which the cooling demand is calculated.
    """
    return gpd.read_file(filename=buildings_path, layer=layer_name, where=BUILDING_ROW_FILTER).assign(
        # Translate end use from Dutch to English. Scoped to end_use: a frame-wide .replace()
        # would rewrite these strings in any column that ever came to hold them.
        end_use=lambda df: df["end_use"].replace({"woonfunctie": "residential", "kantoorfunctie": "office"}),
    )


def read_global_parameters(global_parameters_path: Path, scenario: str | None = None) -> dict[str, float]:
    """Reads the global parameters for the cooling demand model from the consolidated parameters.toml.

    ``scenario`` selects the ``[base]`` values merged with the ``[scenario.<scenario>]`` overrides.

    Args:
        global_parameters_path (Path): The path to the parameters.toml file.
        scenario (str, optional): The scenario whose overrides to merge onto ``[base]``. Defaults to None.

    Returns:
        dict[str, float]: The dictionary containing the global parameters for the cooling demand model.
    """
    with global_parameters_path.open("rb") as toml_file:
        config = tomllib.load(toml_file)
    merged = {**config.get("base", {}), **config.get("scenario", {}).get(scenario, {})}

    # Fail loudly at load if the config is missing a parameter the model needs, rather than
    # deep inside the model with a cryptic KeyError.
    missing = REQUIRED_GLOBAL_PARAMETERS - merged.keys()
    if missing:
        msg = f"parameters.toml (scenario {scenario!r}) is missing required global parameters: {sorted(missing)}"
        raise ValueError(msg)

    # Keep list-valued parameters (e.g. energy_class_ranges) as lists; coerce the rest to float
    return {key: value if isinstance(value, list) else float(value) for key, value in merged.items()}


def read_parameter_specific_data(parameters_path: Path, scenario: str | None = None) -> list[dict]:
    """Reads the building, energy label or cooling technology parameters for the cooling demand model from a csv file.

    Each record mixes value types (an integer id, a string name, optional list-valued columns and float parameters), so the dictionaries are intentionally left untyped at the value level. The consolidated tidy csv carries a ``scenario`` column; rows are filtered to ``scenario`` and the marker column is dropped.

    Args:
        parameters_path (Path): The path to the csv file containing the parameters for the cooling demand model.
        scenario (str, optional): The scenario to keep. Defaults to None.

    Returns:
        list[dict]: The list of dictionaries containing the parameters for the cooling demand model.
    """
    with parameters_path.open() as csv_file:
        reader = csv.DictReader(csv_file)
        parameter_specific_data = []
        for row in reader:
            if row["scenario"] != scenario:  # keep only the requested scenario, then drop the marker column
                continue
            del row["scenario"]
            parameter_specific_data.append({key: _parse_parameter_value(key, value) for key, value in row.items()})
        return parameter_specific_data


def _parse_parameter_value(key: str, value: str) -> int | str | list | float:
    """Type a parameter CSV field by its column name: ``*_int`` ids, energy-label lists, floats, else the name string."""
    if key.endswith("_int"):  # class id (building type, energy class or cooling technology as an integer)
        return int(value)
    if key.startswith("energy_labels_included_"):  # energy label lists
        return json.loads(value)
    try:
        return float(value)
    except ValueError:  # the class name column (e.g. "New highrise residential")
        return value
