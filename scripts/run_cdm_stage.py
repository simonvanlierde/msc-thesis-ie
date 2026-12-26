"""Snakemake wrappers for the thesis cooling-demand notebook stages.

The code below follows the executable cells in ``main.ipynb`` and delegates the
scientific calculations to the existing ``cdm`` package.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import cast

import geopandas as gpd
import numpy as np
import pandas as pd

from cdm.aggregation import aggregate_results
from cdm.constants import ENERGY_LABEL_LIST_COLUMNS, PARAMETER_COLUMNS_TO_DROP_AFTER_CALCULATIONS, SCENARIOS
from cdm.environmental import (
    calculate_environmental_impacts_from_cooling_demand,
    calculate_environmental_parameters_for_cooling_technologies,
)
from cdm.hourly import cooling_metrics_with_city_demand
from cdm.parameters import add_cooling_technology_data_to_buildings, add_parameters_to_buildings
from cdm.readers import PARAMETERS_TOML, load_parameters, read_buildings, read_global_parameters
from cdm.time_series import create_time_series


def _drop_array_columns(buildings: pd.DataFrame) -> gpd.GeoDataFrame:
    # GeoPackage cannot serialize array-valued cells (the hourly Q_* series). Only object-dtype
    # columns can hold arrays (the geometry column has its own dtype and is left alone); scan the
    # whole column, not just iloc[0], so a column whose first cell is None but whose later cells
    # are arrays is still dropped rather than crashing the write.
    # The input is a GeoDataFrame at runtime (pandas ops preserve the subclass), but the cdm
    # helpers annotate plain DataFrames, so accept that and cast the subclass back for .to_file.
    array_columns = [
        column
        for column in buildings.columns
        if buildings[column].dtype == object
        and buildings[column].map(lambda value: isinstance(value, np.ndarray)).any()
    ]
    return cast("gpd.GeoDataFrame", buildings.drop(columns=array_columns))


def run_cooling_demand(args: argparse.Namespace) -> None:
    """Run the notebook's parameter assignment, time series and CDM steps."""
    parameters = load_parameters(args.scenario)
    global_parameters = parameters["global"]
    building_type_parameters = parameters["building_type"]
    energy_class_parameters = parameters["energy_class"]
    cooling_technology_parameters = parameters["cooling_technology"]

    buildings = read_buildings(Path(args.buildings), args.buildings_layer)
    raw_weather_data = pd.read_csv(args.weather_csv, parse_dates=["date"])

    buildings = add_parameters_to_buildings(
        buildings,
        global_parameters,
        building_type_parameters,
        energy_class_parameters,
    )
    cooling_technologies = calculate_environmental_parameters_for_cooling_technologies(
        cooling_technology_parameters,
        global_parameters,
    )
    buildings = add_cooling_technology_data_to_buildings(buildings, cooling_technologies)
    time_series = create_time_series(
        global_parameters,
        raw_weather_data,
        args.presence_load_factors,
    )
    buildings, city_Wh = cooling_metrics_with_city_demand(
        buildings,
        time_series,
        global_parameters,
        workers=args.workers,
    )

    write_intermediate(buildings, Path(args.output))
    city_hourly = Path(args.city_hourly_output)
    city_hourly.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"Q_cooling_demand_Wh": city_Wh}).to_csv(city_hourly, index=False)


def write_intermediate(buildings: pd.DataFrame, path: Path) -> None:
    """Write the cooling-demand stage output as GeoParquet, the only format the lca stage reads."""
    path.parent.mkdir(parents=True, exist_ok=True)
    # The label lists only map labels to energy classes. GeoParquet would keep them as arrays, which the
    # lca stage then drops with the hourly arrays, so leave them out here; the published file drops them too.
    _drop_array_columns(buildings).drop(columns=list(ENERGY_LABEL_LIST_COLUMNS)).to_parquet(path, compression="zstd")


def run_lca(args: argparse.Namespace) -> None:
    """Run the notebook's environmental-impact and aggregation steps."""
    global_parameters = read_global_parameters(PARAMETERS_TOML, args.scenario)

    buildings = gpd.read_parquet(args.cooling_demand)
    buildings, _impact_summary = calculate_environmental_impacts_from_cooling_demand(
        buildings,
        global_parameters,
    )
    buildings_agg = aggregate_results(buildings, global_parameters)

    geodata_output_path = Path(args.geodata_output)
    csv_output_path = Path(args.csv_output)
    geodata_output_path.parent.mkdir(parents=True, exist_ok=True)
    csv_output_path.parent.mkdir(parents=True, exist_ok=True)

    buildings_to_file = _drop_array_columns(buildings).drop(
        columns=list(PARAMETER_COLUMNS_TO_DROP_AFTER_CALCULATIONS),
        errors="ignore",
    )

    buildings_to_file.to_file(geodata_output_path, layer=args.geodata_output_layer, driver="GPKG")
    buildings_agg.to_csv(csv_output_path, index=False)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for a single pipeline stage."""
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="stage", required=True)

    cooling = subparsers.add_parser("cooling-demand")
    cooling.add_argument("--scenario", choices=SCENARIOS, required=True)
    cooling.add_argument("--buildings", required=True)
    cooling.add_argument("--buildings-layer", required=True)
    cooling.add_argument("--presence-load-factors", required=True)
    cooling.add_argument("--weather-csv", required=True)
    cooling.add_argument("--output", required=True, help="GeoParquet file the lca stage reads")
    cooling.add_argument(
        "--city-hourly-output",
        required=True,
        help="CSV of the city's chronological hourly cooling demand (Wh), for the coincident peak",
    )
    cooling.add_argument(
        "--workers",
        type=int,
        help="threads computing building chunks at once (default: 4, or fewer cores if that is all there is)",
    )
    cooling.set_defaults(func=run_cooling_demand)

    lca = subparsers.add_parser("lca")
    lca.add_argument("--scenario", choices=SCENARIOS, required=True)
    lca.add_argument("--cooling-demand", required=True, help="GeoParquet file from the cooling-demand stage")
    lca.add_argument("--geodata-output", required=True)
    lca.add_argument("--geodata-output-layer", required=True)
    lca.add_argument("--csv-output", required=True)
    lca.set_defaults(func=run_lca)

    return parser.parse_args()


def main() -> None:
    """Run the requested stage."""
    args = parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
