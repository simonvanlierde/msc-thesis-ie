"""Snakemake wrappers for the two halves of the model in ``cdm.model``: cooling demand, then impacts."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import cast

import geopandas as gpd
import numpy as np
import pandas as pd

from cdm.aggregation import aggregate_results
from cdm.constants import ENERGY_LABEL_LIST_COLUMNS, PARAMETER_COLUMNS_TO_DROP_AFTER_CALCULATIONS, SCENARIOS
from cdm.model import run_city_cooling_demand_stage, run_impact_stage
from cdm.readers import load_parameters, read_buildings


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
    """Run the expensive half of the model and write its per-building and city-hourly results."""
    parameters = load_parameters(args.scenario)
    buildings, city_Wh = run_city_cooling_demand_stage(
        read_buildings(Path(args.buildings), args.buildings_layer),
        pd.read_csv(args.weather_csv, parse_dates=["date"]),
        parameters["global"],
        parameters["building_type"],
        parameters["energy_class"],
        args.presence_load_factors,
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
    """Run the cheap half of the model on the cooling-demand stage output, and aggregate it."""
    parameters = load_parameters(args.scenario)
    buildings, _impact_summary = run_impact_stage(
        gpd.read_parquet(args.cooling_demand),
        parameters["global"],
        parameters["building_type"],
        parameters["cooling_technology"],
    )
    buildings_agg = aggregate_results(buildings, parameters["global"])

    geodata_output_path = Path(args.geodata_output)
    csv_output_path = Path(args.csv_output)
    geodata_output_path.parent.mkdir(parents=True, exist_ok=True)
    csv_output_path.parent.mkdir(parents=True, exist_ok=True)

    buildings_to_file = _drop_array_columns(buildings).drop(
        columns=list(PARAMETER_COLUMNS_TO_DROP_AFTER_CALCULATIONS),
        errors="ignore",
    )
    # The published GeoPackage keeps the cooling technology averages just before the cooling metrics.
    averages = buildings_to_file.columns[buildings_to_file.columns.str.startswith("avg_")]
    rest = buildings_to_file.columns.drop(averages)
    split = rest.get_loc("E_cooling_kWh")
    buildings_to_file = buildings_to_file[[*rest[:split], *averages, *rest[split:]]]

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
