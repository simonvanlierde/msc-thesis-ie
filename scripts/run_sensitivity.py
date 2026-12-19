"""Run the curated sensitivity-analysis set and emit SM figures + a summary table.

Each sweep evaluates the stock and weather supplied by the pipeline. Thermodynamic calculations use building
chunks, and impact-only sweeps share their cooling demand.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")  # headless: the SA plot helpers only write files

import pandas as pd

from cdm.constants import SCENARIOS
from cdm.figures_sensitivity import post_process_SA_results
from cdm.parameters import add_parameters_to_buildings
from cdm.readers import load_parameters, read_buildings
from cdm.sensitivity_analysis import (
    SA_SPECS,
    build_static_parameters,
    cooling_demand_from_static_parameters,
    reference_values_for,
    run_sa,
)
from cdm.thermodynamic import DEFAULT_CHUNK_WORKERS


def main() -> None:
    """Run every SA in SA_SPECS, save a figure per SA, and write the elasticity summary table."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenario", choices=SCENARIOS, default="SQ")
    parser.add_argument("--buildings", required=True)
    parser.add_argument("--buildings-layer", required=True)
    parser.add_argument("--presence-load-factors", required=True)
    parser.add_argument("--weather-csv", required=True)
    parser.add_argument("--image-dir", required=True, help="Directory for the SA figures; declared as a rule output.")
    parser.add_argument("--output", required=True)
    parser.add_argument("--steps", type=int, default=21)
    parser.add_argument(
        "--workers",
        type=int,
        help=f"total thread budget for cooling demand (default: up to {DEFAULT_CHUNK_WORKERS})",
    )
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be at least 1")
    if args.workers is not None and args.workers < 1:
        parser.error("--workers must be at least 1")
    workers = args.workers or min(DEFAULT_CHUNK_WORKERS, os.process_cpu_count() or 1)

    # The plots mark every scenario's value of the swept parameter, so all scenarios are loaded.
    scenario_params = {s: load_parameters(s) for s in SCENARIOS}
    global_param_dict = {s: p["global"] for s, p in scenario_params.items()}
    cooling_tech_param_dict = {s: p["cooling_technology"] for s, p in scenario_params.items()}
    building_type_param_dict = {s: p["building_type"] for s, p in scenario_params.items()}
    params = scenario_params[args.scenario]
    buildings = read_buildings(Path(args.buildings), args.buildings_layer)
    # read_buildings returns the raw stock; the `building_type` archetype is added by
    # add_parameters_to_buildings. Parameterise a copy once to get the stock prevalence
    # the market-penetration SA and its reference need.
    buildings_with_type = add_parameters_to_buildings(
        buildings.copy(),
        params["global"],
        params["building_type"],
        params["energy_class"],
    )
    building_type_prevalence = buildings_with_type["building_type"].value_counts(normalize=True)
    raw_weather_data = pd.read_csv(args.weather_csv, parse_dates=["date"])
    static_parameters = build_static_parameters(
        buildings,
        raw_weather_data,
        params,
        args.presence_load_factors,
        workers=workers,
    )

    image_dir = Path(args.image_dir)
    image_dir.mkdir(parents=True, exist_ok=True)

    baseline_demand = cooling_demand_from_static_parameters(
        static_parameters,
        params["global"],
        params["building_type"],
    )
    rows = []
    for spec in SA_SPECS:
        sa_results = run_sa(
            spec,
            static_parameters,
            args.steps,
            building_type_prevalence,
            baseline_demand=baseline_demand,
        )
        refs = reference_values_for(
            spec,
            global_param_dict,
            cooling_tech_param_dict,
            building_type_param_dict,
            building_type_prevalence,
        )
        elasticities = post_process_SA_results(
            SA_results=sa_results,
            reference_values=refs,
            variable_name_print=spec.print_name,
            variable_unit_print=spec.unit,
            image_dir=image_dir,
        )
        # post_process_SA_results returns a Series (elasticity per impact at the reference value).
        row = {"variable": spec.variable_name}
        row.update({f"elasticity_{label}": float(elasticities[label]) for label in elasticities.index})
        rows.append(row)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output, index=False)


if __name__ == "__main__":
    main()
