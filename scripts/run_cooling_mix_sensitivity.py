"""Regenerate the cooling-technology-mix elasticities table.

This reproduces the sensitivity-analysis loop in ``main.ipynb`` (the cells that
build ``cooling_mix_elasticities_table``): for every ordered pair of the six
cooling technologies, it sweeps the share of the first technology from 0% to 100%.
All pairs share one cooling-demand calculation. Each mix point evaluates the impacts
used to calculate the mean elasticities of electricity demand, emissions and material demand.
"""

from __future__ import annotations

import argparse
from itertools import permutations
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")  # post_process_SA_cooling_tech_mix always writes figures; run headless before pyplot loads

import pandas as pd

from cdm.constants import SCENARIOS
from cdm.figures_sensitivity import post_process_SA_cooling_tech_mix
from cdm.readers import (
    read_buildings,
    read_global_parameters,
    read_parameter_specific_data,
)
from cdm.sensitivity_analysis import cooling_demand_from_static_parameters, run_SA_for_cooling_technology_mix

COOLING_TECHS = ["ASHP", "GSHP", "WSHP", "chiller", "AC_split", "AC_mobile"]
PARAMETER_DIR = Path("data/input/parameters")
PARAMETERS_TOML = PARAMETER_DIR / "parameters.toml"


def _scenario_parameters(scenario: str) -> dict:
    return {
        "global": read_global_parameters(PARAMETERS_TOML, scenario),
        "building_type": read_parameter_specific_data(PARAMETER_DIR / "parameters_building_type.csv", scenario),
        "energy_class": read_parameter_specific_data(PARAMETER_DIR / "parameters_energy_class.csv", scenario),
        "cooling_technology": read_parameter_specific_data(
            PARAMETER_DIR / "parameters_cooling_technology.csv",
            scenario,
        ),
    }


def build_elasticities_table(
    building_type_parameters: list[dict],
    static_parameters: dict,
    calculation_steps: int,
    image_dir: str,
) -> pd.DataFrame:
    """Run the mix sweep for every ordered technology pair and collect mean elasticities."""
    Path(image_dir).mkdir(parents=True, exist_ok=True)
    baseline_demand = cooling_demand_from_static_parameters(
        static_parameters,
        static_parameters["global_parameters"],
        building_type_parameters,
    )
    rows = []
    for cooling_one, cooling_two in permutations(COOLING_TECHS, 2):
        sa_results = run_SA_for_cooling_technology_mix(
            cooling_tech_one=cooling_one,
            cooling_tech_two=cooling_two,
            building_type_parameters=building_type_parameters,
            static_parameters=static_parameters,
            calculation_steps=calculation_steps,
            baseline_demand=baseline_demand,
        )
        # Returns mean elasticity per impact, ordered [electricity, GHG, material]
        elasticities = post_process_SA_cooling_tech_mix(
            SA_results=sa_results,
            cooling_tech_one=cooling_one,
            cooling_tech_two=cooling_two,
            show_plots=False,
            image_dir=image_dir,
        )
        rows.append(
            {
                "cooling_tech_one": cooling_one,
                "cooling_tech_two": cooling_two,
                "elasticity_electricity_demand": elasticities.iloc[0, 0],
                "elasticity_carbon_emissions": elasticities.iloc[1, 0],
                "elasticity_material_demand": elasticities.iloc[2, 0],
            },
        )

    return pd.DataFrame(rows)


def main() -> None:
    """Regenerate the cooling-technology-mix elasticities table."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenario", choices=SCENARIOS, default="SQ")
    parser.add_argument("--buildings", required=True)
    parser.add_argument("--buildings-layer", required=True)
    parser.add_argument("--solar-fractions", required=True)
    parser.add_argument("--presence-load-factors", required=True)
    parser.add_argument("--weather-csv", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--image-dir", required=True, help="Directory for the SA figures; declared as a rule output.")
    parser.add_argument("--calculation-steps", type=int, default=20)
    args = parser.parse_args()

    parameters = _scenario_parameters(args.scenario)
    buildings = read_buildings(Path(args.buildings), args.buildings_layer)
    raw_weather_data = pd.read_csv(args.weather_csv, parse_dates=["date"])

    static_parameters = {
        "buildings": buildings,
        "raw_weather_data": raw_weather_data,
        "global_parameters": parameters["global"],
        "energy_class_parameters": parameters["energy_class"],
        "cooling_technology_parameters": parameters["cooling_technology"],
        "multi_directional_solar_radiation_fractions_path": args.solar_fractions,
        "presence_load_factors_path": args.presence_load_factors,
    }
    table = build_elasticities_table(
        parameters["building_type"],
        static_parameters,
        args.calculation_steps,
        args.image_dir,
    )

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(output, index=False)


if __name__ == "__main__":
    main()
