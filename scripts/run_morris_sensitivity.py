"""Screen four cooling-model inputs with the Morris method."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from SALib.analyze import morris as morris_analysis
from SALib.sample import morris as morris_sampling

from cdm.constants import SCENARIOS
from cdm.readers import read_buildings
from cdm.sensitivity_analysis import global_sensitivity_step, run_cooling_demand_stage
from scripts.run_cdm_stage import PARAMETER_TABLES, PARAMETERS_TOML, load_parameters

# Temperature and grid bounds span the modelled scenarios. Halving or increasing
# the per-building UHI ceiling by half tests dependence on the raster.
THERMAL_BOUNDS = {
    "T_thresh_C": (23.0, 26.0),
    "uhi_scale": (0.5, 1.5),
    "delta_T_summer_C": (0.0, 1.27),
}
GRID_PARAMETER = "carbon_intensity_electric_grid_kgCO2eq_kWh"
BOUNDS = {**THERMAL_BOUNDS, GRID_PARAMETER: (0.029, 0.2622)}
LEVELS = 4
MIN_TRAJECTORIES = 2
INDICES = ("mu", "mu_star", "sigma", "mu_star_conf")


def evaluate_design(design: np.ndarray, static: dict) -> pd.DataFrame:
    """Evaluate responses in trajectory order, reusing demand across grid values."""
    by_thermal_inputs: dict[tuple[float, ...], list[int]] = {}
    for index, row in enumerate(design):
        by_thermal_inputs.setdefault(tuple(row[:-1]), []).append(index)

    evaluations = {}
    for thermal_values, indices in by_thermal_inputs.items():
        parameters = {**static["global_parameters"], **dict(zip(THERMAL_BOUNDS, thermal_values, strict=True))}
        demand = run_cooling_demand_stage(
            static["buildings"].copy(),
            static["raw_weather_data"].copy(deep=False),
            parameters,
            static["building_type_parameters"],
            static["energy_class_parameters"],
            static["solar_fractions"],
            static["presence_load_factors"],
            workers=static["workers"],
        )
        for index in indices:
            evaluations[index] = global_sensitivity_step(GRID_PARAMETER, design[index, -1], parameters, static, demand)
    return pd.DataFrame.from_dict(evaluations, orient="index").sort_index()


def screen(static: dict, scenario: str, trajectories: int, seed: int) -> pd.DataFrame:
    """Report unscaled Morris effects by response, in each response's units."""
    problem = {"num_vars": len(BOUNDS), "names": list(BOUNDS), "bounds": list(BOUNDS.values())}
    design = morris_sampling.sample(problem, trajectories, num_levels=LEVELS, seed=np.random.default_rng(seed))
    responses = evaluate_design(design, static)
    rows = []
    for output, response in responses.items():
        values = response.to_numpy(dtype=float)
        if not np.isfinite(values).all():
            msg = f"non-finite model results for {output}"
            raise ValueError(msg)
        results = morris_analysis.analyze(problem, design, values, num_levels=LEVELS, seed=np.random.default_rng(seed))
        for index, parameter in enumerate(results["names"]):
            lower, upper = BOUNDS[parameter]
            rows.append(
                {
                    "scenario": scenario,
                    "output": output,
                    "parameter": parameter,
                    "lower": lower,
                    "upper": upper,
                    "trajectories": trajectories,
                    "levels": LEVELS,
                    "seed": seed,
                    **{name: float(results[name][index]) for name in INDICES},
                },
            )
    return pd.DataFrame(rows)


def main() -> int:
    """Write the Morris index table for the requested case."""
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="Exit codes: 0 success, 1 empty or invalid model results, 2 usage, 3 execution failure.",
    )
    parser.add_argument("--scenario", choices=SCENARIOS, default="SQ")
    parser.add_argument("--buildings", type=Path, required=True)
    parser.add_argument("--buildings-layer", required=True)
    parser.add_argument("--solar-fractions", required=True)
    parser.add_argument("--presence-load-factors", required=True)
    parser.add_argument("--weather-csv", type=Path, required=True)
    parser.add_argument("--trajectories", type=int, default=16, help="Random Morris trajectories (default: 16).")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42).")
    parser.add_argument("--workers", type=int, default=4, help="Threads per cooling demand run (default: 4).")
    parser.add_argument("--output", type=Path, required=True, help="Output CSV of indices by response and input.")
    args = parser.parse_args()
    if args.trajectories < MIN_TRAJECTORIES:
        parser.error(f"--trajectories must be at least {MIN_TRAJECTORIES}")
    if args.seed < 0:
        parser.error("--seed must be non-negative")
    if args.workers < 1:
        parser.error("--workers must be at least 1")
    inputs = (
        args.buildings,
        args.weather_csv,
        Path(args.solar_fractions),
        Path(args.presence_load_factors),
        PARAMETERS_TOML,
        *PARAMETER_TABLES.values(),
    )
    if args.output.resolve() in {path.resolve() for path in inputs}:
        parser.error("--output must not replace an input")

    try:
        buildings = read_buildings(args.buildings, args.buildings_layer)
        if buildings.empty:
            msg = "no modelled buildings remain after filtering"
            raise ValueError(msg)  # noqa: TRY301 - Input failure uses the model-results exit code.
        parameters = load_parameters(args.scenario)
        static = {
            "buildings": buildings,
            "raw_weather_data": pd.read_csv(args.weather_csv, parse_dates=["date"]),
            "global_parameters": parameters["global"],
            "building_type_parameters": parameters["building_type"],
            "energy_class_parameters": parameters["energy_class"],
            "cooling_technology_parameters": parameters["cooling_technology"],
            "solar_fractions": args.solar_fractions,
            "presence_load_factors": args.presence_load_factors,
            "workers": args.workers,
        }
        indices = screen(static, args.scenario, args.trajectories, args.seed)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=args.output.parent) as temp_dir:
            output = Path(temp_dir) / args.output.name
            indices.to_csv(output, index=False)
            output.replace(args.output)
    except ValueError as error:
        print(f"error: {str(error)!r}", file=sys.stderr)  # noqa: T201
        return 1
    except Exception as error:  # noqa: BLE001 - CLI boundary maps execution failures to the documented exit code.
        print(f"error: {str(error)!r}", file=sys.stderr)  # noqa: T201
        return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
