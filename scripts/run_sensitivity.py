"""Run the curated sensitivity-analysis set and emit SM figures + a summary table.

Each sweep evaluates the stock and weather supplied by the pipeline. Thermodynamic calculations use building
chunks, and impact-only sweeps share their cooling demand.
"""

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")  # headless: the SA plot helpers call plt.show(); Agg makes that a no-op

import pandas as pd

from cdm import figures_sensitivity
from cdm.constants import SCENARIOS
from cdm.figures_sensitivity import post_process_SA_results
from cdm.parameters import add_parameters_to_buildings
from cdm.readers import load_parameters, read_buildings
from cdm.sensitivity_analysis import (
    LIGHTING_SWEEP_PARAMETER,
    PEAK_COOLING_CAP_PARAMETER,
    cooling_demand_from_static_parameters,
    run_SA_for_total_market_penetration,
    run_SA_for_variable_in_cooling_technology_parameters,
    run_SA_for_variable_in_global_parameters,
)
from cdm.thermodynamic import DEFAULT_CHUNK_WORKERS


@dataclass(frozen=True)
class SASpec:
    """One sensitivity analysis: which variable, which runner, and the swept range."""

    variable_name: str
    kind: str  # "global" | "cooling_tech" | "market_penetration"
    start: float
    end: float
    print_name: str = ""
    unit: str = ""
    # Unit label of a per-unit sensitivity (% change of output per unit of input) for interval-scale
    # inputs, where a percent change of the input has no meaning; empty reports an elasticity.
    per_unit: str = ""


# The 15 SAs the paper draft leans on, ranges copied from the corresponding main.ipynb cells, plus the
# solar shading factor over SAP 2012 Table 6d's range (heavy to no overshading).
SA_SPECS: list[SASpec] = [
    SASpec("carbon_intensity_electric_grid_kgCO2eq_kWh", "global", 0, 1, "grid carbon intensity", "kgCO2eq/kWh"),
    SASpec("gwp_refrigerant_kgCO2eq_kg", "global", 0, 20000, "refrigerant GWP", "kgCO2eq/kg"),
    SASpec("carbon_intensity_production_kgCO2eq_kg", "global", 1, 10, "production carbon intensity", "kgCO2eq/kg"),
    # range must bracket the 0.3 kgCO2eq/kg reference: the elasticity is read at the sweep row
    # closest to the reference, and the first row of a sweep is always NaN (pct_change)
    SASpec("carbon_intensity_EoL_kgCO2eq_kg", "global", 0, 3, "end-of-life carbon intensity", "kgCO2eq/kg"),
    SASpec("people_density_office", "global", 0.04, 0.2, "office people density", "people/m2"),
    SASpec(LIGHTING_SWEEP_PARAMETER, "global", 0.5, 25, "lighting internal heat gain", "W/m2"),
    SASpec("T_thresh_C", "global", 15, 30, "cooling threshold temperature", "degC", per_unit="% per K"),
    # brackets the 1.0 reference; 0 = no UHI, 3 = triple every building's ceiling
    SASpec("uhi_scale", "global", 0, 3, "UHI scale factor", "x reference"),
    # a percentile is a bounded rank, not a ratio scale: the 0th percentile is not "no cap"
    SASpec(
        PEAK_COOLING_CAP_PARAMETER,
        "global",
        80,
        99,
        "peak-cooling percentile cap",
        "percentile",
        per_unit="% per percentile point",
    ),
    SASpec("delta_T_summer_C", "global", -2, 8, "summer temperature shift", "degC", per_unit="% per K"),
    SASpec("solar_shading_factor", "global", 0.5, 1.0, "solar shading factor", "-"),
    # start and end are multipliers on the reference; the runners index the results, and so the plots, in the
    # unit given here: the technology mean times the multiplier, and the measured total market penetration.
    SASpec("SEER", "cooling_tech", 0.5, 3, "SEER", "-"),
    SASpec("refrigerant_leakage_rate_relative", "cooling_tech", 0.05, 2, "refrigerant leakage rate", "share/yr"),
    SASpec("material_density_kg_kW", "cooling_tech", 0.2, 4, "material intensity", "kg/kW"),
    SASpec("average_lifetime_yr", "cooling_tech", 0.2, 4, "equipment lifetime", "yr"),
    SASpec("market_penetration", "market_penetration", 0, 5.86, "total market penetration", "%"),
]


def reference_values_for(
    spec: SASpec,
    global_param_dict: dict[str, dict],
    cooling_tech_param_dict: dict[str, list[dict]] | None = None,
    building_type_param_dict: dict[str, list[dict]] | None = None,
    building_type_prevalence: pd.Series | None = None,
) -> dict[str, float]:
    """The per-scenario reference value of the swept variable, in the runner's index units.

    The reference must match the axis the runner indexes on, so ``post_process_SA_results``
    normalises at the right point:
    - global: the scenario's own parameter value;
    - cooling_tech: the mean of the variable across cooling technologies (the runner indexes on
      ``mean * multiplier``, so the reference is the mean, i.e. the multiplier-1 point);
    - market_penetration: the weighted total market-penetration rate in percent (the runner
      re-indexes its results to the measured total MPR * 100).
    """
    if spec.kind == "global":
        return {s: global_param_dict[s][spec.variable_name] for s in global_param_dict}
    if spec.kind == "cooling_tech":
        if cooling_tech_param_dict is None:
            msg = "cooling_tech_param_dict is required for cooling_tech specs"
            raise ValueError(msg)
        return {s: pd.DataFrame(cooling_tech_param_dict[s])[spec.variable_name].mean() for s in global_param_dict}
    # market_penetration
    if building_type_param_dict is None or building_type_prevalence is None:
        msg = "building_type_param_dict and building_type_prevalence are required for market_penetration specs"
        raise ValueError(msg)
    refs = {}
    for s in global_param_dict:
        df = pd.DataFrame(building_type_param_dict[s]).set_index("building_type")
        share_cols = [c for c in df.columns if c.startswith("cooling_technology_share")]
        total_mpr = df[share_cols].sum(axis=1)
        refs[s] = float(total_mpr.mul(building_type_prevalence).sum() * 100)
    return refs


def build_static_parameters(
    buildings: pd.DataFrame,
    raw_weather_data: pd.DataFrame,
    params: dict,
    presence: str,
    *,
    workers: int | None = None,
) -> dict:
    """Assemble the static_parameters dict the cdm.sensitivity_analysis runners expect."""
    return {
        "buildings": buildings,
        "raw_weather_data": raw_weather_data,
        "global_parameters": params["global"],
        "building_type_parameters": params["building_type"],
        "energy_class_parameters": params["energy_class"],
        "cooling_technology_parameters": params["cooling_technology"],
        "presence_load_factors_path": presence,
        "workers": workers,
    }


def _run_sa(
    spec: SASpec,
    static_parameters: dict,
    steps: int,
    building_type_prevalence: pd.Series,
    *,
    baseline_demand: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Dispatch one SA to the runner matching its kind."""
    if spec.kind == "global":
        return run_SA_for_variable_in_global_parameters(
            variable_name=spec.variable_name,
            variable_start=spec.start,
            variable_end=spec.end,
            global_parameters=static_parameters["global_parameters"],
            static_parameters=static_parameters,
            calculation_steps=steps,
            baseline_demand=baseline_demand,
        )
    if spec.kind == "cooling_tech":
        return run_SA_for_variable_in_cooling_technology_parameters(
            variable_name=spec.variable_name,
            multiplier_start=spec.start,
            multiplier_end=spec.end,
            cooling_technology_parameters=static_parameters["cooling_technology_parameters"],
            static_parameters=static_parameters,
            calculation_steps=steps,
            baseline_demand=baseline_demand,
        )
    # market_penetration
    return run_SA_for_total_market_penetration(
        multiplier_start=spec.start,
        multiplier_end=spec.end,
        building_type_parameters=static_parameters["building_type_parameters"],
        building_type_prevalence=building_type_prevalence,
        static_parameters=static_parameters,
        calculation_steps=steps,
        baseline_demand=baseline_demand,
    )


def summary_row(spec: SASpec, sa_results: pd.DataFrame, refs: dict[str, float]) -> dict[str, str | float]:
    """Plot one SA and return its summary row: the sensitivity of each impact at the SQ reference.

    ``measure`` is "elasticity" (dimensionless) or the spec's per-unit label, e.g. "% per K".
    """
    sensitivity = post_process_SA_results(
        SA_results=sa_results,
        reference_values=refs,
        variable_name_print=spec.print_name,
        variable_unit_print=spec.unit,
        per_unit=spec.per_unit,
    )
    row: dict[str, str | float] = {"variable": spec.variable_name, "measure": spec.per_unit or "elasticity"}
    row.update({f"sensitivity_{label}": float(value) for label, value in sensitivity.items()})
    return row


def main() -> None:
    """Run every SA in SA_SPECS, save a figure per SA, and write the sensitivity summary table."""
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
    # The plot helpers in figures_sensitivity save to the module-level SA_IMAGE_DIR (three figures
    # per SA). Point it at our declared output dir instead of the module default (data/output/images/SA).
    figures_sensitivity.SA_IMAGE_DIR = str(image_dir)

    baseline_demand = cooling_demand_from_static_parameters(
        static_parameters,
        params["global"],
        params["building_type"],
    )
    rows = []
    for spec in SA_SPECS:
        sa_results = _run_sa(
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
        rows.append(summary_row(spec, sa_results, refs))

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output, index=False)


if __name__ == "__main__":
    main()
