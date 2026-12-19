"""Functions used in the sensitivity analysis of the cooling demand model.

@author: Simon van Lierde
"""

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from tqdm import tqdm

from cdm.model import prepare_cooling_demand, run_cooling_demand_stage, run_impact_stage
from cdm.parameters import calculate_building_population
from cdm.thermodynamic import (
    FLOW_DTYPE,
    calc_cooling_demand_metrics_for_df,
    iter_cooling_demand_by_cap,
    iter_sweep_demand,
)
from cdm.time_series import add_seasonal_temperature_boosts

if TYPE_CHECKING:
    from collections.abc import Iterator

# Global parameters that only the impact stage reads (in calculate_environmental_parameters_for_cooling_technologies).
# A sweep over one of them computes the cooling demand once; a test checks the demand stage ignores them.
IMPACT_ONLY_GLOBAL_PARAMETERS = frozenset(
    {
        "carbon_intensity_electric_grid_kgCO2eq_kWh",
        "gwp_refrigerant_kgCO2eq_kg",
        "carbon_intensity_production_kgCO2eq_kg",
        "carbon_intensity_EoL_kgCO2eq_kg",
    },
)
PEAK_COOLING_CAP_PARAMETER = "peak_cooling_percentile_cap"
LIGHTING_SWEEP_PARAMETER = "int_heat_gain_light_W_m2"
# Global parameters that leave building parameters and every time series but the air temperature
# difference unchanged, so a sweep prepares them once and runs only the heat balance per point.
HEAT_BALANCE_SWEEP_PARAMETERS = frozenset({"T_thresh_C", "uhi_scale", "delta_T_summer_C", LIGHTING_SWEEP_PARAMETER})
# Read only by calculate_building_population, and only for office buildings.
OFFICE_DENSITY_PARAMETER = "people_density_office"


def _record_impact_intensities(
    results: pd.DataFrame,
    index_value: float,
    impact_summary: dict[str, dict[str, float]],
) -> None:
    """Write the five per-floor-area impact intensities from an impact summary into one results row."""
    for label, value in _impact_intensities(impact_summary).items():
        results.loc[index_value, label] = value


def _impact_intensities(impact_summary: dict[str, dict[str, float]]) -> dict[str, float]:
    intensities = impact_summary["impacts_per_floor_area"]
    return {
        "Cooling energy demand (kWh/m2)": intensities["E_cooling_capped_at_percentile_kWh_m2"],
        "Peak cooling power demand (W/m2)": intensities["P_cooling_peak_percentile_W_m2"],
        "Electricity use (kWh/m2)": intensities["electricity_use_intensity_kWh_m2"],
        "GHG emissions (kg CO2eq/m2)": intensities["GHG_emissions_intensity_kgCO2eq_m2"],
        "Material demand (kg/m2)": intensities["material_use_intensity_kg_m2"],
    }


def cooling_demand_from_static_parameters(
    static_parameters: dict,
    global_parameters: dict[str, float],
    building_type_parameters: list[dict[str, float]],
) -> pd.DataFrame:
    """Runs the cooling demand stage once, for the SA drivers whose swept variable leaves it invariant."""
    return run_cooling_demand_stage(
        static_parameters["buildings"].copy(deep=False),
        static_parameters["raw_weather_data"],
        global_parameters,
        building_type_parameters,
        static_parameters["energy_class_parameters"],
        static_parameters["presence_load_factors_path"],
        workers=static_parameters.get("workers"),
    )


def _prepare_static_cooling_demand(
    static_parameters: dict,
    global_parameters: dict[str, float],
) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    return prepare_cooling_demand(
        static_parameters["buildings"].copy(deep=False),
        static_parameters["raw_weather_data"],
        global_parameters,
        static_parameters["building_type_parameters"],
        static_parameters["energy_class_parameters"],
        static_parameters["presence_load_factors_path"],
    )


def _sweep_demand_frame(buildings: pd.DataFrame, metrics: pd.DataFrame) -> pd.DataFrame:
    demand = buildings.copy(deep=False)
    demand[metrics.columns] = metrics
    return demand.loc[:, ~demand.columns.duplicated()]


def _run_percentile_sweep(
    values: np.ndarray,
    global_parameters: dict[str, float],
    static_parameters: dict,
) -> pd.DataFrame:
    if not values.size:
        return pd.DataFrame(index=values)
    buildings, time_series = _prepare_static_cooling_demand(static_parameters, global_parameters)
    caps = tuple(dict.fromkeys(map(int, values)))
    rows = {}
    for cap, metrics in tqdm(
        iter_cooling_demand_by_cap(buildings, time_series, global_parameters, caps, static_parameters.get("workers")),
        total=len(caps),
    ):
        rows[cap] = global_sensitivity_step(
            PEAK_COOLING_CAP_PARAMETER,
            cap,
            global_parameters,
            static_parameters,
            _sweep_demand_frame(buildings, metrics),
        )
    return pd.DataFrame([rows[int(value)] for value in values], index=values)


def _temperature_delta(parameters: dict[str, float], time_series: dict[str, np.ndarray]) -> np.ndarray:
    """Rebuild ``T_outdoor_minus_indoor_C`` for a point the way ``create_time_series`` builds it."""
    seasonal_boost = add_seasonal_temperature_boosts(
        pd.DataFrame({"date": time_series["date"]}),
        parameters["delta_T_winter_C"],
        parameters["delta_T_spring_C"],
        parameters["delta_T_summer_C"],
        parameters["delta_T_autumn_C"],
    )["delta_T_season_C"]
    temperature = time_series["T_outdoor_raw_C"] + seasonal_boost.to_numpy()
    return (temperature - parameters["T_thresh_C"]).astype(FLOW_DTYPE)


def iter_heat_balance_sweep(
    points: list[dict[str, float]],
    static_parameters: dict,
) -> Iterator[pd.DataFrame]:
    """Yield the demand frame per point of global parameters, in input order.

    Building parameters and time series are prepared once per group of points that agree on every
    parameter outside HEAT_BALANCE_SWEEP_PARAMETERS; within a group only the heat balance runs per point.
    """
    groups: list[tuple[dict, list[int]]] = []
    for index, point in enumerate(points):
        others = {key: value for key, value in point.items() if key not in HEAT_BALANCE_SWEEP_PARAMETERS}
        # A list scan, not a dict: parameter values include lists, which do not hash.
        group = next((members for key, members in groups if key == others), None)
        if group is None:
            groups.append((others, [index]))
        else:
            group.append(index)

    frames: dict[int, pd.DataFrame] = {}
    for _, members in groups:
        group_points = [points[index] for index in members]
        buildings, time_series = _prepare_static_cooling_demand(static_parameters, group_points[0])
        metrics_by_point = iter_sweep_demand(
            buildings,
            time_series,
            [(parameters, _temperature_delta(parameters, time_series)) for parameters in group_points],
            static_parameters.get("workers"),
        )
        for index, metrics in zip(members, metrics_by_point, strict=True):
            frames[index] = _sweep_demand_frame(buildings, metrics)
    for index in range(len(points)):
        yield frames[index]


def _run_heat_flow_sweep(
    variable: str,
    values: np.ndarray,
    global_parameters: dict[str, float],
    static_parameters: dict,
) -> pd.DataFrame:
    if not values.size:
        return pd.DataFrame(index=values)
    points = [{**global_parameters, variable: value} for value in values]
    demand_by_point = iter_heat_balance_sweep(points, static_parameters)
    return pd.DataFrame(
        [
            global_sensitivity_step(variable, value, global_parameters, static_parameters, demand)
            for value, demand in zip(values, tqdm(demand_by_point, total=len(values)), strict=True)
        ],
        index=values,
    )


def sweep_points(variable_name: str, start: float, end: float, steps: int) -> np.ndarray:
    """The values a global sweep runs at: evenly spaced, except whole, distinct percentile caps."""
    values = np.linspace(start, end, steps)
    if variable_name == PEAK_COOLING_CAP_PARAMETER:
        # The model takes whole percentiles; index each row by the cap it actually ran at.
        return np.unique(np.round(values))
    return values


def _run_office_density_sweep(
    values: np.ndarray,
    global_parameters: dict[str, float],
    static_parameters: dict,
) -> pd.DataFrame:
    if not values.size:
        return pd.DataFrame(index=values)
    buildings, time_series = _prepare_static_cooling_demand(static_parameters, global_parameters)
    offices = (buildings["end_use"] == "office").to_numpy()
    office_buildings = buildings[offices]
    # One demand pass over the other buildings plus a copy of the offices per point keeps the
    # chunk size bounded and gives every chunk thread work, instead of 21 small office passes.
    office_copies = [
        office_buildings.assign(
            population=calculate_building_population(
                office_buildings,
                {**global_parameters, OFFICE_DENSITY_PARAMETER: value},
            ),
        )
        for value in values
    ]
    stacked = pd.concat([buildings[~offices], *office_copies], ignore_index=True)
    demand = calc_cooling_demand_metrics_for_df(
        stacked,
        time_series,
        global_parameters,
        workers=static_parameters.get("workers"),
    )
    demand = demand.loc[:, ~demand.columns.duplicated()]

    n_others = int((~offices).sum())
    rows = np.empty(len(buildings), dtype=np.intp)
    rows[~offices] = np.arange(n_others)
    office_rows = np.arange(len(office_buildings))
    results = []
    for point, value in enumerate(tqdm(values)):
        # Restore stock order so the impact stage sums buildings in the same order as a full recompute.
        rows[offices] = n_others + point * len(office_buildings) + office_rows
        frame = demand.iloc[rows].set_axis(buildings.index)
        results.append(
            global_sensitivity_step(OFFICE_DENSITY_PARAMETER, value, global_parameters, static_parameters, frame),
        )
    return pd.DataFrame(results, index=values)


def run_SA_for_variable_in_global_parameters(
    variable_name: str,
    variable_start: float,
    variable_end: float,
    global_parameters: dict[str, float],
    static_parameters: dict,
    calculation_steps: int = 50,
    *,
    baseline_demand: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """run_SA_for_variable_in_global_parameters is a wrapper function that runs a sensitivity analysis on a variable in the global parameters.

    Args:
        variable_name (str): The name of the variable in the global parameters for which the sensitivity analysis is run.
        variable_start (float): The start of the value range for which the sensitivity analysis is run.
        variable_end (float): The end of the value range for which the sensitivity analysis is run.
        global_parameters (dict[str, float]): The dictionary containing the global parameters for the cooling demand model.
        static_parameters (dict): A dictionary containing the other parameters for the cooling demand model that will not be altered throughout the sensitivity analysis.
        calculation_steps (int, optional): The number of times the cooling demand model is run for different values of the variable. Defaults to 50.
        baseline_demand: Precomputed demand for the scenario, reused for impact-only variables.

    Returns:
        pd.DataFrame: The DataFrame containing the results of the sensitivity analysis.

    """
    # Define the variable range
    variable_range = sweep_points(variable_name, variable_start, variable_end, calculation_steps)
    if variable_name == PEAK_COOLING_CAP_PARAMETER:
        return _run_percentile_sweep(variable_range, global_parameters, static_parameters)
    if variable_name in HEAT_BALANCE_SWEEP_PARAMETERS:
        return _run_heat_flow_sweep(variable_name, variable_range, global_parameters, static_parameters)
    if variable_name == OFFICE_DENSITY_PARAMETER:
        return _run_office_density_sweep(variable_range, global_parameters, static_parameters)

    # Define the DataFrame to which the results should be added
    df_variable_results = pd.DataFrame(index=variable_range)

    # An impact-only variable leaves the cooling demand unchanged, so it is calculated once up front
    buildings_with_cooling_demand = None
    if variable_name in IMPACT_ONLY_GLOBAL_PARAMETERS:
        buildings_with_cooling_demand = baseline_demand
        if buildings_with_cooling_demand is None:
            buildings_with_cooling_demand = cooling_demand_from_static_parameters(
                static_parameters,
                global_parameters,
                static_parameters["building_type_parameters"],
            )

    # Loop over the variable range
    for variable in tqdm(variable_range):
        row = global_sensitivity_step(
            variable_name,
            variable,
            global_parameters,
            static_parameters,
            buildings_with_cooling_demand,
        )
        for label, value in row.items():
            df_variable_results.loc[variable, label] = value

    return df_variable_results


def global_sensitivity_step(
    variable_name: str,
    value: float,
    global_parameters: dict[str, float],
    static_parameters: dict,
    demand: pd.DataFrame | None = None,
) -> dict[str, float]:
    """Evaluate one global-parameter sweep point, optionally reusing invariant demand."""
    parameters = {**global_parameters, variable_name: value}
    building_type_parameters = static_parameters["building_type_parameters"]
    if demand is None:
        demand = cooling_demand_from_static_parameters(static_parameters, parameters, building_type_parameters)
    _, impacts = run_impact_stage(
        demand,
        parameters,
        building_type_parameters,
        static_parameters["cooling_technology_parameters"],
    )
    return _impact_intensities(impacts)


def run_SA_for_variable_in_cooling_technology_parameters(
    variable_name: str,
    multiplier_start: float,
    multiplier_end: float,
    cooling_technology_parameters: list[dict[str, float]],
    static_parameters: dict,
    calculation_steps: int = 50,
    *,
    baseline_demand: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """A wrapper function that runs a sensitivity analysis on a variable in the cooling technology parameters. It does this by multiplying all values of a variable within the cooling technology table with a range of multipliers.

    Args:
        variable_name (str): The name of the variable in the global parameters for which the sensitivity analysis is run.
        multiplier_start (float): The start of the range of multiplier for the variable for which the sensitivity analysis is run.
        multiplier_end (float): The end of the range of multiplier for the variable for which the sensitivity analysis is run.
        cooling_technology_parameters (dict[str, float]): The dictionary containing the cooling technology parameters for the cooling demand model.
        static_parameters (dict): A dictionary containing the other parameters for the cooling demand model that will not be altered throughout the sensitivity analysis.
        calculation_steps (int, optional): The number of times the cooling demand model is run for different values of the variable. Defaults to 50.
        baseline_demand: Precomputed demand for the scenario.

    Returns:
        pd.DataFrame: The DataFrame containing the results of the sensitivity analysis.

    """
    # Read the cooling technology parameters as DataFrame
    df_cooling_technology_parameters = pd.DataFrame(cooling_technology_parameters)

    # Define the multiplication range
    multiplication_range = np.linspace(multiplier_start, multiplier_end, calculation_steps)

    # Figure out the average value of the variable in the cooling technology parameters
    variable_average = df_cooling_technology_parameters[variable_name].mean()

    # Create a variable_range by multiplying the average value of the variable with the multiplication_range
    variable_average_range = variable_average * multiplication_range

    # Define the DataFrame to which the results should be added
    df_variable_results = pd.DataFrame(index=variable_average_range)

    # The cooling technology parameters do not enter the cooling demand, so it is calculated once up front
    if baseline_demand is None:
        baseline_demand = cooling_demand_from_static_parameters(
            static_parameters,
            static_parameters["global_parameters"],
            static_parameters["building_type_parameters"],
        )

    # Loop over the variable range
    for variable in tqdm(variable_average_range):
        # Determine the multiplier for the variable
        multiplier = variable / variable_average

        # Create a copy of the global_parameters in which the variable is changed to the current variable
        df_cooling_technology_parameters_with_multiplier = df_cooling_technology_parameters.copy()
        df_cooling_technology_parameters_with_multiplier[variable_name] *= multiplier

        # Recalculate only the environmental impacts with the current variable
        _, impact_summary = run_impact_stage(
            baseline_demand,
            static_parameters["global_parameters"],
            static_parameters["building_type_parameters"],
            df_cooling_technology_parameters_with_multiplier.to_dict(orient="records"),
        )

        # Add the results to the DataFrame
        _record_impact_intensities(df_variable_results, variable, impact_summary)

    return df_variable_results


def run_SA_for_cooling_technology_mix(
    cooling_tech_one: str,
    cooling_tech_two: str,
    building_type_parameters: list[dict[str, float]],
    static_parameters: dict,
    calculation_steps: int = 50,
    *,
    baseline_demand: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """A wrapper function that runs a sensitivity analysis on the cooling technology mix. It simulates a cooling technology mix in which the share of one cooling technology is increased, while the share of another cooling technology is decreased.

    Args:
        cooling_tech_one (str): The name of the first cooling technology. Can be one of "ASHP", "GSHP", "WSHP", "chiller", "AC_split", or "AC_mobile".
        cooling_tech_two (str): The name of the second cooling technology. Can be one of "ASHP", "GSHP", "WSHP", "chiller", "AC_split", or "AC_mobile".
        building_type_parameters (list[dict[str, float]]): The dictionary containing the building type parameters for the cooling demand model.
        static_parameters (dict): A dictionary containing the other parameters for the cooling demand model that will not be altered throughout the sensitivity analysis.
        calculation_steps: Number of cooling technology mix shares to evaluate.
        baseline_demand: Precomputed demand for the scenario.

    Returns:
        pd.DataFrame: The DataFrame containing the results of the sensitivity analysis.

    """
    # Define the variable range
    mix_range = np.linspace(0, 100, calculation_steps)

    # Define the DataFrame to which the results should be added
    df_variable_results = pd.DataFrame(index=mix_range)

    # Read the building type parameters as DataFrame
    df_building_type_parameters = pd.DataFrame(building_type_parameters)

    # Set all cooling technology shares to zero
    df_building_type_parameters = df_building_type_parameters.assign(
        **{col: 0 for col in df_building_type_parameters.columns if col.startswith("cooling_technology_share")},
    )

    # The cooling technology mix does not enter the cooling demand, so it is calculated once up front
    if baseline_demand is None:
        baseline_demand = cooling_demand_from_static_parameters(
            static_parameters,
            static_parameters["global_parameters"],
            df_building_type_parameters.to_dict(orient="records"),
        )

    # Loop over the variable range
    for mix_share in tqdm(mix_range):
        # Create a copy of the building_type_parameters in which the variable is changed to the current variable
        df_building_type_parameters_with_mix_share = df_building_type_parameters.copy()

        # Assign the mix shares to the cooling technology shares
        df_building_type_parameters_with_mix_share["cooling_technology_share_" + cooling_tech_one] = mix_share / 100
        df_building_type_parameters_with_mix_share["cooling_technology_share_" + cooling_tech_two] = (
            100 - mix_share
        ) / 100

        # Recalculate only the environmental impacts with the current mix
        _, impact_summary = run_impact_stage(
            baseline_demand,
            static_parameters["global_parameters"],
            df_building_type_parameters_with_mix_share.to_dict(orient="records"),
            static_parameters["cooling_technology_parameters"],
        )

        # Add the results to the DataFrame
        _record_impact_intensities(df_variable_results, mix_share, impact_summary)

    return df_variable_results


def run_SA_for_total_market_penetration(
    multiplier_start: float,
    multiplier_end: float,
    building_type_parameters: dict[str, float],
    building_type_prevalence: pd.Series,
    static_parameters: dict,
    calculation_steps: int = 50,
    *,
    baseline_demand: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """A wrapper function that runs a sensitivity analysis on the total market penetration rate.

    Args:
        multiplier_start (float): The start of the range of multiplier for the total market penetration rate.
        multiplier_end (float): The end of the range of multiplier for the total market penetration rate.
        building_type_parameters (dict[str, float]): The dictionary containing the building type parameters for the cooling demand model.
        building_type_prevalence (pd.Series): The prevalence of the building types in the building stock, normalized to sum to 1.
        static_parameters (dict): A dictionary containing the other parameters for the cooling demand model that will not be altered throughout the sensitivity analysis.
        calculation_steps (int, optional): The number of times the cooling demand model is run for different values of the for the total market penetration rate. Defaults to 50.
        baseline_demand: Precomputed demand for the scenario.

    Returns:
        pd.DataFrame: The DataFrame containing the results of the sensitivity analysis.

    """
    # Read the cooling technology parameters as DataFrame
    df_building_type_parameters = pd.DataFrame(building_type_parameters)
    df_building_type_parameters = df_building_type_parameters.set_index("building_type")

    # Define the multiplication range
    multiplication_range = np.linspace(multiplier_start, multiplier_end, calculation_steps)

    # Define the DataFrame to which the results should be added
    df_results = pd.DataFrame(index=multiplication_range)

    # The market penetration rate only scales the cooling technology shares, which do not enter the
    # cooling demand, so it is calculated once up front
    if baseline_demand is None:
        baseline_demand = cooling_demand_from_static_parameters(
            static_parameters,
            static_parameters["global_parameters"],
            df_building_type_parameters.to_dict(orient="records"),
        )

    # Loop over the variable range
    for multiplier in tqdm(multiplication_range):
        # Create a copy of the global_parameters in which the variable is changed to the current variable
        df_building_type_parameters_with_multiplier = df_building_type_parameters.copy()

        # Multiply each column that start with the name "cooling_technology_share" with the multiplier
        for col in df_building_type_parameters_with_multiplier.columns:
            if col.startswith("cooling_technology_share"):
                df_building_type_parameters_with_multiplier[col] *= multiplier

        # Calculate the weighted total market penetration rate
        df_building_type_parameters_with_multiplier["total_market_penetration_rate"] = (
            df_building_type_parameters_with_multiplier[
                [
                    col
                    for col in df_building_type_parameters_with_multiplier.columns
                    if col.startswith("cooling_technology_share")
                ]
            ].sum(axis=1)
        )

        # Figure out the weighted average value of the total market penetration
        total_market_penetration_with_multiplier = (
            df_building_type_parameters_with_multiplier["total_market_penetration_rate"]
            .mul(building_type_prevalence)
            .sum()
        )

        # Recalculate only the environmental impacts with the current market penetration rate
        _, impact_summary = run_impact_stage(
            baseline_demand,
            static_parameters["global_parameters"],
            df_building_type_parameters_with_multiplier.to_dict(orient="records"),
            static_parameters["cooling_technology_parameters"],
        )

        # Add the results to the DataFrame
        df_results.loc[multiplier, "Total MPR"] = total_market_penetration_with_multiplier
        _record_impact_intensities(df_results, multiplier, impact_summary)

    # Set the index of the results DataFrame to the measured total market penetration, in percent
    df_results = df_results.set_index(df_results["Total MPR"] * 100)
    return df_results.drop(columns="Total MPR")


def normalize_SA_results(
    SA_results: pd.DataFrame,
    ref_value_in_SA_results: float,
) -> pd.DataFrame:
    """Normalize the results of a sensitivity analysis to the value of the independent variable used in the reference scenario.

    Args:
        SA_results (pd.DataFrame): The DataFrame containing the results of the sensitivity analysis.
        ref_value_in_SA_results (float): The value of the independent variable in the sensitivity analysis, closest to the one used in the reference scenario.

    Returns:
        pd.DataFrame: The DataFrame containing the normalized results of the sensitivity analysis.
    """
    # The index holds computed floats (a linspace of the independent variable), so an exact .loc
    # match on the reference value is fragile. Snap to the nearest available index value, which is
    # what "closest to the reference" already means.
    nearest_reference = SA_results.index[np.abs(SA_results.index.to_numpy() - ref_value_in_SA_results).argmin()]
    SA_results_normalized = SA_results / SA_results.loc[nearest_reference]

    # Rename all the columns in SA_results_normalized to remove impact units from the labels
    SA_results_normalized.columns = [col.split("(")[0].strip() for col in SA_results_normalized.columns]

    return SA_results_normalized


def calculate_elasticity_for_SA_results(SA_results: pd.DataFrame) -> pd.DataFrame:
    """Calculate the elasticity of the cooling demand and environmental impacts with respect to the independent variable.

    Args:
        SA_results (pd.DataFrame): The DataFrame containing the results of the sensitivity analysis.

    Returns:
        pd.DataFrame: The DataFrame containing the elasticity of the cooling demand and environmental impacts with respect to the independent variable.
            Rows where the index's percent change is not finite (row 0, and the row after an index value of 0) are NaN,
            so a mean over the sweep skips them instead of counting a spurious 0.
    """
    # Determine the elasticity between the independent variable and the cooling demand and environmental impacts
    index_change = SA_results.index.to_series().pct_change().to_numpy()
    SA_results_elasticity = SA_results.pct_change() / index_change[:, np.newaxis]
    SA_results_elasticity.loc[~np.isfinite(index_change)] = np.nan

    # Rename all the columns in SA_results_elasticity to remove impact units from the labels
    SA_results_elasticity.columns = [col.split("(")[0].strip() for col in SA_results_elasticity.columns]

    return SA_results_elasticity


@dataclass(frozen=True)
class SASpec:
    """One sensitivity analysis: which variable, which runner, and the swept range."""

    variable_name: str
    kind: str  # "global" | "cooling_tech" | "market_penetration"
    start: float
    end: float
    print_name: str = ""
    unit: str = ""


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
    SASpec("T_thresh_C", "global", 15, 30, "cooling threshold temperature", "degC"),
    # brackets the 1.0 reference; 0 = no UHI, 3 = triple every building's ceiling
    SASpec("uhi_scale", "global", 0, 3, "UHI scale factor", "x reference"),
    SASpec(PEAK_COOLING_CAP_PARAMETER, "global", 80, 99, "peak-cooling percentile cap", "percentile"),
    SASpec("delta_T_summer_C", "global", -2, 8, "summer temperature shift", "degC"),
    SASpec("solar_shading_factor", "global", 0.5, 1.0, "solar shading factor", "-"),
    SASpec("SEER", "cooling_tech", 0.5, 3, "SEER", "x reference"),
    SASpec("refrigerant_leakage_rate_relative", "cooling_tech", 0.05, 2, "refrigerant leakage rate", "x reference"),
    SASpec("material_density_kg_kW", "cooling_tech", 0.2, 4, "material intensity", "x reference"),
    SASpec("average_lifetime_yr", "cooling_tech", 0.2, 4, "equipment lifetime", "x reference"),
    SASpec("market_penetration", "market_penetration", 0, 5.86, "total market penetration", "x reference"),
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


def run_sa(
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
