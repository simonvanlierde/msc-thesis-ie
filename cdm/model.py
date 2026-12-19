"""The cooling demand model as one chain: parameters, time series, hourly cooling demand, impacts.

The production stages (``scripts/run_cdm_stage.py``), the sensitivity analysis and the tests all run the
model through these functions, so a change to the chain reaches every caller at once.

The chain splits in two halves. ``run_cooling_demand_stage`` is the expensive one and does not depend on
the cooling technology mix or on any cooling technology parameter; ``run_impact_stage`` is the cheap one
that does. A sensitivity analysis over the cheap half runs the expensive half once.
"""

from typing import TYPE_CHECKING

from cdm.environmental import (
    calculate_environmental_impacts_from_cooling_demand,
    calculate_environmental_parameters_for_cooling_technologies,
)
from cdm.hourly import cooling_metrics_with_city_demand
from cdm.parameters import (
    add_cooling_technology_data_to_buildings,
    add_parameters_to_buildings,
    assign_parameters_by_class,
)
from cdm.thermodynamic import calc_cooling_demand_metrics_for_df
from cdm.time_series import create_time_series

if TYPE_CHECKING:
    import numpy as np
    import pandas as pd


def prepare_cooling_demand(
    buildings: pd.DataFrame,
    raw_weather_data: pd.DataFrame,
    global_parameters: dict[str, float],
    building_type_parameters: list[dict[str, float]],
    energy_class_parameters: list[dict[str, float]],
    presence_load_factors_path: str,
) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Add the building parameters and build the hourly time series the heat balance takes.

    Returns:
        tuple[pd.DataFrame, dict[str, np.ndarray]]: The buildings with their parameters, and the time series.
    """
    buildings = add_parameters_to_buildings(
        buildings,
        global_parameters,
        building_type_parameters,
        energy_class_parameters,
    )
    time_series = create_time_series(
        global_parameters,
        raw_weather_data,
        presence_load_factors_path,
    )
    return buildings, time_series


def run_cooling_demand_stage(
    buildings: pd.DataFrame,
    raw_weather_data: pd.DataFrame,
    global_parameters: dict[str, float],
    building_type_parameters: list[dict[str, float]],
    energy_class_parameters: list[dict[str, float]],
    presence_load_factors_path: str,
    *,
    workers: int | None = None,
) -> pd.DataFrame:
    """Runs the expensive half of the model: building parameters, time series and hourly cooling demand.

    The cooling demand depends on the building geometry, the energy class parameters, the non-cooling-technology
    building type parameters, and the global parameters -- but not on the cooling technology mix or on any
    cooling technology parameter. A sensitivity analysis that varies only those can therefore run this stage
    once and feed the result to ``run_impact_stage`` on every step.

    Args:
        buildings (pd.DataFrame): The DataFrame containing the buildings for which the cooling demand is calculated.
        raw_weather_data (pd.DataFrame): The DataFrame containing the raw weather data.
        global_parameters (dict[str, float]): The dictionary containing the global parameters for the cooling demand model.
        building_type_parameters (list[dict[str, float]]): The list containing the building type parameter dictionaries for the cooling demand model.
        energy_class_parameters (list[dict[str, float]]): The list containing the energy class parameter dictionaries for the cooling demand model.
        presence_load_factors_path (str): The path to the csv file containing the presence load factors.
        workers: Threads computing building chunks. None uses the model default.

    Returns:
        pd.DataFrame: The buildings with their parameters and hourly cooling demand metrics added.
    """
    buildings, time_series = prepare_cooling_demand(
        buildings,
        raw_weather_data,
        global_parameters,
        building_type_parameters,
        energy_class_parameters,
        presence_load_factors_path,
    )
    buildings = calc_cooling_demand_metrics_for_df(buildings, time_series, global_parameters, workers=workers)
    return buildings.loc[:, ~buildings.columns.duplicated()]


def run_city_cooling_demand_stage(
    buildings: pd.DataFrame,
    raw_weather_data: pd.DataFrame,
    global_parameters: dict[str, float],
    building_type_parameters: list[dict[str, float]],
    energy_class_parameters: list[dict[str, float]],
    presence_load_factors_path: str,
    *,
    workers: int | None = None,
) -> tuple[pd.DataFrame, np.ndarray]:
    """``run_cooling_demand_stage`` that also returns the city's chronological hourly cooling demand (Wh).

    A separate function because summing the hourly demand adds a pass over every hourly demand array,
    which the sensitivity sweeps do not need.
    """
    buildings, time_series = prepare_cooling_demand(
        buildings,
        raw_weather_data,
        global_parameters,
        building_type_parameters,
        energy_class_parameters,
        presence_load_factors_path,
    )
    buildings, city_Wh = cooling_metrics_with_city_demand(buildings, time_series, global_parameters, workers=workers)
    return buildings.loc[:, ~buildings.columns.duplicated()], city_Wh


def run_impact_stage(
    buildings_with_cooling_demand: pd.DataFrame,
    global_parameters: dict[str, float],
    building_type_parameters: list[dict[str, float]],
    cooling_technology_parameters: list[dict[str, float]],
) -> tuple[pd.DataFrame, dict[str, dict[str, float]]]:
    """Runs the cheap half of the model: the cooling technology mix and the environmental impacts it drives.

    Args:
        buildings_with_cooling_demand (pd.DataFrame): The buildings as returned by ``run_cooling_demand_stage``.
        global_parameters (dict[str, float]): The dictionary containing the global parameters for the cooling demand model.
        building_type_parameters (list[dict[str, float]]): The list containing the building type parameter dictionaries, whose cooling technology shares are re-read here.
        cooling_technology_parameters (list[dict[str, float]]): The list containing the cooling technology parameter dictionaries for the cooling demand model.

    Returns:
        tuple[pd.DataFrame, dict[str, dict[str, float]]]: The buildings with the environmental impacts added, and a dictionary containing the summary of environmental impacts.
    """
    buildings = buildings_with_cooling_demand.copy()  # The caller reuses its cooling demand across SA steps

    # Re-read the cooling technology shares from the building type parameters, which an SA may have varied
    cooling_technology_shares = assign_parameters_by_class(
        buildings["building_type_int"],
        building_type_parameters,
        "building_type_int",
    ).filter(like="cooling_technology_share")
    buildings[cooling_technology_shares.columns] = cooling_technology_shares
    buildings["total_MPR"] = cooling_technology_shares.sum(axis=1)

    cooling_technologies = calculate_environmental_parameters_for_cooling_technologies(
        cooling_technology_parameters,
        global_parameters,
    )
    buildings = add_cooling_technology_data_to_buildings(buildings, cooling_technologies)
    return calculate_environmental_impacts_from_cooling_demand(buildings, global_parameters)


def run_model(
    buildings: pd.DataFrame,
    raw_weather_data: pd.DataFrame,
    global_parameters: dict[str, float],
    building_type_parameters: list[dict[str, float]],
    energy_class_parameters: list[dict[str, float]],
    cooling_technology_parameters: list[dict[str, float]],
    presence_load_factors_path: str,
) -> tuple[pd.DataFrame, dict[str, dict[str, float]]]:
    """Runs the whole model: ``run_cooling_demand_stage`` followed by ``run_impact_stage``.

    Args:
        buildings (pd.DataFrame): The DataFrame containing the buildings for which the cooling demand is calculated.
        raw_weather_data (pd.DataFrame): The DataFrame containing the raw weather data.
        global_parameters (dict[str, float]): The dictionary containing the global parameters for the cooling demand model.
        building_type_parameters (list[dict[str, float]]): The list containing the building type parameter dictionaries for the cooling demand model.
        energy_class_parameters (list[dict[str, float]]): The list containing the energy class parameter dictionaries for the cooling demand model.
        cooling_technology_parameters (list[dict[str, float]]): The list containing the cooling technology parameter dictionaries for the cooling demand model.
        presence_load_factors_path (str): The path to the csv file containing the presence load factors.

    Returns:
        tuple[pd.DataFrame, dict[str, dict[str, float]]]: The buildings with the cooling demand metrics and environmental impacts added, and a dictionary containing the summary of environmental impacts.
    """
    buildings_with_cooling_demand = run_cooling_demand_stage(
        buildings,
        raw_weather_data,
        global_parameters,
        building_type_parameters,
        energy_class_parameters,
        presence_load_factors_path,
    )
    return run_impact_stage(
        buildings_with_cooling_demand,
        global_parameters,
        building_type_parameters,
        cooling_technology_parameters,
    )
