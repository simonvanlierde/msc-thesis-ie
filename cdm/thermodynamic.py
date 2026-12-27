"""Thermodynamic calculation functions used in the cooling demand model.

The heat-flow functions are vectorised over buildings: each takes a DataFrame of
buildings and returns a ``(n_buildings, n_hours)`` array of hourly heat flows in Wh.
Buildings are processed in chunks so those intermediates stay bounded in memory.

@author: Simon van Lierde
"""

from __future__ import annotations

# Import packages
import math
import os
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from cdm.constants import HOURS_PER_YEAR
from cdm.directions import SOLAR_DIRECTIONS

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

# Buildings are processed in chunks of at most this many (building, hour) cells, so peak memory
# stays flat as the building stock grows. Each (n_buildings, n_hours) float32 intermediate costs
# 4 bytes per cell and roughly ten of them are live at once, so 4M cells is a few hundred MB.
# NOTE: a fixed budget, not a measured one; tune it if a machine's memory profile differs.
MAX_CHUNK_CELLS = 4_000_000

# Chunk threads when the caller does not say: 4 gave 2.6x on the full stock and 12 only 2.9x (memory
# bandwidth), and each extra thread holds another chunk's intermediates. Snakemake rules declare the same 4.
DEFAULT_CHUNK_WORKERS = 4

# The hourly (building, hour) blocks are held in float32: they dominate memory, and a Wh-scale
# quantity keeps ~7 significant digits, far more than the model's inputs justify. The dtype must
# be introduced where the arrays are *born* -- casting the finished flows costs more than the
# arithmetic it saves. Reductions along the hour axis still accumulate in float64 (see ACCUM_DTYPE),
# so summing 43,800 hours does not lose precision.
FLOW_DTYPE = np.float32
ACCUM_DTYPE = np.float64
_PERCENTILE_SCALE = 100

# Parameter derivation functions

# EN ISO 13370:2017 6.4.3 takes the surface resistances of ISO 6946 for a floor: downward heat flow inside.
R_SI_FLOOR_M2K_W = 0.17
R_SE_M2K_W = 0.04
# The period of the annual cycle in EN ISO 13370's periodic penetration depth, in s.
ANNUAL_PERIOD_S = 3.15e7


def ground_floor_coefficients(
    buildings: pd.DataFrame,
    global_parameters: dict[str, float],
    dtype: type = FLOW_DTYPE,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """EN ISO 13370:2017 slab-on-ground floor: U, the external periodic coefficient and its phase lag.

    - Characteristic dimension B' = A / (0.5·P) (6.7.1) and equivalent thickness
      d_t = w + λ·(R_si + R_f + R_se) (6.7.2), with R_f the floor's ``Rc_floor_m2K_W``.
    - U (7.1): 2λ/(πB' + d_t)·ln(πB'/d_t + 1) if d_t < B', else λ/(0.457·B' + d_t). It includes the ground.
    - External periodic coefficient H_pe = 0.37·P·λ·ln(δ/d_t + 1), with the periodic penetration depth
      δ = √(λ·3.15e7 s / (π·rho_c)), and the heat flow lagging the external air by
      β = 1.5 - 0.42·ln(δ/(d_t + 1)) months (Annex H, periodic coefficients and phase lags; the 2007
      edition's equations as given by Pernigotto et al., 2012, equations 8 and 9).

    A is the footprint ``floor_area_ground_m2`` and P its exposed perimeter ``perimeter_exposed_m``: the
    footprint's outline less the walls it shares with other pands (the stock prep).

    Args:
        buildings: The stock, with footprint area, exposed perimeter and floor resistance.
        global_parameters: Holds the ground's λ and rho_c and the wall thickness w.
        dtype: The dtype the building columns are read in; a NumPy float64 parameter promotes it.

    Returns:
        U in W/(m2·K), H_pe in W/K and β in months, one value per building.
    """
    # shortcut: every floor is slab-on-ground, though many Dutch homes stand over a crawl space
    # (ISO 13370 7.2); model it once the stock records it.
    # shortcut: no wall/floor junction term (P·Ψ_wf in H_g, ISO 13370 formula 1); no Ψ values per archetype.
    lam = global_parameters["ground_thermal_conductivity_W_mK"]
    area = buildings["floor_area_ground_m2"].to_numpy(dtype=dtype)
    # A pand enclosed on every side has no exposed perimeter: B' is then infinite and U and H_pe tend to 0.
    # The floor of 1 mm keeps the division finite and gives that limit.
    perimeter = np.maximum(buildings["perimeter_exposed_m"].to_numpy(dtype=dtype), dtype(1e-3))
    b_prime = area / (0.5 * perimeter)
    d_t = global_parameters["wall_thickness_m"] + lam * (
        R_SI_FLOOR_M2K_W + buildings["Rc_floor_m2K_W"].to_numpy(dtype=dtype) + R_SE_M2K_W
    )
    uninsulated = d_t < b_prime
    u = np.where(
        uninsulated,
        2 * lam / (np.pi * b_prime + d_t) * np.log(np.pi * b_prime / d_t + 1),
        lam / (0.457 * b_prime + d_t),
    )
    # A plain float keeps float32 inputs float32 (a NumPy float64 scalar would promote them); a NumPy
    # float64 parameter still promotes through lam.
    delta = (lam * ANNUAL_PERIOD_S / (math.pi * global_parameters["ground_heat_capacity_J_m3K"])) ** 0.5
    h_pe = 0.37 * perimeter * lam * np.log(delta / d_t + 1)
    lag_months = 1.5 - 0.42 * np.log(delta / (d_t + 1))
    return u, h_pe, lag_months


def _ground_floor_heat_W(
    buildings: pd.DataFrame,
    global_parameters: dict[str, float],
    dtype: type = FLOW_DTYPE,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The floor's heat gain coefficients: steady A·U (W/K), and H_pe·cos β, H_pe·sin β (W/K).

    The gain is A·U·(T_sub_C - T_indoor_annual_mean_C) + H_pe·θ̂_e·cos(ω(d - d_max) - β), the monthly ground
    heat flow of EN ISO 13370 (formula 1, Annex C) taken hour by hour:

    - The steady part H_g·(θ̄_e - θ̄_i), with ``T_sub_C`` as θ̄_e, the annual mean external temperature, and
      ``T_indoor_annual_mean_C`` as θ̄_i, the annual mean indoor temperature. It is the ground's yearly
      average exchange, not the hour's: the cooling threshold ``T_thresh_C`` that the air terms use is the
      indoor temperature of the cooling hours only.
    - The external periodic part, largest β after the warmest day of the air.
    - No internal periodic part (H_pi·θ̂_i): the model has no annual indoor temperature cycle.

    cos(x - β) = cos x·cos β + sin x·sin β splits the per-building lag over the two hourly rows
    ``T_outdoor_annual_cos_C`` and ``T_outdoor_annual_sin_C``.
    """
    u, h_pe, lag_months = ground_floor_coefficients(buildings, global_parameters, dtype)
    lag = 2 * np.pi * lag_months / 12
    area = buildings["floor_area_ground_m2"].to_numpy(dtype=dtype)
    return area * u, h_pe * np.cos(lag), h_pe * np.sin(lag)


def R_to_U(Rc: float | np.ndarray, alfa_i: float = 7.5, alfa_o: float = 27.5) -> float | np.ndarray:
    """R_to_U converts the thermal resistance of a building element to the transmittance of that element (U).

    Args:
        Rc (float | np.ndarray): Thermal resistance of the building element(s) in m2K/W
        alfa_i (float, optional): Combined heat transfer coefficient of convection and radiation on the inside in W/m2K. Defaults to 7.5.
        alfa_o (float, optional): Combined heat transfer coefficient of convection and radiation on the outside in W/m2K. Defaults to 27.5.

    Returns:
        float | np.ndarray: Transmittance of the building element(s) in W/m2K.
    """
    return 1 / (1 / alfa_i + Rc + 1 / alfa_o)  # Transmittance of the building element in W/m2K


# Thermal flow calculation functions


def calc_Q_transmission(
    buildings: pd.DataFrame,
    delta_T_air: np.ndarray,
    time_series: dict[str, np.ndarray],
    global_parameters: dict[str, float],
) -> np.ndarray:
    """calc_Q_transmission calculates the transmission heat flow Q of each building in Wh across a given time series.

    Args:
        buildings (pd.DataFrame): The buildings for which the transmission heat flows are calculated.
        delta_T_air (np.ndarray): The per-building, per-hour outdoor-minus-indoor air temperature
            difference (already including any UHI term), shape (n_buildings, n_hours), in °C.
        time_series (dict[str, np.ndarray]): Holds ``T_outdoor_annual_cos_C`` and ``T_outdoor_annual_sin_C``,
            the annual wave of the outdoor air (``cdm.time_series.annual_temperature_wave``).
        global_parameters (dict[str, float]): The dictionary containing the global parameters for the cooling demand model.

    Returns:
        np.ndarray: The total transmission heat flow in Wh, of shape (n_buildings, n_hours).
    """
    # Load building data
    window_area = buildings["window_area_total_m2"].to_numpy(dtype=FLOW_DTYPE)  # The window area of the buildings in m2
    wall_area = buildings["wall_area_total_m2"].to_numpy(dtype=FLOW_DTYPE)  # The wall area of the buildings in m2
    floor_area = buildings["floor_area_ground_m2"].to_numpy(dtype=FLOW_DTYPE)  # The floor area of the buildings in m2
    Rc_wall = buildings["Rc_wall_m2K_W"].to_numpy(dtype=FLOW_DTYPE)  # The thermal resistance of the walls in m2K/W
    Rc_roof = buildings["Rc_roof_m2K_W"].to_numpy(dtype=FLOW_DTYPE)  # The thermal resistance of the roof in m2K/W
    U_window = buildings["U_window_W_m2K"].to_numpy(
        dtype=FLOW_DTYPE,
    )  # The thermal transmittance of the windows in W/m2K

    # The roof area is assumed to be equal to the ground floor area
    roof_area = floor_area

    # Load global parameters
    T_sub_C = global_parameters["T_sub_C"]  # Annual mean external temperature θ̄_e of EN ISO 13370, in °C
    T_indoor_mean_C = global_parameters["T_indoor_annual_mean_C"]  # Annual mean indoor temperature θ̄_i, in °C
    alfa_i = global_parameters[
        "alfa_i"
    ]  # Combined heat transfer coefficient of convection and radiation on the inside in W/m2K
    alfa_o = global_parameters[
        "alfa_o"
    ]  # Combined heat transfer coefficient of convection and radiation on the outside in W/m2K

    # Determine U values for the walls and roofs; the ground floor follows EN ISO 13370
    U_wall, U_roof = (R_to_U(Rc, alfa_i, alfa_o) for Rc in [Rc_wall, Rc_roof])

    # The window, wall and roof heat flows all scale with the air temperature difference, so their
    # transmittance-area products (W/K) can be multiplied elementwise with the (already per-building)
    # hourly temperature difference. The floor has a steady part and a lagged annual part (_ground_floor_heat_W).
    UA_air_W_K = U_window * window_area + U_wall * wall_area + U_roof * roof_area
    UA_floor_W_K, H_pe_cos_W_K, H_pe_sin_W_K = _ground_floor_heat_W(buildings, global_parameters)
    wave_cos = np.asarray(time_series["T_outdoor_annual_cos_C"], dtype=FLOW_DTYPE)[np.newaxis, :]
    wave_sin = np.asarray(time_series["T_outdoor_annual_sin_C"], dtype=FLOW_DTYPE)[np.newaxis, :]
    return (
        UA_air_W_K[:, np.newaxis] * delta_T_air
        + (UA_floor_W_K * (T_sub_C - T_indoor_mean_C))[:, np.newaxis]
        + H_pe_cos_W_K[:, np.newaxis] * wave_cos
        + H_pe_sin_W_K[:, np.newaxis] * wave_sin
    )


def calc_Q_infiltration(
    buildings: pd.DataFrame,
    delta_T_air: np.ndarray,
    global_parameters: dict[str, float],
) -> np.ndarray:
    """calc_Q_infiltration calculates the infiltration heat flows of each building in Wh across a given time series.

    Args:
        buildings (pd.DataFrame): The buildings for which the heat flows are calculated.
        delta_T_air (np.ndarray): The per-building, per-hour outdoor-minus-indoor air temperature
            difference (already including any UHI term), shape (n_buildings, n_hours), in °C.
        global_parameters (dict[str, float]): The dictionary containing the global parameters for the cooling demand model.

    Returns:
        np.ndarray: The infiltration heat flows in Wh, of shape (n_buildings, n_hours).
    """
    # Load building data
    building_volume = buildings["volume_m3"].to_numpy(dtype=FLOW_DTYPE)  # The volume of the buildings in m3
    infiltration_ACH = buildings["infiltration_ACH"].to_numpy(
        dtype=FLOW_DTYPE,
    )  # The air changes per hour by infiltration

    # Load global parameters
    air_density = global_parameters["air_density"]  # The density of air in kg/m3
    air_heat_capacity = global_parameters["air_heat_capacity"]  # The heat capacity of air in J/kgK

    # Determine the air mass flow rate due to infiltration in kg/s
    infiltration_mass_flow_rate = air_density * infiltration_ACH * building_volume / 3600

    # Calculate the heat flow due to infiltration in Wh
    return (infiltration_mass_flow_rate * air_heat_capacity)[:, np.newaxis] * delta_T_air


def calc_Q_ventilation(
    buildings: pd.DataFrame,
    delta_T_air: np.ndarray,
    time_series: dict[str, np.ndarray],
    global_parameters: dict[str, float],
) -> np.ndarray:
    """calc_Q_ventilation calculates the ventilation heat flows of each building in Wh across a given time series.

    Args:
        buildings (pd.DataFrame): The buildings for which the heat flows are calculated.
        delta_T_air (np.ndarray): The per-building, per-hour outdoor-minus-indoor air temperature
            difference (already including any UHI term), shape (n_buildings, n_hours), in °C.
        time_series (dict[str, np.ndarray]): The time series dictionary containing the presence load factors for the buildings.
        global_parameters (dict[str, float]): The dictionary containing the global parameters for the cooling demand model.

    Returns:
        np.ndarray: The ventilation heat flows in Wh, of shape (n_buildings, n_hours).
    """
    # Load building data
    end_use = buildings["end_use"].to_numpy()  # The building end use (residential, office, etc.)
    population = buildings["population"].to_numpy(dtype=FLOW_DTYPE)  # The population of the buildings
    ventilation_rate_pp = buildings["ventilation_rate_pp_m3_h"].to_numpy(
        dtype=FLOW_DTYPE,
    )  # Ventilation rate pp in m3/h

    # Load global parameters
    air_density = global_parameters["air_density"]  # The density of air in kg/m3
    air_heat_capacity = global_parameters["air_heat_capacity"]  # The heat capacity of air in J/kgK

    # The heat flow per building is a constant (its air mass flow rate at full occupancy, times the heat
    # capacity of air) multiplied by an hourly profile that depends only on the building's end use.
    ventilation_coefficient = air_density * ventilation_rate_pp * population * air_heat_capacity / 3600

    Q_ventilation = np.empty((len(buildings), delta_T_air.shape[-1]), dtype=FLOW_DTYPE)
    for use in np.unique(end_use):
        buildings_with_use = end_use == use
        hourly_profile = time_series[f"presence_people_{use}"] * delta_T_air[buildings_with_use]
        Q_ventilation[buildings_with_use] = ventilation_coefficient[buildings_with_use][:, np.newaxis] * hourly_profile

    return Q_ventilation


def calc_Q_solar_radiation(buildings: pd.DataFrame, time_series: dict[str, np.ndarray]) -> np.ndarray:
    """calc_Q_solar_radiation calculates the heat gains due to solar radiation of each building in Wh across a given time series.

    Args:
        buildings (pd.DataFrame): The buildings for which the heat gains are calculated.
        time_series (dict[str, np.ndarray]): The time series dictionary containing the weather data for the buildings.

    Returns:
        np.ndarray: The total solar radiation heat inflows in Wh, of shape (n_buildings, n_hours).
    """
    # Load building data: the window area per compass direction (N, NE, ...) in m2 and the solar
    # transmittance factor of the windows (ranging from 0 to 1)
    window_area_per_orientation = np.stack(buildings["window_area_per_orientation_m2"].to_numpy()).astype(FLOW_DTYPE)
    g_window = buildings["g_window"].to_numpy(dtype=FLOW_DTYPE)

    # Solar radiation stacked per direction (N, NE, ..., NW), aligned to the window-area orientations
    solar_radiation_per_direction = np.array(
        [time_series[f"P_sol_{d}_W_m2"] for d in SOLAR_DIRECTIONS],
        dtype=FLOW_DTYPE,
    )

    # Sum the solar heat inflow over the eight window orientations in Wh
    return (g_window[:, np.newaxis] * window_area_per_orientation) @ solar_radiation_per_direction


def calc_Q_internal_heat(
    buildings: pd.DataFrame,
    time_series: dict[str, np.ndarray],
    global_parameters: dict[str, float],
) -> np.ndarray:
    """calc_Q_internal_heat calculates the internal heat gains of each building in Wh across a given time series.

    Args:
        buildings (pd.DataFrame): The buildings for which the heat gains are calculated.
        time_series (dict[str, np.ndarray]): The time series dictionary containing the presence load factors data for the buildings.
        global_parameters (dict[str, float]): The dictionary containing the global parameters for the cooling demand model.

    Returns:
        np.ndarray: The total internal heat gains in Wh, of shape (n_buildings, n_hours).
    """
    # Load building data
    end_use = buildings["end_use"].to_numpy()  # The building end use (residential, office, etc.)
    population = buildings["population"].to_numpy(dtype=FLOW_DTYPE)  # The population of the buildings
    floor_area_total = buildings["floor_area_total_m2"].to_numpy(dtype=FLOW_DTYPE)  # The total floor area in m2
    int_heat_gain_appliances = buildings["int_heat_gain_appliances_W_m2"].to_numpy(
        dtype=FLOW_DTYPE,
    )  # Appliances in W/m2

    # Load global parameters
    int_heat_gain_pp_W = global_parameters["int_heat_gain_pp_W"]  # The internal heat gain per person in W
    int_heat_gain_light_W_m2 = global_parameters[
        "int_heat_gain_light_W_m2"
    ]  # The internal heat gain density of lighting in W/m2

    # The heat gains from people, lighting and appliances are each a per-building constant (W) times an
    # hourly presence profile that depends only on the building's end use, so per end use the whole block
    # of buildings is one (n_buildings, 3) @ (3, n_hours) matrix product.
    heat_gains_W = np.column_stack(
        [
            population * int_heat_gain_pp_W,
            int_heat_gain_light_W_m2 * floor_area_total,
            int_heat_gain_appliances * floor_area_total,
        ],
    )

    Q_internal_heat = np.empty((len(buildings), len(time_series["T_outdoor_minus_indoor_C"])), dtype=FLOW_DTYPE)
    for use in np.unique(end_use):
        buildings_with_use = end_use == use
        presence_profiles = np.array(
            [time_series[f"presence_{load}_{use}"] for load in ("people", "lighting", "appliances")],
        )
        Q_internal_heat[buildings_with_use] = heat_gains_W[buildings_with_use] @ presence_profiles

    return Q_internal_heat


def calc_cooling_demand_from_thermal_flows(
    Q_transmission: np.ndarray,
    Q_infiltration: np.ndarray,
    Q_ventilation: np.ndarray,
    Q_solar_radiation: np.ndarray,
    Q_internal_heat: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """calc_cooling_demand calculates a number of metrics related to the cooling demand.

    The heat flow arrays are hourly along their last axis; any leading axis (e.g. buildings) is preserved.

    Args:
        Q_transmission (np.ndarray): The time series of the transmission heat flows in Wh.
        Q_infiltration (np.ndarray): The time series of the infiltration heat flows in Wh.
        Q_ventilation (np.ndarray): The time series of the ventilation heat flows in Wh.
        Q_solar_radiation (np.ndarray): The time series of the solar radiation heat flows in Wh.
        Q_internal_heat (np.ndarray): The time series of the internal heat gains in Wh.

    Returns:
        Q_cooling (np.ndarray): The cooling demand per hour Q_cooling (Wh) across the time series for which heat flow data is available.
        E_cooling_avg_kWh (np.ndarray): The average total cooling energy demand (kWh) per year.
        P_cooling_peak_avg_kW (np.ndarray): The average peak cooling power demand (kW) per year.
    """
    # Calculate the net heat in- or outflow in Wh for each hour in the time series.
    # Accumulated in place: `a + b + c + d + e` would materialise a fresh (buildings, hours)
    # block per `+`. Left-to-right order is preserved, so the result is bitwise identical.
    Q_net = np.add(Q_transmission, Q_infiltration)
    np.add(Q_net, Q_ventilation, out=Q_net)
    np.add(Q_net, Q_solar_radiation, out=Q_net)
    np.add(Q_net, Q_internal_heat, out=Q_net)
    return _uncapped_demand_metrics(Q_net)


def _uncapped_demand_metrics(Q_net: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Clip an owned net heat buffer in place and reduce its uncapped annual metrics."""
    Q_cooling_demand_Wh = np.maximum(Q_net, 0, out=Q_net)

    # Split the hourly demand into full years (rows of HOURS_PER_YEAR hours)
    years = Q_cooling_demand_Wh.shape[-1] // HOURS_PER_YEAR
    Q_cooling_demand_years = Q_cooling_demand_Wh.reshape(*Q_cooling_demand_Wh.shape[:-1], years, HOURS_PER_YEAR)

    # Calculate the average total cooling energy demand in kWh per year. The hour-axis sum spans
    # 43,800 float32 terms, so it accumulates in float64 to keep the annual totals exact.
    E_cooling_avg_kWh = Q_cooling_demand_Wh.sum(axis=-1, dtype=ACCUM_DTYPE) / 1000 / years

    # Determine the peak cooling power demand in kW for each year, then average it across the years
    P_cooling_peak_avg_kW = Q_cooling_demand_years.max(axis=-1).mean(axis=-1, dtype=ACCUM_DTYPE) / 1000

    return Q_cooling_demand_Wh, E_cooling_avg_kWh, P_cooling_peak_avg_kW


def _percentile_rank(n_percentile: float) -> tuple[int, float]:
    """Return the lower hour index and interpolation fraction of NumPy's linear percentile within a year."""
    if not 0 <= n_percentile <= _PERCENTILE_SCALE:
        msg = f"Percentiles must be in the range [0, 100], got {n_percentile}."
        raise ValueError(msg)
    rank = (HOURS_PER_YEAR - 1) * (n_percentile / _PERCENTILE_SCALE)
    lower = int(rank)
    return lower, rank - lower


def _linear_percentile(years: np.ndarray, lower: int, fraction: float) -> np.ndarray:
    """Match NumPy's scalar linear percentile, including float32 rounding on each operation.

    ``years`` must hold each year's hours partitioned (or sorted) at ``lower``, ``lower + 1`` and the
    last hour, so a NaN anywhere in the year sits in the last hour and makes the percentile NaN.
    """
    left = years[..., lower]
    right = years[..., min(lower + 1, HOURS_PER_YEAR - 1)]
    delta = right - left
    remainder = 1 - fraction
    peak = left + delta * fraction if fraction < remainder else right - delta * remainder
    return np.where(np.isnan(years[..., -1]), np.nan, peak)


def _cap_years_in_place(years: np.ndarray, n_percentile: float) -> tuple[np.ndarray, np.ndarray]:
    """Return each year's peak percentile and its demand total capped at it, partitioning ``years`` in place.

    After the partition, the hours up to the lower rank keep their values and every later hour
    contributes the cap, so no capped (n_buildings, n_hours) copy is needed. The partition permutes
    the hours within each year; callers pass a block they no longer read in time order.
    """
    lower, fraction = _percentile_rank(n_percentile)
    years.partition(sorted({lower, min(lower + 1, HOURS_PER_YEAR - 1), HOURS_PER_YEAR - 1}), axis=-1)
    peak = _linear_percentile(years, lower, fraction)
    # The hour-axis sum accumulates in float64, where a float32 cap times at most 8,760 hours is exact.
    energy = years[..., : lower + 1].sum(axis=-1, dtype=ACCUM_DTYPE)
    energy += peak.astype(ACCUM_DTYPE) * (HOURS_PER_YEAR - lower - 1)
    return peak, energy


# Cooling demand profile calculation functions


def calc_cooling_demand_percentile(
    Q_cooling_demand_Wh: np.ndarray,
    n_percentile: float = 98,
    include_time_series: bool = False,
) -> tuple[np.ndarray | None, np.ndarray, np.ndarray | None, np.ndarray]:
    """calc_cooling_demand_percentile calculates cooling demand metrics for a given peak percentile of the cooling demand distribution for a full time series.

    The demand array is hourly along its last axis; any leading axis (e.g. buildings) is preserved.

    Args:
        Q_cooling_demand_Wh (np.ndarray): The hourly cooling demand time series (Wh), for any number of years.
        n_percentile (float, optional): The percentile that the peak cooling power demand (kW) should be capped at. Defaults to 98.
        include_time_series: (bool, optional): Whether to include the time series of the cooling demand metrics in the return values. Defaults to False.
            When False, the hours of each year in a contiguous ``Q_cooling_demand_Wh`` are reordered in place.

    Returns:
        Q_cooling_sorted_Wh (np.ndarray | None): The hourly cooling demand series (Wh), sorted by size within each year.
        P_cooling_peak_percentile_kW (np.ndarray): The percentile of the peak cooling power demand (kW), i.e. the peak percentile of the cooling power demand.
        Q_cooling_capped_at_percentile_Wh (np.ndarray | None): The hourly cooling energy demand series Q_cooling (Wh), capped at the peak percentile of the cooling power demand.
        E_cooling_capped_at_percentile_kWh (np.ndarray): The total cooling energy demand (kWh), when capped at the peak percentile of the cooling power demand.
    """
    # Split the hourly demand into full years (rows of HOURS_PER_YEAR hours)
    years = Q_cooling_demand_Wh.shape[-1] // HOURS_PER_YEAR
    Q_cooling_demand_years = Q_cooling_demand_Wh.reshape(*Q_cooling_demand_Wh.shape[:-1], years, HOURS_PER_YEAR)

    if include_time_series:
        P_cooling_peak_percentile_per_year_Wh = np.percentile(Q_cooling_demand_years, n_percentile, axis=-1)
        Q_cooling_capped_years = np.minimum(
            Q_cooling_demand_years,
            P_cooling_peak_percentile_per_year_Wh[..., np.newaxis],
        )
        # The 8760-term hour-axis sum accumulates in float64.
        E_cooling_capped_per_year_Wh = Q_cooling_capped_years.sum(axis=-1, dtype=ACCUM_DTYPE)
    else:
        P_cooling_peak_percentile_per_year_Wh, E_cooling_capped_per_year_Wh = _cap_years_in_place(
            Q_cooling_demand_years,
            n_percentile,
        )

    # Average each year's peak percentile (kW) and capped energy total (kWh) across the years.
    P_cooling_peak_percentile_kW = P_cooling_peak_percentile_per_year_Wh.mean(axis=-1, dtype=ACCUM_DTYPE) / 1000
    E_cooling_capped_at_percentile_kWh = E_cooling_capped_per_year_Wh.mean(axis=-1) / 1000

    # The full hourly series are only sorted/materialized when explicitly requested (memory + speed)
    if include_time_series:
        Q_cooling_sorted_Wh = np.sort(Q_cooling_demand_years, axis=-1)[..., ::-1].reshape(Q_cooling_demand_Wh.shape)
        Q_cooling_capped_at_percentile_Wh = Q_cooling_capped_years.reshape(Q_cooling_demand_Wh.shape)
    else:
        Q_cooling_sorted_Wh = None
        Q_cooling_capped_at_percentile_Wh = None

    return (
        Q_cooling_sorted_Wh,
        P_cooling_peak_percentile_kW,
        Q_cooling_capped_at_percentile_Wh,
        E_cooling_capped_at_percentile_kWh,
    )


# Aggregate functions for cooling demand calculation


def calc_delta_T_air(
    buildings: pd.DataFrame,
    time_series: dict[str, np.ndarray],
    global_parameters: dict[str, float],
) -> np.ndarray:
    """Builds the per-building, per-hour outdoor-minus-indoor air temperature difference.

    The shared base series plus each building's UHI ceiling (``UHI_max_C``), realized by the
    hour's ``UHI_fraction`` (the Theeuwes weather kernel x diurnal phase, see ``cdm/uhi.py``)
    and scaled by the scenario's ``uhi_scale``. Every consumer of the ``calc_Q_*`` flow
    functions goes through here, so the UHI term cannot drift between callers.

    Args:
        buildings (pd.DataFrame): The buildings, which must include a ``UHI_max_C`` column.
        time_series (dict[str, np.ndarray]): The time series, which must include
            ``T_outdoor_minus_indoor_C`` and ``UHI_fraction``.
        global_parameters (dict[str, float]): The global parameters, which must include ``uhi_scale``.

    Returns:
        np.ndarray: The temperature difference in °C, of shape (n_buildings, n_hours).
    """
    uhi_max_C = buildings["UHI_max_C"].to_numpy(dtype=FLOW_DTYPE)[:, np.newaxis]
    base = np.asarray(time_series["T_outdoor_minus_indoor_C"], dtype=FLOW_DTYPE)
    fraction = np.asarray(time_series["UHI_fraction"], dtype=FLOW_DTYPE)
    base, fraction = np.broadcast_arrays(base, fraction)
    delta_T_air = uhi_max_C * global_parameters["uhi_scale"] * fraction[np.newaxis, :]
    # The UHI term already owns an hourly buffer with the promoted dtype.
    return np.add(base[np.newaxis, :], delta_T_air, out=delta_T_air)


def _calculate_heat_flows(
    buildings: pd.DataFrame,
    time_series: dict[str, np.ndarray],
    global_parameters: dict[str, float],
) -> dict[str, np.ndarray]:
    # Per-building, per-hour outdoor-minus-indoor temperature difference, shape
    # (n_buildings, n_hours); broadcasts identically into the flow functions below.
    delta_T_air = calc_delta_T_air(buildings, time_series, global_parameters)

    # Determine the thermal flows in Wh, each of shape (n_buildings, n_hours)
    return {
        "Q_transmission_Wh": calc_Q_transmission(buildings, delta_T_air, time_series, global_parameters),
        "Q_infiltration_Wh": calc_Q_infiltration(buildings, delta_T_air, global_parameters),
        "Q_ventilation_Wh": calc_Q_ventilation(buildings, delta_T_air, time_series, global_parameters),
        "Q_solar_radiation_Wh": calc_Q_solar_radiation(buildings, time_series),
        "Q_internal_heat_Wh": calc_Q_internal_heat(buildings, time_series, global_parameters),
    }


# The parameters whose NumPy float64 value (a sweep or Morris point) promoted the flow-by-flow
# transmission, infiltration or UHI term to float64. The product promotes on exactly these, so those
# points keep their precision. Internal and ventilation gains were written into FLOW_DTYPE buffers and
# never promoted, so the lighting sweep stays float32.
_PROMOTING_PARAMETERS = (
    "T_thresh_C",
    "T_sub_C",
    "T_indoor_annual_mean_C",
    "ground_thermal_conductivity_W_mK",
    "ground_heat_capacity_J_m3K",
    "wall_thickness_m",
    "alfa_i",
    "alfa_o",
    "air_density",
    "air_heat_capacity",
    "uhi_scale",
)
_PRESENCE_LOADS = ("people", "lighting", "appliances")


def _net_heat(
    buildings: pd.DataFrame,
    time_series: dict[str, np.ndarray],
    global_parameters: dict[str, float],
) -> np.ndarray:
    """Return the net hourly heat gain in Wh, shape (n_buildings, n_hours), as one matrix product.

    The heat balance of the ``calc_Q_*`` flows is linear in a few per-building coefficients, so it is
    ``coefficients (n, k) @ basis (k, n_hours)``. The basis rows are the air temperature difference,
    the UHI fraction, a constant (the steady ground floor flow), the annual air wave as a cos and a sin
    row (the lagged periodic ground floor flow, EN ISO 13370), the 8 solar directions, and per end use the
    people profile times the temperature difference and times the UHI fraction (ventilation) and the
    three presence profiles (internal gains). A building's coefficients for other end uses are zero.
    Both factors are built in float64 and rounded once to the product's dtype: FLOW_DTYPE, or float64
    when a parameter in ``_PROMOTING_PARAMETERS`` is a NumPy float64. Results match the flow-by-flow sum
    (``_calculate_heat_flows``) to float32 rounding, not bitwise.
    """
    p = global_parameters
    dtype = np.result_type(FLOW_DTYPE, *(p[name] for name in _PROMOTING_PARAMETERS))

    def column(name: str) -> np.ndarray:
        return buildings[name].to_numpy(dtype=np.float64)

    floor_area = column("floor_area_ground_m2")  # the roof area equals the ground floor area
    floor_area_total = column("floor_area_total_m2")
    population = column("population")
    U_wall, U_roof = (R_to_U(column(name), p["alfa_i"], p["alfa_o"]) for name in ("Rc_wall_m2K_W", "Rc_roof_m2K_W"))
    UA_floor, H_pe_cos, H_pe_sin = _ground_floor_heat_W(buildings, p, np.float64)
    # Transmission and infiltration both scale with the air temperature difference (W/K).
    air_W_K = (
        column("U_window_W_m2K") * column("window_area_total_m2")
        + U_wall * column("wall_area_total_m2")
        + U_roof * floor_area
        + p["air_density"] * column("infiltration_ACH") * column("volume_m3") / 3600 * p["air_heat_capacity"]
    )
    ventilation_W_K = p["air_density"] * column("ventilation_rate_pp_m3_h") * population * p["air_heat_capacity"] / 3600
    uhi_C = column("UHI_max_C") * p["uhi_scale"]
    solar_m2 = column("g_window")[:, np.newaxis] * np.stack(buildings["window_area_per_orientation_m2"].to_numpy())
    internal_W = np.column_stack(
        [
            population * p["int_heat_gain_pp_W"],
            p["int_heat_gain_light_W_m2"] * floor_area_total,
            column("int_heat_gain_appliances_W_m2") * floor_area_total,
        ],
    )

    n_hours = len(time_series["T_outdoor_minus_indoor_C"])

    def series(name: str) -> np.ndarray:
        return np.broadcast_to(np.asarray(time_series[name], dtype=np.float64), n_hours)

    delta_T = series("T_outdoor_minus_indoor_C")
    uhi_fraction = series("UHI_fraction")
    shared_basis = [
        delta_T,
        uhi_fraction,
        np.ones(n_hours),
        series("T_outdoor_annual_cos_C"),
        series("T_outdoor_annual_sin_C"),
        *(series(f"P_sol_{d}_W_m2") for d in SOLAR_DIRECTIONS),
    ]
    shared_coefficients = [
        air_W_K,
        air_W_K * uhi_C,
        UA_floor * (p["T_sub_C"] - p["T_indoor_annual_mean_C"]),
        H_pe_cos,
        H_pe_sin,
        *solar_m2.T,
    ]

    end_use = buildings["end_use"].to_numpy()
    use_basis, use_coefficients = [], []
    for use in np.unique(end_use):
        with_use = end_use == use
        people = series(f"presence_people_{use}")
        use_basis += [
            people * delta_T,
            people * uhi_fraction,
            *(series(f"presence_{load}_{use}") for load in _PRESENCE_LOADS),
        ]
        use_coefficients += [
            np.where(with_use, coefficient, 0)
            for coefficient in (ventilation_W_K, ventilation_W_K * uhi_C, *internal_W.T)
        ]

    coefficients = np.column_stack(shared_coefficients + use_coefficients).astype(dtype)
    basis = np.array(shared_basis + use_basis, dtype=dtype)
    return coefficients @ basis


def _calculate_scalar_demand(
    buildings: pd.DataFrame,
    time_series: dict[str, np.ndarray],
    global_parameters: dict[str, float],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return chronological demand and uncapped annual metrics without retaining heat flows."""
    return _uncapped_demand_metrics(_net_heat(buildings, time_series, global_parameters))


def _cooling_metrics(
    buildings: pd.DataFrame,
    cap: int,
    energy: np.ndarray,
    peak: np.ndarray,
    capped_energy: np.ndarray,
    capped_peak: np.ndarray,
) -> pd.DataFrame:
    floor_area = buildings["floor_area_total_m2"].to_numpy(dtype=FLOW_DTYPE)
    return pd.DataFrame(
        {
            "E_cooling_kWh": energy,
            f"E_cooling_capped_at_{cap}th_percentile_kWh": capped_energy,
            f"E_cooling_capped_at_{cap}th_percentile_Wh_m2": capped_energy * 1000 / floor_area,
            "P_cooling_peak_kW": peak,
            f"P_cooling_peak_{cap}th_percentile_kW": capped_peak,
            f"P_cooling_peak_{cap}th_percentile_W_m2": capped_peak * 1000 / floor_area,
        },
        index=buildings.index,
    )


def calc_cooling_demand_metrics_for_chunk(
    buildings: pd.DataFrame,
    time_series: dict[str, np.ndarray],
    global_parameters: dict[str, float],
    include_time_series: bool = False,
    *,
    hourly_consumer: Callable[[dict[str, np.ndarray]], None] | None = None,
    demand_consumer: Callable[[np.ndarray], None] | None = None,
) -> pd.DataFrame:
    """Calculates the cooling demand metrics for a chunk of buildings that fits in memory at once.

    Args:
        buildings (pd.DataFrame): The buildings for which the cooling demand metrics are calculated. Must
            include a ``UHI_max_C`` column (the per-building UHI ceiling).
        time_series (dict[str, np.ndarray]): The time series dictionary containing the weather data, presence
            load factors and ``UHI_fraction`` for the buildings.
        global_parameters (dict[str, float]): The dictionary containing the global parameters for the cooling demand model.
        include_time_series: (bool, optional): Whether to include the hourly time series (as per-building arrays) in the result. Defaults to False.

        hourly_consumer: Optional reducer called with chronological flows and demand before
            partitioning. The reducer should neither modify nor retain the supplied arrays.
        demand_consumer: Optional reducer called with the chronological hourly demand (Wh, buildings x
            hours) before partitioning, on either path. Same rules as ``hourly_consumer``.

    Returns:
        pd.DataFrame: The cooling demand metrics, indexed like ``buildings``.
    """
    # The percentile that the peak cooling power demand (kW) should be capped at, also used for column naming
    cap = int(global_parameters["peak_cooling_percentile_cap"])

    if include_time_series or hourly_consumer is not None:
        heat_flows = _calculate_heat_flows(buildings, time_series, global_parameters)
        Q_cooling_demand_Wh, E_cooling_kWh, P_cooling_peak_kW = calc_cooling_demand_from_thermal_flows(
            *heat_flows.values(),
        )
        if hourly_consumer is not None:
            hourly_consumer({**heat_flows, "Q_cooling_demand_Wh": Q_cooling_demand_Wh})
    else:
        heat_flows = {}
        Q_cooling_demand_Wh, E_cooling_kWh, P_cooling_peak_kW = _calculate_scalar_demand(
            buildings,
            time_series,
            global_parameters,
        )

    if demand_consumer is not None:
        demand_consumer(Q_cooling_demand_Wh)

    # Determine the cooling demand metrics for the peak percentile of the cooling power demand
    (
        Q_cooling_sorted_Wh,
        P_cooling_peak_percentile_kW,
        Q_cooling_capped_at_percentile_Wh,
        E_cooling_capped_at_percentile_kWh,
    ) = calc_cooling_demand_percentile(Q_cooling_demand_Wh, cap, include_time_series)

    metrics = _cooling_metrics(
        buildings,
        cap,
        E_cooling_kWh,
        P_cooling_peak_kW,
        E_cooling_capped_at_percentile_kWh,
        P_cooling_peak_percentile_kW,
    )

    if include_time_series:
        # calc_cooling_demand_percentile materialises the sorted/capped series when
        # include_time_series is True; the check narrows their Optional return type.
        if Q_cooling_sorted_Wh is None or Q_cooling_capped_at_percentile_Wh is None:
            msg = "calc_cooling_demand_percentile returned no hourly series despite include_time_series=True"
            raise AssertionError(msg)
        # Store the hourly series as one array per building, in object columns
        hourly_series = {
            "Q_cooling_demand_Wh": Q_cooling_demand_Wh,
            "Q_cooling_sorted_Wh": Q_cooling_sorted_Wh,
            f"Q_cooling_capped_at_{cap}th_percentile_Wh": Q_cooling_capped_at_percentile_Wh,
            **heat_flows,
        }
        for name, hourly_values in hourly_series.items():
            metrics[name] = pd.Series(list(hourly_values), index=buildings.index, dtype=object)

    return metrics


def _chunks(buildings: pd.DataFrame, n_hours: int) -> Iterator[pd.DataFrame]:
    """Splits the buildings into chunks whose (building, hour) intermediates fit within MAX_CHUNK_CELLS."""
    chunk_size = max(1, MAX_CHUNK_CELLS // n_hours)
    for start in range(0, len(buildings), chunk_size):
        yield buildings.iloc[start : start + chunk_size]


def _map_building_chunks[T](
    buildings: pd.DataFrame,
    time_series: dict[str, np.ndarray],
    calculate_chunk: Callable[[pd.DataFrame, dict[str, np.ndarray]], T],
    workers: int | None,
) -> Iterator[T]:
    """Prepare hourly inputs once and yield chunk results in building order."""
    n_hours = len(time_series["T_outdoor_minus_indoor_C"])
    if n_hours % HOURS_PER_YEAR != 0:
        # The demand series is reshaped into whole years; a partial year (a weather CSV that still
        # holds a Feb 29, or a truncated series) otherwise fails the reshape with a cryptic
        # "cannot reshape" deep in the chunk loop. Fail here, at the boundary, with the real counts.
        msg = (
            f"weather series has {n_hours} hours, not a whole number of {HOURS_PER_YEAR}-hour years "
            f"({n_hours / HOURS_PER_YEAR:.4f}); drop leap days and supply full years."
        )
        raise ValueError(msg)

    # Cast the hourly series once, not per chunk: a float64 series here would promote every
    # (n_buildings, n_hours) block it touches straight back to float64.
    time_series = {name: np.asarray(series, dtype=FLOW_DTYPE) for name, series in time_series.items()}

    # Threads, not processes: the chunk work is NumPy ufuncs and partitions, which release the GIL, and
    # threads share the hourly series and the building frame without pickling them.
    worker_count = workers or min(DEFAULT_CHUNK_WORKERS, os.process_cpu_count() or 1)
    with ThreadPoolExecutor(max_workers=worker_count) as pool:
        yield from pool.map(
            lambda chunk: calculate_chunk(chunk, time_series),
            _chunks(buildings, n_hours),
            buffersize=2 * worker_count,
        )


def calc_cooling_demand_metrics_for_df(
    df_buildings: pd.DataFrame,
    time_series: dict[str, np.ndarray],
    global_parameters: dict[str, float],
    include_time_series: bool = False,
    workers: int | None = None,
) -> pd.DataFrame:
    """calc_cooling_demand_metrics_for_df calculates the cooling demand metrics for each building row in a given DataFrame.

    Args:
        df_buildings (pd.DataFrame): The DataFrame containing the building rows for which the cooling demand metrics are calculated.
        time_series (dict[str, np.ndarray]): The time series dictionary containing the weather data and presence load factors for the building.
        global_parameters (dict[str, float]): The dictionary containing the global parameters for the cooling demand model.
        include_time_series: (bool, optional): Whether to include the time series of the cooling demand metrics in the return values. Defaults to False.
        workers (int | None, optional): Threads that compute chunks at once; ``None`` means
            ``DEFAULT_CHUNK_WORKERS``, capped at the cores this process may use. Chunks are independent,
            so the result does not depend on it.

    Returns:
        pd.DataFrame: The DataFrame containing the cooling demand metrics for each building row.
    """
    if df_buildings.empty:
        # pd.concat over zero chunks would fail with the unhelpful "No objects to concatenate".
        msg = "No buildings to calculate cooling demand for: the building frame is empty."
        raise ValueError(msg)

    metrics = pd.concat(
        _map_building_chunks(
            df_buildings,
            time_series,
            lambda chunk, series: calc_cooling_demand_metrics_for_chunk(
                chunk,
                series,
                global_parameters,
                include_time_series,
            ),
            workers,
        ),
    )
    df_buildings[metrics.columns] = metrics
    return df_buildings


def _capped_metrics_for_caps(
    demand: np.ndarray,
    ascending_caps: list[int],
) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    years = demand.reshape(len(demand), -1, HOURS_PER_YEAR)
    years.sort(axis=-1)
    energy_below_cap = np.zeros(years.shape[:-1], dtype=ACCUM_DTYPE)
    first_unsummed_hour = 0
    results = {}
    for cap in ascending_caps:
        lower, fraction = _percentile_rank(cap)
        peak = _linear_percentile(years, lower, fraction)

        # Sorted hours at or below the lower rank keep their original values. Each other hour
        # contributes the cap, so we only have to sum the range added since the previous cap.
        end = lower + 1
        energy_below_cap += years[..., first_unsummed_hour:end].sum(axis=-1, dtype=ACCUM_DTYPE)
        first_unsummed_hour = end
        capped_energy = energy_below_cap + peak.astype(ACCUM_DTYPE) * (HOURS_PER_YEAR - end)
        results[cap] = (
            capped_energy.mean(axis=-1, dtype=ACCUM_DTYPE) / 1000,
            peak.mean(axis=-1, dtype=ACCUM_DTYPE) / 1000,
        )
    return results


def iter_cooling_demand_by_cap(
    buildings: pd.DataFrame,
    time_series: dict[str, np.ndarray],
    global_parameters: dict[str, float],
    caps: tuple[int, ...],
    workers: int | None = None,
) -> Iterator[tuple[int, pd.DataFrame]]:
    """Yield metrics in cap order, sharing the heat balance and annual sort within each chunk."""
    if buildings.empty:
        msg = "A percentile-cap sweep requires at least one building."
        raise ValueError(msg)
    ascending_caps = sorted(set(caps))
    if not ascending_caps or ascending_caps[0] < 0 or ascending_caps[-1] > _PERCENTILE_SCALE:
        msg = "Cooling demand requires at least one percentile cap in the range [0, 100]."
        raise ValueError(msg)

    def calculate_chunk(
        chunk: pd.DataFrame,
        series: dict[str, np.ndarray],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        demand, energy, peak = _calculate_scalar_demand(chunk, series, global_parameters)
        capped = _capped_metrics_for_caps(demand, ascending_caps)
        capped_energy, capped_peak = zip(*(capped[cap] for cap in caps), strict=True)
        return energy, peak, np.stack(capped_energy), np.stack(capped_peak)

    energy_chunks, peak_chunks, capped_energy_chunks, capped_peak_chunks = zip(
        *_map_building_chunks(buildings, time_series, calculate_chunk, workers),
        strict=True,
    )
    energy = np.concatenate(energy_chunks)
    peak = np.concatenate(peak_chunks)
    capped_energy = np.concatenate(capped_energy_chunks, axis=1)
    capped_peak = np.concatenate(capped_peak_chunks, axis=1)
    for cap, cap_energy, cap_peak in zip(caps, capped_energy, capped_peak, strict=True):
        yield cap, _cooling_metrics(buildings, cap, energy, peak, cap_energy, cap_peak)


def _iter_sweep_metrics(
    buildings: pd.DataFrame,
    time_series: dict[str, np.ndarray],
    point_count: int,
    cap: int,
    chunk_demand: Callable[[pd.DataFrame, dict[str, np.ndarray]], Iterator[tuple[np.ndarray, np.ndarray, np.ndarray]]],
    workers: int | None,
) -> Iterator[pd.DataFrame]:
    if buildings.empty:
        msg = "A demand sweep requires at least one building."
        raise ValueError(msg)

    def calculate_chunk(chunk: pd.DataFrame, series: dict[str, np.ndarray]) -> np.ndarray:
        results = []
        for demand, energy, peak in chunk_demand(chunk, series):
            _, capped_peak, _, capped_energy = calc_cooling_demand_percentile(demand, cap)
            results.append((energy, peak, capped_energy, capped_peak))
            del demand
        return np.asarray(results)

    results = np.empty((point_count, 4, len(buildings)), dtype=ACCUM_DTYPE)
    position = 0
    for chunk_results in _map_building_chunks(buildings, time_series, calculate_chunk, workers):
        end = position + chunk_results.shape[-1]
        results[..., position:end] = chunk_results
        position = end
    for energy, peak, capped_energy, capped_peak in results:
        yield _cooling_metrics(buildings, cap, energy, peak, capped_energy, capped_peak)


def iter_sweep_demand(
    buildings: pd.DataFrame,
    time_series: dict[str, np.ndarray],
    points: list[tuple[dict[str, float], np.ndarray]],
    workers: int | None,
) -> Iterator[pd.DataFrame]:
    """Yield demand metrics per (global parameters, air temperature difference) point.

    The stock, time series and percentile cap are shared, so the series are cast once and each
    point costs one heat-balance product and one cap per chunk.
    """
    cap = int(points[0][0]["peak_cooling_percentile_cap"])

    def chunk_demand(
        chunk: pd.DataFrame,
        series: dict[str, np.ndarray],
    ) -> Iterator[tuple[np.ndarray, np.ndarray, np.ndarray]]:
        series = series.copy()
        for parameters, temperature_delta in points:
            series["T_outdoor_minus_indoor_C"] = temperature_delta
            yield _calculate_scalar_demand(chunk, series, parameters)

    return _iter_sweep_metrics(buildings, time_series, len(points), cap, chunk_demand, workers)


# Environmental impact calculation functions
