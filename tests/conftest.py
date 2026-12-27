"""Shared fixtures for the cooling demand model test suite.

The fixtures provide small, hand-checkable inputs (a single building, a global
parameter dictionary and a short hourly time series) that mirror the structure of
the real model data without depending on the large Zenodo geospatial datasets.
"""

from typing import TYPE_CHECKING

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from shapely.geometry import Point

from cdm.directions import FACADE_EXPOSED_COLUMNS

if TYPE_CHECKING:
    from pathlib import Path

# The eight compass directions, in the order the model expects them.
DIRECTIONS = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]


@pytest.fixture
def global_parameters() -> dict[str, float]:
    """A minimal but complete set of global parameters used across the model."""
    return {
        "air_density": 1.2,
        "air_heat_capacity": 1005.0,
        "alfa_i": 7.5,
        "alfa_o": 27.5,
        "T_thresh_C": 25.0,
        "T_sub_C": 12.0,
        "T_indoor_annual_mean_C": 20.0,
        "ground_thermal_conductivity_W_mK": 2.0,
        "ground_heat_capacity_J_m3K": 2.0e6,
        "wall_thickness_m": 0.3,
        "int_heat_gain_pp_W": 100.0,
        "int_heat_gain_light_W_m2": 5.0,
        "peak_cooling_percentile_cap": 98,
        "people_density_office": 0.1,
        "people_per_hh": 2.2,
        "building_type_height_cutoff_m": 20.0,
        "building_type_age_cutoff_yr": 1990,
        "building_stock_growth_residential_new": 0.10,
        "building_stock_growth_office_old": 0.20,
        "uhi_scale": 1.0,
        "uhi_fallback_C": 1.0,
        "weather_station": 330,
        "ground_albedo": 0.2,
        "solar_shading_factor": 0.9,
        "window_frame_factor": 0.7,
        "solar_incidence_factor": 0.9,
    }


@pytest.fixture
def building() -> pd.Series:
    """A single office building row with all attributes the model reads."""
    return pd.Series(
        {
            # Thermal envelope
            "window_area_total_m2": 50.0,
            "wall_area_total_m2": 150.0,
            "floor_area_ground_m2": 100.0,
            "floor_area_total_m2": 300.0,
            "Rc_wall_m2K_W": 2.0,
            "Rc_roof_m2K_W": 3.0,
            "Rc_floor_m2K_W": 2.5,
            "U_window_W_m2K": 1.8,
            "volume_m3": 900.0,
            "infiltration_ACH": 0.5,
            "UHI_max_C": 2.0,
            # Use and occupancy
            "end_use": "office",
            "population": 30.0,
            "ventilation_rate_pp_m3_h": 30.0,
            "int_heat_gain_appliances_W_m2": 8.0,
            # Solar
            "window_area_per_orientation_m2": np.array([10.0, 5.0, 5.0, 5.0, 10.0, 5.0, 5.0, 5.0]),
            "g_window": 0.6,
            # Geometry
            "perimeter_exposed_m": 60.0,
            "height_m": 15.0,
            # A free-standing 10 x 20 m rectangle, long axis to the north-east, 15 m high.
            **dict(zip(FACADE_EXPOSED_COLUMNS, (0.0, 150.0, 0.0, 300.0, 0.0, 150.0, 0.0, 300.0), strict=True)),
            "f_wall": 0.7,
            "f_window": 0.3,
        },
    )


@pytest.fixture
def buildings(building: pd.Series) -> pd.DataFrame:
    """The single-building fixture as the one-row DataFrame the vectorised heat-flow functions take."""
    return pd.DataFrame([building.to_dict()])


@pytest.fixture
def time_series() -> dict[str, np.ndarray]:
    """A four-hour time series with weather, solar and occupancy entries."""
    delta_t = np.array([0.0, 2.0, 4.0, 6.0])
    series = {
        "T_outdoor_minus_indoor_C": delta_t,
        "UHI_fraction": np.array([0.1, 0.5, 0.9, 0.3]),
        "presence_people_office": np.array([0.2, 0.8, 1.0, 0.5]),
        "presence_lighting_office": np.array([0.3, 0.9, 1.0, 0.6]),
        "presence_appliances_office": np.array([0.4, 0.7, 1.0, 0.5]),
        # The annual wave of the outdoor air (K): amplitude 7 K times cos and sin of the phase after its peak.
        "T_outdoor_annual_cos_C": np.array([7.0, 3.5, -3.5, -7.0]),
        "T_outdoor_annual_sin_C": np.array([0.0, 6.06, 6.06, 0.0]),
    }
    # Constant, distinct solar radiation per direction so per-orientation maths is checkable.
    for i, direction in enumerate(DIRECTIONS):
        series[f"P_sol_{direction}_W_m2"] = np.full(4, 100.0 + i * 10.0)
    return series


@pytest.fixture
def time_series_full_year(time_series: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """The four-hour pattern tiled into a full 8760-hour year for end-to-end demand tests."""
    repeats = 8760 // 4
    return {key: np.tile(value, repeats) for key, value in time_series.items()}


@pytest.fixture
def stock_gpkg(tmp_path: Path) -> Path:
    """A six-pand prepared stock, at the path the Snakefile reads under results_dir=tmp_path.

    In scope for the coverage share: the four home and office pands (200 m2); modelled: the
    two labelled, in-use ones (120 m2).
    """
    path = tmp_path / "geodata" / "BAG_buildings_with_residence_data_full.gpkg"
    path.parent.mkdir()
    gpd.GeoDataFrame(
        {
            "status": [
                "Pand in gebruik",
                "Pand in gebruik",
                "Bouw gestart",
                "Pand in gebruik",
                "Pand in gebruik",
                "Pand in gebruik",
            ],
            "end_use": ["woonfunctie", "woonfunctie", "kantoorfunctie", "kantoorfunctie", "winkelfunctie", None],
            "energy_label": ["A", None, "B", "C", "A", None],
            "floor_area_total_m2": [100.0, 50.0, 30.0, 20.0, 1000.0, np.nan],
        },
        geometry=[Point(81400 + 10 * i, 455200) for i in range(6)],
        crs="EPSG:28992",
    ).to_file(path, layer="BAG_buildings_full", driver="GPKG")
    return path
