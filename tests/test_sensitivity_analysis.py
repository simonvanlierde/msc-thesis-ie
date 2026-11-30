"""Unit tests for the sensitivity analysis: post-processing helpers and the impact-only sweep shortcut."""

import warnings
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING
from unittest.mock import call, patch

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import requests

from cdm.readers import read_buildings, read_global_parameters, read_parameter_specific_data
from cdm.sensitivity_analysis import (
    IMPACT_ONLY_GLOBAL_PARAMETERS,
    calculate_elasticity_for_SA_results,
    normalize_SA_results,
    run_SA_for_variable_in_global_parameters,
)
from cdm.time_series import get_raw_weather_data
from scripts.run_sensitivity import (
    PARAMETER_DIR,
    PARAMETERS_TOML,
    SASpec,
    _global_sensitivity_pool,
    _run_parallel_global_sweep,
    build_static_parameters,
)

if TYPE_CHECKING:
    from pathlib import Path


def test_normalize_SA_results_divides_by_reference_row() -> None:
    sa_results = pd.DataFrame(
        {"GHG emissions (kg CO2eq/m2)": [10.0, 20.0, 40.0]},
        index=[1.0, 2.0, 4.0],
    )
    normalized = normalize_SA_results(sa_results, ref_value_in_SA_results=2.0)

    # Values are divided by the reference row, and units are stripped from the column label.
    assert normalized["GHG emissions"].tolist() == pytest.approx([0.5, 1.0, 2.0])


def test_normalize_SA_results_snaps_to_the_nearest_index_value() -> None:
    """A reference value that isn't exactly on the (linspace) index must not raise KeyError."""
    sa_results = pd.DataFrame(
        {"GHG emissions (kg CO2eq/m2)": [10.0, 20.0, 40.0]},
        index=[1.0, 2.0, 4.0],
    )
    # 2.1 is not an index value; it snaps to 2.0 and divides by that row.
    normalized = normalize_SA_results(sa_results, ref_value_in_SA_results=2.1)

    assert normalized["GHG emissions"].tolist() == pytest.approx([0.5, 1.0, 2.0])


def test_calculate_elasticity_for_SA_results() -> None:
    sa_results = pd.DataFrame(
        {"Electricity use (kWh/m2)": [10.0, 11.0]},
        index=[1.0, 1.1],
    )
    elasticity = calculate_elasticity_for_SA_results(sa_results)

    # Elasticity = (%change in output) / (%change in input); a 10% rise in both gives unit elasticity.
    assert np.isnan(elasticity["Electricity use"].iloc[0])
    assert elasticity["Electricity use"].iloc[1] == pytest.approx(1.0)


@pytest.fixture
def two_building_static_parameters(tmp_path: Path) -> dict:
    """Two real fixture buildings with SQ parameters and the offline 2022 backup weather."""
    stock = gpd.read_file("tests/fixtures/bag_2000.gpkg", layer="buildings").head(2)
    stock["energy_label"] = "A"
    stock["energy_label_int"] = 1
    source = tmp_path / "stock.gpkg"
    stock.to_file(source, layer="BAG_buildings_full", driver="GPKG")
    params: dict = {"global": read_global_parameters(PARAMETERS_TOML, "SQ")}
    for kind in ("building_type", "energy_class", "cooling_technology"):
        params[kind] = read_parameter_specific_data(PARAMETER_DIR / f"parameters_{kind}.csv", "SQ")
    params["global"]["weather_data_start_year"] = params["global"]["weather_data_end_year"] = 2022
    with patch("requests.post", side_effect=requests.exceptions.Timeout), warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        weather = get_raw_weather_data(params["global"])
    return build_static_parameters(
        read_buildings(source, "BAG_buildings_full"),
        weather,
        params,
        str(PARAMETER_DIR / "multidirectional_solar_radiation_fractions.csv"),
        str(PARAMETER_DIR / "presence_load_factors.csv"),
    )


@pytest.mark.parametrize("variable", sorted(IMPACT_ONLY_GLOBAL_PARAMETERS))
def test_impact_only_sweep_matches_full_recompute(
    variable: str,
    two_building_static_parameters: dict,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Computing the demand once is only valid if the demand stage never reads the swept parameter.
    static = two_building_static_parameters
    static["workers"] = 1
    reference = static["global_parameters"][variable]
    sweep = (variable, 0.5 * reference, 2 * reference + 1, static["global_parameters"], static, 2)

    with patch("cdm.thermodynamic.ThreadPoolExecutor", wraps=ThreadPoolExecutor) as pool:
        hoisted = run_SA_for_variable_in_global_parameters(*sweep)
        monkeypatch.setattr("cdm.sensitivity_analysis.IMPACT_ONLY_GLOBAL_PARAMETERS", frozenset())
        recomputed = run_SA_for_variable_in_global_parameters(*sweep)
    assert pool.call_args_list == [call(max_workers=1)] * 3

    pd.testing.assert_frame_equal(hoisted, recomputed)


def test_parallel_sweep_keeps_serial_values_and_order(two_building_static_parameters: dict) -> None:
    static = two_building_static_parameters
    static["workers"] = 1
    spec = SASpec("T_thresh_C", "global", 23, 26)
    expected = run_SA_for_variable_in_global_parameters(
        spec.variable_name,
        spec.start,
        spec.end,
        static["global_parameters"],
        static,
        3,
    )
    with _global_sensitivity_pool(static, 2) as pool:
        result = _run_parallel_global_sweep(spec, 3, pool)

    # Parallel workers evaluate the same deterministic model without changing the result row order.
    pd.testing.assert_frame_equal(result, expected, rtol=1e-12, atol=1e-12)
