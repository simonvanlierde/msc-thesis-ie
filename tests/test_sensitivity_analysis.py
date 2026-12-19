"""Unit tests for the sensitivity analysis: post-processing helpers and the impact-only sweep shortcut."""

import sys
import warnings
from concurrent.futures import ThreadPoolExecutor
from itertools import permutations
from typing import TYPE_CHECKING
from unittest.mock import call, patch

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import requests

from cdm import sensitivity_analysis, thermodynamic
from cdm.parameters import add_parameters_to_buildings
from cdm.readers import PRESENCE_LOAD_FACTORS_CSV, load_parameters, read_buildings
from cdm.sensitivity_analysis import (
    IMPACT_ONLY_GLOBAL_PARAMETERS,
    calculate_elasticity_for_SA_results,
    calculate_per_unit_sensitivity_for_SA_results,
    normalize_SA_results,
    run_SA_for_cooling_technology_mix,
    run_SA_for_variable_in_global_parameters,
)
from cdm.thermodynamic import _net_heat
from cdm.time_series import get_raw_weather_data
from scripts import run_cooling_mix_sensitivity as mix_runner
from scripts import run_sensitivity as sensitivity_runner
from scripts.run_sensitivity import _run_sa, build_static_parameters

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
    return _fixture_static_parameters(
        tmp_path,
        gpd.read_file("tests/fixtures/bag_2000.gpkg", layer="buildings").head(2),
    )


def _fixture_static_parameters(tmp_path: Path, stock: gpd.GeoDataFrame) -> dict:
    stock["energy_label"] = "A"
    stock["energy_label_int"] = 1
    source = tmp_path / "stock.gpkg"
    stock.to_file(source, layer="BAG_buildings_full", driver="GPKG")
    params = load_parameters("SQ")
    params["global"]["weather_data_start_year"] = params["global"]["weather_data_end_year"] = 2022
    with patch("requests.post", side_effect=requests.exceptions.Timeout), warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        weather = get_raw_weather_data(params["global"])
    return build_static_parameters(
        read_buildings(source, "BAG_buildings_full"),
        weather,
        params,
        str(PRESENCE_LOAD_FACTORS_CSV),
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


def test_percentile_sweep_reuses_heat_balance(two_building_static_parameters: dict) -> None:
    static = two_building_static_parameters
    static["workers"] = 1
    parameters = static["global_parameters"]
    variable = "peak_cooling_percentile_cap"
    values = np.arange(80.0, 100.0)
    expected = pd.DataFrame(
        [sensitivity_analysis.global_sensitivity_step(variable, value, parameters, static) for value in values],
        index=values,
    )

    with patch("cdm.thermodynamic._net_heat", wraps=_net_heat) as heat_balance:
        actual = run_SA_for_variable_in_global_parameters(variable, 80, 99, parameters, static, 21)

    assert heat_balance.call_count == 1
    # Reusing the partitioned years can reorder the terms of the float64 capped sum.
    pd.testing.assert_frame_equal(actual, expected, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize(
    ("variable", "start", "end"),
    [("T_thresh_C", 15, 30), ("uhi_scale", 0, 3), ("delta_T_summer_C", 2, -1), ("int_heat_gain_light_W_m2", 0.5, 25)],
)
def test_heat_balance_sweeps_prepare_inputs_once(
    variable: str,
    start: float,
    end: float,
    two_building_static_parameters: dict,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert variable in sensitivity_analysis.HEAT_BALANCE_SWEEP_PARAMETERS
    static = two_building_static_parameters
    static["workers"] = 1
    monkeypatch.setattr(thermodynamic, "MAX_CHUNK_CELLS", 8760)
    parameters = static["global_parameters"]
    values = np.linspace(start, end, 3)
    reference = pd.DataFrame(
        [sensitivity_analysis.global_sensitivity_step(variable, value, parameters, static) for value in values],
        index=values,
    )
    with (
        patch.object(sensitivity_analysis, "create_time_series", wraps=sensitivity_analysis.create_time_series) as prep,
        patch.object(thermodynamic, "_net_heat", wraps=_net_heat) as heat_balance,
    ):
        actual = run_SA_for_variable_in_global_parameters(variable, start, end, parameters, static, 3)

    assert prep.call_count == 1
    assert heat_balance.call_count == 2 * len(values)  # one building per chunk
    assert actual.iloc[0].ne(actual.iloc[-1]).any()
    pd.testing.assert_frame_equal(actual, reference, check_exact=True)


def test_heat_balance_sweep_prepares_inputs_per_group_of_other_parameters(
    two_building_static_parameters: dict,
) -> None:
    """Points that also differ outside the sweep set (here a solar boost) get their own time series."""
    static = two_building_static_parameters
    static["workers"] = 1
    base = static["global_parameters"]
    points = [{**base, "T_thresh_C": np.float64(22.0), "delta_P_solar_summer": solar} for solar in (1.0, 0.5, 1.0, 0.5)]
    points[2]["T_thresh_C"] = np.float64(25.0)
    expected = [
        sensitivity_analysis.cooling_demand_from_static_parameters(static, point, static["building_type_parameters"])
        for point in points
    ]
    with patch.object(
        sensitivity_analysis,
        "create_time_series",
        wraps=sensitivity_analysis.create_time_series,
    ) as prep:
        actual = list(sensitivity_analysis.iter_heat_balance_sweep(points, static))

    assert prep.call_count == 2
    assert actual[0]["E_cooling_kWh"].ne(actual[1]["E_cooling_kWh"]).all()
    for frame, reference in zip(actual, expected, strict=True):
        columns = frame.columns.intersection(reference.columns)
        pd.testing.assert_frame_equal(frame[columns], reference[columns], check_exact=True)


def test_office_density_sweep_recomputes_only_offices(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    stock = gpd.read_file("tests/fixtures/bag_2000.gpkg", layer="buildings")
    residential = stock[stock["end_use"] == "woonfunctie"].head(3)
    offices = stock[stock["end_use"] == "kantoorfunctie"].head(2)
    # Interleave the end uses so the sweep must restore stock order before the impact sums.
    mixed = pd.concat([residential.iloc[:1], offices.iloc[:1], residential.iloc[1:], offices.iloc[1:]])
    static = _fixture_static_parameters(tmp_path, mixed.reset_index(drop=True))
    static["workers"] = 2
    parameters = static["global_parameters"]
    variable = sensitivity_analysis.OFFICE_DENSITY_PARAMETER
    values = np.linspace(0.04, 0.2, 3)
    reference = pd.DataFrame(
        [sensitivity_analysis.global_sensitivity_step(variable, value, parameters, static) for value in values],
        index=values,
    )
    expected_frames = [
        sensitivity_analysis.cooling_demand_from_static_parameters(
            static,
            {**parameters, variable: value},
            static["building_type_parameters"],
        )
        for value in values
    ]
    monkeypatch.setattr(thermodynamic, "MAX_CHUNK_CELLS", 2 * 8760)
    with (
        patch.object(thermodynamic, "_net_heat", wraps=_net_heat) as heat_balance,
        patch.object(
            sensitivity_analysis,
            "global_sensitivity_step",
            wraps=sensitivity_analysis.global_sensitivity_step,
        ) as step,
    ):
        actual = run_SA_for_variable_in_global_parameters(variable, 0.04, 0.2, parameters, static, 3)

    # The impact sums round away a row permutation, so check the demand frame each point hands on.
    for (args, _), expected in zip(step.call_args_list, expected_frames, strict=True):
        frame = args[4]
        columns = frame.columns.intersection(expected.columns)
        pd.testing.assert_frame_equal(frame[columns], expected[columns], check_dtype=False)

    # Three residential buildings once plus two offices per point, two buildings per chunk.
    assert sum(len(args[0]) for args, _ in heat_balance.call_args_list) == 3 + 2 * 3
    assert actual.iloc[0].ne(actual.iloc[-1]).all()
    # The offices-only recompute runs a smaller float32 matrix product than the full-stock reference,
    # and BLAS may round the last digit differently per row count (seen on CI, 6e-9 relative).
    pd.testing.assert_frame_equal(actual, reference, check_exact=False, rtol=1e-6, atol=0)


@pytest.mark.parametrize(
    "variable",
    [
        *sorted(sensitivity_analysis.HEAT_BALANCE_SWEEP_PARAMETERS),
        sensitivity_analysis.PEAK_COOLING_CAP_PARAMETER,
        sensitivity_analysis.OFFICE_DENSITY_PARAMETER,
    ],
)
def test_heat_flow_sweeps_reject_empty_stock(variable: str, two_building_static_parameters: dict) -> None:
    static = two_building_static_parameters
    static["buildings"] = static["buildings"].iloc[:0]
    with pytest.raises(ValueError, match=r"requires at least one building|building frame is empty"):
        run_SA_for_variable_in_global_parameters(variable, 1, 2, static["global_parameters"], static, 2)


def test_cooling_mix_reuses_demand_across_pairs(
    two_building_static_parameters: dict,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    static = two_building_static_parameters
    static["workers"] = 1
    building_types = static["building_type_parameters"]
    pairs = list(permutations(mix_runner.COOLING_TECHS, 2))
    expected = [run_SA_for_cooling_technology_mix(*pair, building_types, static, 3) for pair in pairs]
    actual = []

    def collect(SA_results: pd.DataFrame, **_kwargs: object) -> pd.DataFrame:
        actual.append(SA_results)
        return calculate_elasticity_for_SA_results(SA_results).iloc[:, -3:].mean().to_frame()

    monkeypatch.setattr(mix_runner, "post_process_SA_cooling_tech_mix", collect)
    with patch("cdm.thermodynamic.ThreadPoolExecutor", wraps=ThreadPoolExecutor) as pool:
        result = mix_runner.build_elasticities_table(building_types, static, 3, str(tmp_path))
    assert pool.call_count == 1
    assert list(result.iloc[:, :2].itertuples(index=False, name=None)) == pairs
    for actual_sweep, expected_sweep in zip(actual, expected, strict=True):
        pd.testing.assert_frame_equal(actual_sweep, expected_sweep, check_exact=True)


def test_curated_impact_sweeps_reuse_demand(
    two_building_static_parameters: dict,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    static = two_building_static_parameters
    static["workers"] = 1
    weather = tmp_path / "weather.csv"
    static["raw_weather_data"].to_csv(weather, index=False)
    static["raw_weather_data"] = pd.read_csv(weather, parse_dates=["date"])
    specs = [
        spec
        for spec in sensitivity_runner.SA_SPECS
        if spec.kind != "global" or spec.variable_name in IMPACT_ONLY_GLOBAL_PARAMETERS
    ]
    stock = static["buildings"].copy()
    prevalence = add_parameters_to_buildings(
        stock.copy(),
        static["global_parameters"],
        static["building_type_parameters"],
        static["energy_class_parameters"],
    )["building_type"].value_counts(normalize=True)
    expected = [_run_sa(spec, static, 2, prevalence) for spec in specs]
    actual = []

    def collect(SA_results: pd.DataFrame, **_kwargs: object) -> pd.Series:
        actual.append(SA_results)
        return pd.Series({"placeholder": 0.0})

    monkeypatch.setattr(sensitivity_runner, "SA_SPECS", specs)
    monkeypatch.setattr(sensitivity_runner, "read_buildings", lambda *_args: stock.copy())
    monkeypatch.setattr(sensitivity_runner, "post_process_SA_results", collect)
    monkeypatch.setattr(sensitivity_runner.figures_sensitivity, "SA_IMAGE_DIR", str(tmp_path))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_sensitivity",
            "--buildings",
            "unused",
            "--buildings-layer",
            "unused",
            "--presence-load-factors",
            static["presence_load_factors_path"],
            "--weather-csv",
            str(weather),
            "--image-dir",
            str(tmp_path),
            "--output",
            str(tmp_path / "elasticities.csv"),
            "--steps",
            "2",
            "--workers",
            "1",
        ],
    )
    with patch("cdm.thermodynamic.ThreadPoolExecutor", wraps=ThreadPoolExecutor) as pool:
        sensitivity_runner.main()
    assert pool.call_count == 1
    for actual_sweep, expected_sweep in zip(actual, expected, strict=True):
        pd.testing.assert_frame_equal(actual_sweep, expected_sweep, check_exact=True)


def test_elasticity_skips_rows_after_a_zero_index() -> None:
    # A linear response y = 1 + x over a sweep from 0 has elasticity x / (1 + x) at every row; the row after
    # x = 0 divides by an infinite index change and must not enter a mean as a spurious 0.
    index = np.linspace(0, 100, 11)
    sa_results = pd.DataFrame({"Electricity use (kWh/m2)": 1 + index}, index=index)

    elasticity = calculate_elasticity_for_SA_results(sa_results)["Electricity use"]

    assert elasticity.iloc[:2].isna().all()
    expected = (sa_results.iloc[:, 0].pct_change() / pd.Series(index, index=index).pct_change()).iloc[2:]
    # Same float operations on both sides; tolerance only covers the division order.
    np.testing.assert_allclose(elasticity.iloc[2:], expected, rtol=1e-12, atol=0, strict=False)
    assert elasticity.mean() == pytest.approx(expected.mean(), rel=1e-12)


@pytest.mark.parametrize(("start", "end", "steps"), [(80, 99.9, 21), (80, 99, 21), (80, 99, 7)])
def test_percentile_cap_sweep_indexes_rows_by_the_cap_used(start: float, end: float, steps: int) -> None:
    with patch.object(sensitivity_analysis, "_run_percentile_sweep") as sweep:
        run_SA_for_variable_in_global_parameters(
            sensitivity_analysis.PEAK_COOLING_CAP_PARAMETER,
            start,
            end,
            {},
            {},
            steps,
        )
    values = sweep.call_args.args[0]
    np.testing.assert_array_equal(values, np.round(values))
    assert len(set(values)) == len(values)
    assert values[0] == round(start)
    assert values[-1] == round(end)


def test_per_unit_sensitivity_reads_the_exact_reference_and_rejects_a_zero_output() -> None:
    # y = 10 + 2x on a 1-unit grid; reference 2.5 lies between rows, where y = 15.
    sa_results = pd.DataFrame({"Electricity use (kWh/m2)": 10 + 2 * np.arange(6.0)}, index=np.arange(6.0))

    per_unit = calculate_per_unit_sensitivity_for_SA_results(sa_results, reference=2.5)

    np.testing.assert_allclose(per_unit["Electricity use"], 100 * 2 / 15)
    with pytest.raises(ValueError, match="outcome is 0 at the reference"):
        calculate_per_unit_sensitivity_for_SA_results(sa_results - 15, reference=2.5)
