"""End-to-end regression guard for the cooling-demand pipeline.

Runs the full model (parameter assignment -> cooling technologies -> time series ->
cooling demand -> environmental impacts) under the SQ scenario, using the *real* SQ
parameter files and the *real* local weather backup, and checks the annual
cooling energy demand per end use against pinned references so a refactor that shifts the result
by more than the tolerance fails.

Three variants run the same harness on different building stocks:

* ``synthetic`` — a deterministic 2000-building stock generated in-process. Always
  available in CI without external building files.
* ``BAG with synthetic labels`` — a committed sample of real building inputs, with
  energy labels generated independently of EP-Online. Runs in CI.
* ``real BAG sample`` — a deterministic 2000-building sample of the real Hague stock.
  Skipped when the BAG GeoPackage is not checked out locally.
"""

import os
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import requests

from cdm.aggregation import aggregate_results
from cdm.constants import FACADE_EXPOSED_COLUMNS, SOLAR_DIRECTIONS
from cdm.hourly import coincident_peak_kW, cooling_metrics_with_city_demand, summarize_hourly_flows
from cdm.parameters import add_parameters_to_buildings
from cdm.readers import (
    PARAMETER_DIR,
    PARAMETERS_TOML,
    read_buildings,
    read_global_parameters,
    read_parameter_specific_data,
)
from cdm.sensitivity_analysis import run_CDM_model_for_SA, run_cooling_demand_stage, run_impact_stage
from cdm.thermodynamic import calc_cooling_demand_metrics_for_df
from cdm.time_series import create_time_series, get_raw_weather_data
from scripts.paper_numbers import intensity

SCENARIO = "SQ"
# The committed backup weather file covers these years. The test pins the weather window to it so it stays
# reproducible (and the goldens valid) even when the SQ scenario's production weather years change.
BACKUP_WEATHER_YEARS = (2018, 2022)
# The pipeline's prepared stock, relative to the repository root; a worktree can point at another checkout's.
REAL_BAG_GPKG = Path(os.environ.get("CDM_REAL_BAG_GPKG", "results/geodata/BAG_buildings_with_residence_data_full.gpkg"))
REAL_BAG_LAYER = "BAG_buildings_full"
BAG_FIXTURE = Path(__file__).parent / "fixtures" / "bag_2000.gpkg"
BAG_FIXTURE_ROWS = 2000  # tests/fixtures/README.md

SAMPLE_SIZE = 2000
SAMPLE_SEED = 42
# Per-end-use totals are checked at 1%: float32 FLOW_DTYPE rounding stays well below that, while a 2% shift
# in one end use (which a 5% check on the sum would hide) fails.
TOLERANCE = 0.01
REAL_BAG_TOLERANCE = 0.05  # only the combined total is pinned for the local-only real stock

# Golden references: total annual cooling energy demand (kWh) under SQ, captured from
# the pipeline. A refactor should not move either by more than TOLERANCE.
# The synthetic stock carries no UHI_max_C, so it takes the citywide uhi_fallback_C = 1 K. The BAG fixture
# carries the raster-sampled Habib UHI_max_C. The real stock is the prepared full stock of the last
# full-stock rerun (one row per pand, EP-Online export of 2026-12-01).
# Synthetic stock updated for the presence schedule on the local clock (residential +1.2%, office +0.3%).
# Office goldens re-pinned for SQ office density 0.07 -> 0.067 people/m2 (office -1.3%).
# Both stocks re-pinned for the heat balance as one float32 matrix product (every end use within 2.1e-8).
# Both stocks re-pinned for the solar gain on vertical facades with SAP 2012's shading, frame and
# incidence factors (synthetic: residential +67%, office +30%; BAG fixture: residential +124%, office +15%).
# The BAG fixture and the real stock re-pinned after the full-stock rerun: the fixture is a new
# 2,000-pand sample of the rebuilt stock (scripts/build_bag_fixture.py).
# All three re-pinned for the EN ISO 13370 ground floor, against the old constant-ground floor
# (synthetic: residential +6.5%, office +2.6%; BAG fixture: residential +11.5%, office +3.1%; real stock +8.4%),
# then for its annual mean indoor temperature of 20 degC and the exposed perimeter (synthetic, still free-standing:
# residential +1.8%, office +0.6%; BAG fixture: residential +5.0%, office +0.9%; real stock +3.5%).
# The BAG fixture re-pinned for walls and windows on the exposed facade only (residential -26.7%, office -0.8%);
# the synthetic stock is free-standing and did not move. The real stock waits for the next full-stock rerun.
# The BAG fixture re-pinned for the PDOK roof read as height above the ground: 380 instead of 414 pands drop
# out, so the sample shares 1,265 of its 2,000 pands with the last one (residential -6.6%, office +0.6%; on the
# shared pands alone residential -1.8%, office -1.0%).
REFERENCE_SYNTHETIC_KWH = {"office": 45_088_505.82, "residential": 77_250_089.13}
REFERENCE_REAL_BAG_TOTAL_E_COOLING_KWH = 30_972_752.26
REFERENCE_BAG_SYNTHETIC_LABELS_KWH = {"office": 6_857_403.05, "residential": 10_885_307.44}

# Skip cleanly if the real parameter / weather inputs are not checked out.
REQUIRED_INPUTS = [
    PARAMETERS_TOML,
    PARAMETER_DIR / "parameters_building_type.csv",
    PARAMETER_DIR / "parameters_energy_class.csv",
    PARAMETER_DIR / "parameters_cooling_technology.csv",
    PARAMETER_DIR / "presence_load_factors.csv",
    PARAMETER_DIR / "raw_weather_data_2018_2022_HvH.csv",
]


def make_synthetic_stock(n: int = SAMPLE_SIZE, seed: int = SAMPLE_SEED) -> pd.DataFrame:
    """Build a deterministic stock of ``n`` buildings with all raw attributes the model reads."""
    rng = np.random.default_rng(seed)
    end_use = np.where(rng.random(n) < 0.9, "residential", "office")
    height_m = rng.uniform(6.0, 40.0, n)
    floors = np.maximum(1, np.round(height_m / 3.0)).astype(int)
    floor_area_ground_m2 = rng.uniform(50.0, 500.0, n)
    floor_area_total_m2 = floor_area_ground_m2 * floors
    width_m = np.sqrt(floor_area_ground_m2 / 2.0)
    construction_year = rng.integers(1900, 2021, n)
    energy_label_int = rng.integers(1, 13, n)  # labels 1-12 map to the four energy classes
    # A free-standing W x 2W rectangle whose long axis points along azimuth (0-180 deg): the long sides
    # face azimuth +-90 deg, the short ones azimuth and azimuth + 180, each binned to the nearest direction.
    azimuth = rng.uniform(0.0, 180.0, n)
    facades = np.zeros((n, len(SOLAR_DIRECTIONS)))
    for offset, side_m in ((0, width_m), (90, 2.0 * width_m), (180, width_m), (270, 2.0 * width_m)):
        sector = np.rint((azimuth + offset) / 45.0).astype(int) % len(SOLAR_DIRECTIONS)
        facades[np.arange(n), sector] += side_m * height_m
    return pd.DataFrame(
        {
            "end_use": end_use,
            "height_m": height_m,
            "construction_year": construction_year,
            "energy_label_int": energy_label_int,
            "floor_area_ground_m2": floor_area_ground_m2,
            "floor_area_total_m2": floor_area_total_m2,
            "number_of_residences": np.where(
                end_use == "residential",
                np.maximum(1, np.round(floor_area_total_m2 / 80.0)),
                0,
            ).astype(int),
            "volume_m3": floor_area_ground_m2 * height_m,
            "perimeter_exposed_m": 6.0 * width_m,
            **dict(zip(FACADE_EXPOSED_COLUMNS, facades.T, strict=True)),
        },
    )


def _load_sq_inputs(monkeypatch: pytest.MonkeyPatch) -> dict:
    """Read the real SQ parameters and the local backup weather (the KNMI API is forced to time out)."""

    def fake_post(*_args: object, **_kwargs: object) -> None:
        raise requests.exceptions.Timeout

    monkeypatch.setattr(requests, "post", fake_post)

    global_parameters = read_global_parameters(PARAMETERS_TOML, SCENARIO)
    global_parameters["weather_data_start_year"], global_parameters["weather_data_end_year"] = BACKUP_WEATHER_YEARS

    with pytest.warns(UserWarning, match="backup"):
        raw_weather_data = get_raw_weather_data(global_parameters)

    # Verify wind_speed_m_s column exists even on backup fallback (contract: column always present)
    assert "wind_speed_m_s" in raw_weather_data.columns

    return {
        "global_parameters": global_parameters,
        "building_type_parameters": read_parameter_specific_data(
            PARAMETER_DIR / "parameters_building_type.csv",
            SCENARIO,
        ),
        "energy_class_parameters": read_parameter_specific_data(
            PARAMETER_DIR / "parameters_energy_class.csv",
            SCENARIO,
        ),
        "cooling_technology_parameters": read_parameter_specific_data(
            PARAMETER_DIR / "parameters_cooling_technology.csv",
            SCENARIO,
        ),
        "raw_weather_data": raw_weather_data,
        "presence_load_factors_path": str(PARAMETER_DIR / "presence_load_factors.csv"),
    }


def _run_sq_total_cooling_demand(monkeypatch: pytest.MonkeyPatch, buildings: pd.DataFrame) -> pd.Series:
    """Run the full SQ pipeline on ``buildings`` (forcing the local weather backup); return E_cooling_kWh totals per end use."""
    inputs = _load_sq_inputs(monkeypatch)

    result, _impact_summary = run_CDM_model_for_SA(
        buildings,
        inputs["raw_weather_data"],
        inputs["global_parameters"],
        inputs["building_type_parameters"],
        inputs["energy_class_parameters"],
        inputs["cooling_technology_parameters"],
        inputs["presence_load_factors_path"],
    )
    return result.groupby("end_use")["E_cooling_kWh"].sum()


def _assert_within_tolerance(total_kwh: float, reference_kwh: float, tolerance: float = TOLERANCE) -> None:
    """Fail if ``total_kwh`` drifts from ``reference_kwh`` by more than ``tolerance``."""
    relative_change = abs(total_kwh - reference_kwh) / reference_kwh
    assert relative_change < tolerance, (
        f"Total SQ cooling demand {total_kwh:,.0f} kWh drifted {relative_change:.1%} "
        f"from the reference {reference_kwh:,.0f} kWh (tolerance {tolerance:.0%})."
    )


def _assert_end_uses_within_tolerance(totals: pd.Series, reference: dict[str, float]) -> None:
    """Fail if any end use's total drifts from its reference, or an end use appears or vanishes."""
    assert set(totals.index) == set(reference)
    for end_use, reference_kwh in reference.items():
        _assert_within_tolerance(totals[end_use], reference_kwh)


@pytest.mark.skipif(
    not all(path.exists() for path in REQUIRED_INPUTS),
    reason="real SQ parameter / weather inputs are not checked out",
)
def test_full_pipeline_sq_synthetic_stock(monkeypatch: pytest.MonkeyPatch) -> None:
    totals = _run_sq_total_cooling_demand(monkeypatch, make_synthetic_stock())
    _assert_end_uses_within_tolerance(totals, REFERENCE_SYNTHETIC_KWH)


@pytest.mark.skipif(
    not all(path.exists() for path in REQUIRED_INPUTS),
    reason="real SQ parameter / weather inputs are not checked out",
)
def test_hoisted_demand_stage_matches_monolithic_run(monkeypatch: pytest.MonkeyPatch) -> None:
    """The SA drivers hoist run_cooling_demand_stage out of the loop; that must match the whole model.

    Running the demand stage once and feeding it to run_impact_stage has to give exactly what
    run_CDM_model_for_SA gives, so hoisting it above an SA loop over cooling-technology variables
    does not change the result.
    """
    inputs = _load_sq_inputs(monkeypatch)
    buildings = make_synthetic_stock(n=500)

    combined, combined_summary = run_CDM_model_for_SA(
        buildings.copy(),
        inputs["raw_weather_data"],
        inputs["global_parameters"],
        inputs["building_type_parameters"],
        inputs["energy_class_parameters"],
        inputs["cooling_technology_parameters"],
        inputs["presence_load_factors_path"],
    )

    demand = run_cooling_demand_stage(
        buildings.copy(),
        inputs["raw_weather_data"],
        inputs["global_parameters"],
        inputs["building_type_parameters"],
        inputs["energy_class_parameters"],
        inputs["presence_load_factors_path"],
    )
    split, split_summary = run_impact_stage(
        demand,
        inputs["global_parameters"],
        inputs["building_type_parameters"],
        inputs["cooling_technology_parameters"],
    )

    assert split_summary == combined_summary
    pd.testing.assert_frame_equal(split[combined.columns], combined)


@pytest.mark.parametrize("weighted", [False, True])
def test_hourly_summary_matches_building_array_aggregation(monkeypatch: pytest.MonkeyPatch, weighted: bool) -> None:
    inputs = _load_sq_inputs(monkeypatch)
    parameters = inputs["global_parameters"]
    stock = make_synthetic_stock(n=7)
    stock["id_BAG"] = np.arange(len(stock))
    stock["status"] = "active"
    stock.index = [4, 8, 2, 1, 7, 9, 3]
    if weighted:
        stock["stock_weight"] = np.linspace(1.25, 4.25, len(stock))
    stock = add_parameters_to_buildings(
        stock,
        parameters,
        inputs["building_type_parameters"],
        inputs["energy_class_parameters"],
    )
    time_series = create_time_series(
        parameters,
        inputs["raw_weather_data"],
        inputs["presence_load_factors_path"],
    )
    monkeypatch.setattr("cdm.thermodynamic.MAX_CHUNK_CELLS", 2 * len(time_series["date"]))
    reference = calc_cooling_demand_metrics_for_df(stock.copy(), time_series, parameters, include_time_series=True)
    reference, _ = run_impact_stage(
        reference,
        parameters,
        inputs["building_type_parameters"],
        inputs["cooling_technology_parameters"],
    )
    scalar, hourly = summarize_hourly_flows(stock.copy(), time_series, parameters, workers=2)
    scalar, _ = run_impact_stage(
        scalar,
        parameters,
        inputs["building_type_parameters"],
        inputs["cooling_technology_parameters"],
    )
    assert scalar.columns.intersection(reference.filter(like="Q_").columns).empty
    pd.testing.assert_frame_equal(scalar, reference[scalar.columns], rtol=1e-8, atol=1e-8)
    expected_columns = [
        "Q_transmission_Wh",
        "Q_infiltration_Wh",
        "Q_ventilation_Wh",
        "Q_solar_radiation_Wh",
        "Q_internal_heat_Wh",
        "Q_cooling_demand_Wh",
    ]
    assert list(hourly.columns) == expected_columns
    assert set(hourly.index) == {"office", "residential"}

    for grouping, actual in (("end_use", hourly), ("status", hourly.sum().to_frame("active").T)):
        expected = aggregate_results(
            reference,
            parameters,
            groupby_columns=(grouping,),
            scale_with_building_stock=False,
            include_time_series=True,
        ).set_index(grouping)
        for group in expected.index:
            for column in expected_columns:
                # The reference sums float32 arrays, including flows of mixed sign.
                np.testing.assert_allclose(actual.loc[group, column], expected.loc[group, column], rtol=5e-7, atol=0.01)


@pytest.mark.parametrize("weighted", [False, True])
def test_sa_intensities_equal_paper_numbers_intensities(monkeypatch: pytest.MonkeyPatch, weighted: bool) -> None:
    """The SA baseline intensities are the floor-area-weighted ones paper_numbers.py reports from the stage CSV."""
    inputs = _load_sq_inputs(monkeypatch)
    stock = make_synthetic_stock(n=200)
    stock["id_BAG"] = np.arange(len(stock))  # aggregate_results counts it
    if weighted:
        stock["stock_weight"] = np.linspace(1.0, 5.0, len(stock))
    result, summary = run_CDM_model_for_SA(
        stock,
        inputs["raw_weather_data"],
        inputs["global_parameters"],
        inputs["building_type_parameters"],
        inputs["energy_class_parameters"],
        inputs["cooling_technology_parameters"],
        inputs["presence_load_factors_path"],
    )
    # The per-scenario CSV that paper_numbers.py reads is this aggregate.
    aggregated = aggregate_results(result, inputs["global_parameters"])
    cap = int(inputs["global_parameters"]["peak_cooling_percentile_cap"])
    sa = summary["impacts_per_floor_area"]

    expected = {
        "E_cooling_capped_at_percentile_kWh_m2": intensity(aggregated, f"E_cooling_capped_at_{cap}th_percentile_kWh"),
        "P_cooling_peak_percentile_W_m2": 1000 * intensity(aggregated, f"P_cooling_peak_{cap}th_percentile_kW"),
        "electricity_use_intensity_kWh_m2": intensity(aggregated, "electricity_use_kWh"),
        "GHG_emissions_intensity_kgCO2eq_m2": intensity(aggregated, "GHG_emissions_total_kgCO2eq"),
        "material_use_intensity_kg_m2": intensity(aggregated, "mass_cooling_equipment_kg"),
    }
    assert sa == pytest.approx(expected, rel=1e-6)


def test_coincident_peak_is_at_most_the_sum_of_building_peaks(monkeypatch: pytest.MonkeyPatch) -> None:
    inputs = _load_sq_inputs(monkeypatch)
    parameters = inputs["global_parameters"]
    stock = add_parameters_to_buildings(
        make_synthetic_stock(n=50),
        parameters,
        inputs["building_type_parameters"],
        inputs["energy_class_parameters"],
    )
    time_series = create_time_series(
        parameters,
        inputs["raw_weather_data"],
        inputs["presence_load_factors_path"],
    )
    scalar, hourly = summarize_hourly_flows(stock, time_series, parameters)

    city_hourly_Wh = np.sum(np.stack(hourly["Q_cooling_demand_Wh"].to_list()), axis=0)
    years = city_hourly_Wh.reshape(-1, 8760)
    expected_kW = years.max(axis=1).mean() / 1000
    coincident_kW = coincident_peak_kW(city_hourly_Wh)

    assert coincident_kW == pytest.approx(expected_kW, rel=1e-9)
    assert 0 < coincident_kW < scalar["P_cooling_peak_kW"].sum()


@pytest.mark.skipif(
    not all(path.exists() for path in REQUIRED_INPUTS),
    reason="real SQ parameter / weather inputs are not checked out",
)
@pytest.mark.parametrize("weighted", [False, True], ids=["full", "sample"])
def test_stage_city_demand_matches_the_hourly_flows(monkeypatch: pytest.MonkeyPatch, weighted: bool) -> None:
    inputs = _load_sq_inputs(monkeypatch)
    parameters = inputs["global_parameters"]
    stock = add_parameters_to_buildings(
        make_synthetic_stock(n=50),
        parameters,
        inputs["building_type_parameters"],
        inputs["energy_class_parameters"],
    )
    if weighted:
        stock["stock_weight"] = np.linspace(1.0, 5.0, len(stock))
    time_series = create_time_series(parameters, inputs["raw_weather_data"], inputs["presence_load_factors_path"])

    staged, city_Wh = cooling_metrics_with_city_demand(stock.copy(), time_series, parameters, workers=2)
    scalar = calc_cooling_demand_metrics_for_df(stock.copy(), time_series, parameters, workers=2)
    _, hourly = summarize_hourly_flows(stock.copy(), time_series, parameters, workers=2)

    # Same scalar path as the production stage; the hourly flows run flow by flow, so float32 rounding differs.
    pd.testing.assert_frame_equal(staged, scalar, check_exact=True)
    flows_Wh = np.sum(np.stack(hourly["Q_cooling_demand_Wh"].to_list()), axis=0)
    np.testing.assert_allclose(city_Wh, flows_Wh, rtol=1e-4, atol=1e-3 * flows_Wh.max())


@pytest.mark.skipif(
    not (REAL_BAG_GPKG.exists() and all(path.exists() for path in REQUIRED_INPUTS)),
    reason="real BAG GeoPackage is not checked out (gitignored Zenodo product)",
)
@pytest.mark.xfail(
    reason="pinned before the exposed facades; on the stock with them and the PDOK heights read above the ground the sample gives 25,833,604 kWh (-16.6%). "
    "Re-pin after the next full-stock rerun.",
    strict=True,
)
def test_full_pipeline_sq_real_bag_sample(monkeypatch: pytest.MonkeyPatch) -> None:
    stock = read_buildings(REAL_BAG_GPKG, REAL_BAG_LAYER)
    assert (stock["UHI_max_C"] != 1).any(), "every building has the 1 K fallback UHI_max_C"
    buildings = stock.sample(n=SAMPLE_SIZE, random_state=SAMPLE_SEED).reset_index(drop=True)
    totals = _run_sq_total_cooling_demand(monkeypatch, buildings)
    _assert_within_tolerance(totals.sum(), REFERENCE_REAL_BAG_TOTAL_E_COOLING_KWH, REAL_BAG_TOLERANCE)


def test_bag_fixture_contains_only_open_inputs() -> None:
    buildings = gpd.read_file(BAG_FIXTURE, layer="buildings")
    assert len(buildings) == BAG_FIXTURE_ROWS
    assert (buildings["height_m"] > 0).all()
    assert buildings["id_BAG"].notna().all()
    assert buildings.crs.to_epsg() == 28992
    assert set(buildings.columns) == {
        "id_BAG",
        "status",
        "construction_year",
        "height_m",
        "floor_area_ground_m2",
        "volume_m3",
        "end_use",
        "floor_area_total_m2",
        "number_of_residences",
        "UHI_max_C",
        "perimeter_exposed_m",
        *FACADE_EXPOSED_COLUMNS,
        "geometry",
    }
    assert buildings.geometry.is_valid.all()


def test_full_pipeline_sq_bag_with_synthetic_labels(monkeypatch: pytest.MonkeyPatch) -> None:
    """Real BAG/height/UHI inputs with independent synthetic labels; not a stock estimate."""
    buildings = gpd.read_file(BAG_FIXTURE, layer="buildings")
    buildings["end_use"] = buildings["end_use"].replace(
        {"woonfunctie": "residential", "kantoorfunctie": "office"},
    )
    # Cycle through labels in sorted BAG-id order without reading any EP-Online data.
    buildings["energy_label_int"] = np.arange(len(buildings)) % 12 + 1
    totals = _run_sq_total_cooling_demand(monkeypatch, buildings)
    # `just smoke` runs this test with -s, so a contributor sees the model's result.
    lines = [f"  {end_use:<12}{kwh / 1e6:8.2f} GWh/yr" for end_use, kwh in [*totals.items(), ("total", totals.sum())]]
    print(f"\nSQ cooling demand, {len(buildings):,}-building fixture, synthetic labels:", *lines, sep="\n")  # noqa: T201
    _assert_end_uses_within_tolerance(totals, REFERENCE_BAG_SYNTHETIC_LABELS_KWH)
