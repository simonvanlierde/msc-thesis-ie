"""Check shared percentile metrics against the scalar thermal model."""

import tracemalloc
from unittest.mock import patch

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest

from cdm.constants import HOURS_PER_YEAR
from cdm.sensitivity_analysis import run_cooling_demand_stage
from cdm.thermodynamic import ACCUM_DTYPE, FLOW_DTYPE, calc_cooling_demand_percentile, iter_cooling_demand_by_cap
from tests.test_integration import BAG_FIXTURE, _load_sq_inputs


def _numpy_cap(
    demand: np.ndarray,
    n_percentile: float,
    include_time_series: bool = False,
) -> tuple[None, np.ndarray, None, np.ndarray]:
    """The scalar cap as np.percentile and a full-size np.minimum compute it."""
    assert not include_time_series
    years = demand.reshape(*demand.shape[:-1], -1, HOURS_PER_YEAR)
    peak = np.percentile(years, n_percentile, axis=-1)
    energy = np.minimum(years, peak[..., np.newaxis]).sum(axis=-1, dtype=ACCUM_DTYPE)
    return None, peak.mean(axis=-1, dtype=ACCUM_DTYPE) / 1000, None, energy.mean(axis=-1) / 1000


def _demand_with_nans() -> np.ndarray:
    hours = np.linspace(0, 3500, HOURS_PER_YEAR, dtype=FLOW_DTYPE)
    years = np.stack([hours**2, hours[::-1] + 800]).reshape(-1)
    demand = np.stack([years, np.floor(years / 1000), years[::-1], years / 70, years])
    demand[2, HOURS_PER_YEAR + 3] = np.nan  # a low hour, below every cap
    demand[4, 5] = np.nan  # the year's peak hour
    return demand


@pytest.mark.parametrize("cap", [0, 0.5, 50, 98, 99.99, 100])
def test_partitioned_cap_matches_numpy_percentile(cap: float) -> None:
    demand = _demand_with_nans()
    _, expected_peak, _, expected_energy = _numpy_cap(demand.copy(), cap)
    _, peak, _, energy = calc_cooling_demand_percentile(demand.copy(), cap)
    np.testing.assert_array_equal(peak, expected_peak, strict=True)
    # Summing the kept hours and the capped hours apart changes the order of the float64 additions.
    np.testing.assert_allclose(energy, expected_energy, rtol=1e-14, atol=1e-12, strict=True)


def test_scalar_cap_allocates_no_hourly_copy() -> None:
    demand = np.random.default_rng(42).random((64, 2 * HOURS_PER_YEAR), dtype=FLOW_DTYPE)
    tracemalloc.start()
    try:
        calc_cooling_demand_percentile(demand, 98)
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak_bytes < demand.nbytes / 4


def test_partitioned_cap_is_bitwise_equal_on_bag_fixture(monkeypatch: pytest.MonkeyPatch) -> None:
    """All four metrics on the committed stock and five backup weather years, with no tolerance."""
    inputs = _load_sq_inputs(monkeypatch)
    buildings = gpd.read_file(BAG_FIXTURE, layer="buildings")
    buildings["end_use"] = buildings["end_use"].replace({"woonfunctie": "residential", "kantoorfunctie": "office"})
    buildings["energy_label_int"] = np.arange(len(buildings)) % 12 + 1

    def demand_stage() -> pd.DataFrame:
        return run_cooling_demand_stage(
            buildings.copy(),
            inputs["raw_weather_data"],
            inputs["global_parameters"],
            inputs["building_type_parameters"],
            inputs["energy_class_parameters"],
            inputs["multi_directional_solar_radiation_fractions_path"],
            inputs["presence_load_factors_path"],
        )

    actual = demand_stage()
    monkeypatch.setattr("cdm.thermodynamic.calc_cooling_demand_percentile", _numpy_cap)
    expected = demand_stage()
    cap = int(inputs["global_parameters"]["peak_cooling_percentile_cap"])
    metrics = [
        "E_cooling_kWh",
        "P_cooling_peak_kW",
        f"E_cooling_capped_at_{cap}th_percentile_kWh",
        f"P_cooling_peak_{cap}th_percentile_kW",
    ]
    assert actual[metrics].notna().all().all()
    pd.testing.assert_frame_equal(actual, expected, check_exact=True)


def test_percentile_sweep_matches_scalar_caps_across_years_and_chunks(monkeypatch: pytest.MonkeyPatch) -> None:
    hours = np.linspace(0, 3500, HOURS_PER_YEAR, dtype=FLOW_DTYPE)
    years = np.stack([hours**2, hours[::-1] + 800]).reshape(-1)
    demand = np.stack([years, np.floor(years / 1000), years[::-1], years / 70])
    demand[2, HOURS_PER_YEAR + 3] = np.nan
    buildings = pd.DataFrame({"row": range(len(demand)), "floor_area_total_m2": 100}, index=[5, 2, 8, 1])
    caps = (98, 0, 50, 100, 80, 98, 99)
    expected = [calc_cooling_demand_percentile(demand.copy(), cap) for cap in caps]

    def scalar_demand(chunk: pd.DataFrame, *_inputs: object) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        flow = demand[chunk["row"].to_numpy()]
        zero = np.zeros(len(chunk))
        return flow, zero, zero

    monkeypatch.setattr("cdm.thermodynamic._calculate_scalar_demand", scalar_demand)
    monkeypatch.setattr("cdm.thermodynamic.MAX_CHUNK_CELLS", 2 * demand.shape[-1])
    series = {"T_outdoor_minus_indoor_C": np.zeros(demand.shape[-1], dtype=FLOW_DTYPE)}
    with patch("cdm.thermodynamic.calc_cooling_demand_percentile", wraps=calc_cooling_demand_percentile) as scalar:
        actual = list(iter_cooling_demand_by_cap(buildings, series, {}, caps, workers=2))

    scalar.assert_not_called()
    assert tuple(cap for cap, _ in actual) == caps
    for (cap, metrics), (_, peak, _, energy) in zip(actual, expected, strict=True):
        pd.testing.assert_index_equal(metrics.index, buildings.index)
        np.testing.assert_allclose(metrics[f"P_cooling_peak_{cap}th_percentile_kW"], peak, rtol=0, atol=0, strict=True)
        # Sorting and summing disjoint ranges changes the order of the float64 additions.
        np.testing.assert_allclose(
            metrics[f"E_cooling_capped_at_{cap}th_percentile_kWh"],
            energy,
            rtol=1e-14,
            atol=1e-12,
            strict=True,
        )
