"""Check shared percentile metrics against the scalar thermal model."""

from typing import TYPE_CHECKING
from unittest.mock import patch

import numpy as np
import pandas as pd

from cdm.constants import HOURS_PER_YEAR
from cdm.thermodynamic import FLOW_DTYPE, calc_cooling_demand_percentile, iter_cooling_demand_by_cap

if TYPE_CHECKING:
    import pytest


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
