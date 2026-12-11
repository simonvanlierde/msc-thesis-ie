"""Aggregate chronological thermal flows for notebook figures."""

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from cdm.constants import HOURS_PER_YEAR
from cdm.thermodynamic import ACCUM_DTYPE, _map_building_chunks, calc_cooling_demand_metrics_for_chunk

if TYPE_CHECKING:
    from collections.abc import Hashable

type _HourlyTotals = dict[Hashable, dict[str, np.ndarray]]


def summarize_hourly_flows(
    buildings: pd.DataFrame,
    time_series: dict[str, np.ndarray],
    global_parameters: dict[str, float],
    *,
    workers: int | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Add scalar cooling metrics and return stock-weighted hourly Wh by end use."""
    totals: _HourlyTotals = {}
    metrics = []

    def calculate_chunk(
        chunk: pd.DataFrame,
        prepared_time_series: dict[str, np.ndarray],
    ) -> tuple[pd.DataFrame, _HourlyTotals]:
        chunk_totals: _HourlyTotals = {}

        def sum_hourly(hourly: dict[str, np.ndarray]) -> None:
            weights = chunk["stock_weight"].to_numpy(dtype=ACCUM_DTYPE) if "stock_weight" in chunk else None
            for end_use, rows in chunk.groupby("end_use", sort=False).indices.items():
                chunk_totals[end_use] = {
                    name: (
                        values[rows].sum(axis=0, dtype=ACCUM_DTYPE)
                        if weights is None
                        else np.einsum("i,ij->j", weights[rows], values[rows], dtype=ACCUM_DTYPE)
                    )
                    for name, values in hourly.items()
                }

        scalars = calc_cooling_demand_metrics_for_chunk(
            chunk,
            prepared_time_series,
            global_parameters,
            hourly_consumer=sum_hourly,
        )
        return scalars, chunk_totals

    for scalars, chunk_totals in _map_building_chunks(buildings, time_series, calculate_chunk, workers):
        metrics.append(scalars)
        for end_use, streams in chunk_totals.items():
            if end_use not in totals:
                totals[end_use] = streams
                continue
            for name, hourly in streams.items():
                totals[end_use][name] += hourly

    combined = pd.concat(metrics)
    buildings[combined.columns] = combined
    hourly_by_end_use = pd.DataFrame.from_dict(totals, orient="index").rename_axis("end_use").sort_index()
    return buildings, hourly_by_end_use


def coincident_peak_kW(hourly_by_end_use: pd.DataFrame) -> float:
    """The city's coincident cooling peak: the highest hour of the summed demand, averaged over the years.

    Same yearly basis as each building's ``P_cooling_peak_kW``, so it never exceeds their sum,
    which counts every building at its own peak hour. It is not scaled for stock growth, while
    ``aggregate_results`` scales ``P_cooling_peak_kW`` for the future scenarios: compare the two
    for SQ only.

    Args:
        hourly_by_end_use: ``summarize_hourly_flows``'s second return value.
    """
    city_Wh = np.sum(np.stack(hourly_by_end_use["Q_cooling_demand_Wh"].to_list()), axis=0, dtype=ACCUM_DTYPE)
    return float(city_Wh.reshape(-1, HOURS_PER_YEAR).max(axis=1).mean() / 1000)
