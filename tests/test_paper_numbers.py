"""Unit checks for scripts/paper_numbers.py that need no Snakemake run."""

from pathlib import Path

import pandas as pd
import pytest

from scripts.paper_numbers import SCENARIOS, collect, coverage_floor_area_share, load


def test_coverage_share_divides_modelled_by_all_residential_and_office_floor_area(stock_gpkg: Path) -> None:
    # Modelled: the labelled, in-use homes (100) and offices (20); in scope: every home and office (200).
    assert coverage_floor_area_share(stock_gpkg, "BAG_buildings_full") == pytest.approx(0.6)


def test_collect_reads_the_configured_cap(tmp_path: Path) -> None:
    """Results built with another cap name their columns after it; collect must not assume 98."""
    reference = Path(__file__).parents[1] / "data/output"
    for scenario in SCENARIOS:
        frame = pd.read_csv(reference / f"CDM_results_{scenario}_full.csv")
        frame.columns = frame.columns.str.replace("_98th_", "_95th_")
        frame.to_csv(tmp_path / f"CDM_results_{scenario}_full.csv", index=False)

    status_quo = collect(load(tmp_path), cap=95, coverage=0.5, coincident_peak=1.0)["status_quo"]

    assert status_quo["peak_cooling_percentile_cap"] == 95
    assert status_quo["sum_of_building_peaks_capped_kW"] < status_quo["sum_of_building_peaks_kW"]
    assert status_quo["coverage_floor_area_share"] == 0.5
