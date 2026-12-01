"""Smoke test: the paper figure script runs end to end on the committed reference results."""

from __future__ import annotations

import shutil
import sys
from pathlib import Path
from typing import TYPE_CHECKING

import matplotlib as mpl

mpl.use("Agg")  # headless: the script saves figures only

import pandas as pd
import pyogrio

from scripts import make_paper_figures

if TYPE_CHECKING:
    import pytest

REFERENCE_RESULTS_DIR = Path(__file__).resolve().parent.parent / "data" / "output"


def test_make_paper_figures_writes_all_figures(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    shutil.copy(REFERENCE_RESULTS_DIR / "CDM_results_SQ_full.csv", tmp_path)
    # The per-building GeoPackage is not committed; the archetype rows stand in for buildings in F5.
    stand_in = pd.read_csv(tmp_path / "CDM_results_SQ_full.csv")[
        ["building_type", "E_cooling_kWh", "floor_area_total_m2"]
    ]
    (tmp_path / "geodata").mkdir()
    pyogrio.write_dataframe(
        stand_in,
        tmp_path / "geodata" / "buildings_with_CDM_results_SQ_full.gpkg",
        layer="buildings_with_CDM_results_SQ_full",
        driver="GPKG",
    )
    figures_dir = tmp_path / "figures"
    monkeypatch.setattr(
        sys,
        "argv",
        ["make_paper_figures.py", "--input-dir", str(tmp_path), "--figures-dir", str(figures_dir)],
    )

    make_paper_figures.main()

    for name in ("F1_pipeline_schematic.png", "F2_contribution_by_type.png", "F5_intensity_distribution.png"):
        assert (figures_dir / name).stat().st_size > 0
