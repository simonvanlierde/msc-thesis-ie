from __future__ import annotations

from typing import TYPE_CHECKING

import geopandas as gpd
from shapely.geometry import box

from scripts import build_bag_fixture
from scripts.build_dataset_release import FIELDS, sha256

if TYPE_CHECKING:
    from pathlib import Path

    import pytest


def test_fixture_samples_in_use_homes_and_offices_without_labels(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    n = 12
    source = tmp_path / "stock.gpkg"
    stock = gpd.GeoDataFrame(
        {
            **{field: [1.0] * n for field in FIELDS},
            "id_BAG": [f"{i:04d}" for i in reversed(range(n))],
            "status": ["Pand in gebruik"] * (n - 1) + ["Bouw gestart"],
            "end_use": ["woonfunctie", "kantoorfunctie", "winkelfunctie"] * (n // 3),
            "energy_label": "A",
        },
        geometry=[box(i, 0, i + 1, 1) for i in range(n)],
        crs="EPSG:28992",
    )
    stock.to_file(source, layer="BAG_buildings_full")
    monkeypatch.setattr(build_bag_fixture, "SAMPLE_ROWS", 4)

    fixture = build_bag_fixture.build_fixture(source, "BAG_buildings_full", tmp_path / "bag.gpkg")

    assert len(fixture) == 4
    assert "energy_label" not in fixture.columns
    assert set(fixture["end_use"]) <= {"woonfunctie", "kantoorfunctie"}
    assert (fixture["status"] == "Pand in gebruik").all()
    assert fixture["id_BAG"].is_monotonic_increasing
    written = gpd.read_file(tmp_path / "bag.gpkg", layer="buildings")
    assert written["id_BAG"].tolist() == fixture["id_BAG"].tolist()

    build_bag_fixture.build_fixture(source, "BAG_buildings_full", tmp_path / "again.gpkg")
    assert sha256(tmp_path / "again.gpkg") == sha256(tmp_path / "bag.gpkg")


def test_committed_fixture_holds_only_open_inputs() -> None:
    columns = gpd.read_file("tests/fixtures/bag_2000.gpkg", layer="buildings").columns
    assert list(columns) == [*FIELDS, "geometry"]
