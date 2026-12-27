"""Building-stock preparation: one row per BAG pand, positive heights, each residence counted once."""

from __future__ import annotations

from typing import TYPE_CHECKING

import geopandas as gpd
import pytest
from shapely.geometry import Point, box

from scripts.gis.prepare_pdok_model_geodata import (
    _clip_to_boundary,
    _join_buildings_residences,
    _prepare_buildings,
    _prepare_residences,
)

if TYPE_CHECKING:
    from pathlib import Path

RD_NEW = "EPSG:28992"
NO_LOD22 = float("nan")


def _parts(
    *rows: tuple[str, tuple[float, float, float, float], float, float],
    ground: float = 5.0,
) -> gpd.GeoDataFrame:
    """3D Basisvoorziening rows: (pand id, footprint bounds, part roof height above ground, pand LoD2.2 volume).

    The tiles give the ground in m NAP and the roof percentiles in m above that ground. The default ground
    sits well above NAP 0, so code that reads the roof as NAP gets visibly wrong heights.
    """
    return gpd.GeoDataFrame(
        {
            "identificatie": [pand for pand, *_ in rows],
            "status": "Pand in gebruik",
            "oorspronkelijkbouwjaar": 1975,
            "rf_h_ground": ground,
            "rf_h_roof_70p": [height for _, _, height, _ in rows],
            "rf_volume_lod22": [volume for *_, volume in rows],
        },
        geometry=[box(*bounds) for _, bounds, _, _ in rows],
        crs=RD_NEW,
    )


def _vbos(*rows: tuple[float, float, float, str]) -> gpd.GeoDataFrame:
    """BAG verblijfsobjecten in use: (x, y, floor area, gebruiksdoel)."""
    return gpd.GeoDataFrame(
        {
            "id_BAG": [f"vbo{i}" for i in range(len(rows))],
            "floor_area_m2": [area for _, _, area, _ in rows],
            "status": "Verblijfsobject in gebruik",
            "end_use": [use for *_, use in rows],
            "energy_label_int": 7.0,
        },
        geometry=[Point(x, y) for x, y, _, _ in rows],
        crs=RD_NEW,
    )


CASES = {
    # Two adjacent parts of one pand, every VBO in the first part.
    "split parts": (
        _parts(("A", (0, 0, 10, 10), 6.0, 1800.0), ("A", (10, 0, 20, 10), 12.0, 1800.0)),
        _vbos((2, 2, 80.0, "woonfunctie"), (8, 8, 70.0, "woonfunctie")),
        {
            "A": {
                "floor_area_ground_m2": 200.0,
                "height_m": 9.0,
                "volume_m3": 1800.0,
                "facade_exposed_N_m2": 180.0,
                "facade_exposed_E_m2": 90.0,
                "facade_exposed_S_m2": 180.0,
                "facade_exposed_W_m2": 90.0,
                "perimeter_exposed_m": 60.0,
                "floor_area_total_m2": 150.0,
                "number_of_residences": 2,
            },
        },
    ),
    # B: a part with h <= 0 adds footprint but no volume. C: no valid part, height from the LoD2.2 volume.
    # D: no valid part and no LoD2.2 volume, dropped.
    "height <= 0": (
        _parts(
            ("B", (0, 0, 10, 10), -3.0, 600.0),
            ("B", (10, 0, 20, 10), 6.0, 600.0),
            ("C", (30, 0, 40, 10), 0.0, 300.0),
            ("D", (50, 0, 60, 10), -1.0, NO_LOD22),
        ),
        _vbos((15, 5, 60.0, "woonfunctie"), (35, 5, 60.0, "woonfunctie"), (55, 5, 60.0, "woonfunctie")),
        {
            "B": {"floor_area_ground_m2": 200.0, "height_m": 3.0, "volume_m3": 600.0},
            "C": {"height_m": 3.0, "volume_m3": 300.0},
            "D": None,
        },
    ),
    # Two different pands overlap; a VBO in the overlap belongs to the smaller one only.
    "overlapping footprints": (
        _parts(("E", (0, 0, 20, 20), 9.0, NO_LOD22), ("F", (15, 15, 25, 25), 6.0, NO_LOD22)),
        _vbos((5, 5, 100.0, "woonfunctie"), (17, 17, 50.0, "woonfunctie")),
        {
            "E": {"floor_area_total_m2": 100.0, "number_of_residences": 1},
            "F": {"floor_area_total_m2": 50.0, "number_of_residences": 1},
        },
    ),
    # A mixed-use VBO splits its floor area over its uses: 50 office, 50 + 60 residential.
    "mixed use": (
        _parts(("G", (0, 0, 10, 10), 6.0, NO_LOD22)),
        _vbos((2, 2, 100.0, "kantoorfunctie,woonfunctie"), (8, 8, 60.0, "woonfunctie")),
        {"G": {"end_use": "woonfunctie", "floor_area_total_m2": 160.0, "number_of_residences": 2}},
    ),
    # A 50/50 shop and dwelling tie goes to the dwelling.
    "use tie": (
        _parts(("I", (0, 0, 10, 10), 6.0, NO_LOD22)),
        _vbos((5, 5, 80.0, "winkelfunctie,woonfunctie")),
        {"I": {"end_use": "woonfunctie", "floor_area_total_m2": 80.0, "number_of_residences": 1}},
    ),
    # A shop is floor area but not a dwelling.
    "shop VBO": (
        _parts(("H", (0, 0, 10, 10), 6.0, NO_LOD22)),
        _vbos(
            (1, 1, 70.0, "woonfunctie"),
            (3, 3, 70.0, "woonfunctie"),
            (5, 5, 70.0, "woonfunctie"),
            (7, 7, 90.0, "winkelfunctie"),
        ),
        {"H": {"end_use": "woonfunctie", "floor_area_total_m2": 300.0, "number_of_residences": 3}},
    ),
}


@pytest.mark.parametrize(("parts", "vbos", "expected"), CASES.values(), ids=CASES.keys())
def test_prepared_stock(parts: gpd.GeoDataFrame, vbos: gpd.GeoDataFrame, expected: dict) -> None:
    prepared = _join_buildings_residences(_prepare_buildings(parts), vbos)

    # Invariants for every case: one row per pand, a positive envelope, every VBO counted once.
    assert prepared["id_BAG"].is_unique
    assert (prepared["height_m"] > 0).all()
    assert (prepared["volume_m3"] > 0).all()
    housed = vbos[vbos.within(prepared.union_all())]
    assert prepared["floor_area_total_m2"].sum() == pytest.approx(housed["floor_area_m2"].sum())
    assert prepared["number_of_residences"].sum() == housed["end_use"].str.contains("woonfunctie").sum()
    assert not prepared["end_use"].str.contains(",", na=False).any()

    rows = prepared.set_index("id_BAG")
    for pand, columns in expected.items():
        if columns is None:
            assert pand not in rows.index
            continue
        actual = rows.loc[pand, list(columns)].to_dict()
        assert actual == pytest.approx(columns)


@pytest.mark.parametrize("ground", [-3.4, 0.0, 0.9, 8.76], ids=["polder", "NAP", "city median", "dune"])
def test_height_does_not_depend_on_ground_level(ground: float) -> None:
    # Pand 0518100000212457 in the 2025 tiles: parts at 9.77 and 3.61 m above a ground of 8.76 m NAP.
    parts = _parts(("A", (0, 0, 10, 7.646), 9.77, NO_LOD22), ("A", (10, 0, 11, 6.70), 3.61, NO_LOD22), ground=ground)

    row = _prepare_buildings(parts).set_index("id_BAG").loc["A"]

    expected_height = (76.46 * 9.77 + 6.70 * 3.61) / (76.46 + 6.70)
    assert row["height_m"] == pytest.approx(expected_height, rel=1e-3)
    assert row["ground_elevation_m"] == pytest.approx(ground)
    assert row["roof_elevation_m"] == pytest.approx(ground + expected_height, rel=1e-3)


@pytest.mark.parametrize("ground", [0.9, 8.76], ids=["city median", "dune"])
def test_roof_heights_in_nap_stop_the_prep(ground: float) -> None:
    # The same two pands with matching LoD2.2 volumes; a release in m NAP would add the ground to each roof.
    above_ground = [("A", (0, 0, 10, 10), 6.0, 600.0), ("B", (20, 0, 30, 10), 9.0, 900.0)]
    in_nap = [(pand, bounds, height + ground, volume) for pand, bounds, height, volume in above_ground]

    assert len(_prepare_buildings(_parts(*above_ground, ground=ground))) == 2
    with pytest.raises(ValueError, match="NAP"):
        _prepare_buildings(_parts(*in_nap, ground=ground))


def test_a_pand_without_ground_names_itself() -> None:
    parts = _parts(("A", (0, 0, 10, 10), 6.0, NO_LOD22), ("B", (20, 0, 30, 10), 6.0, NO_LOD22))
    parts.loc[parts["identificatie"] == "B", "rf_h_ground"] = float("nan")

    with pytest.raises(ValueError, match=r"1 pands have no finite ground elevation .*\['B'\]"):
        _prepare_buildings(parts)


def test_clip_keeps_a_pand_on_the_boundary_whole() -> None:
    parts = _parts(("A", (0, 0, 10, 10), 6.0, NO_LOD22), ("A", (10, 0, 20, 10), 6.0, NO_LOD22))
    boundary = gpd.GeoDataFrame(geometry=[box(-5, -5, 12, 15)], crs=RD_NEW)

    assert len(_clip_to_boundary(parts, boundary)) == len(parts)


def _label_inputs(tmp_path: Path, label_rows: str) -> tuple[Path, Path]:
    residences = tmp_path / "vbo.gpkg"
    gpd.GeoDataFrame(
        {
            "identificatie": ["vbo1", "vbo2"],
            "oppervlakte": [80.0, 60.0],
            "gebruiksdoel": "woonfunctie",
            "status": "Verblijfsobject in gebruik",
        },
        geometry=[Point(2, 2), Point(8, 8)],
        crs=RD_NEW,
    ).to_file(residences)
    labels = tmp_path / "labels.csv"
    labels.write_text(
        "PublicatieDatum;01-12-2026\nLaatstVerwerkteMutatievolgnummer;1\n"
        "Registratiedatum;Opnamedatum;BAGVerblijfsobjectID;Energieklasse\n" + label_rows,
    )
    return residences, labels


# Rows per residence: an older label, the latest registration, a same-day pair (vbo2: the later recorded
# wins; vbo1's two latest tie on both dates and the better class wins, whichever comes first).
LABEL_ROWS = {
    "file order": "20240105;20240101;vbo1;G\n20240105;20240101;vbo1;A\n20210301;20210301;vbo1;C\n"
    "20200101;20191201;vbo2;B\n20200101;20191215;vbo2;D\n;;vbo2;\n",
    "reversed": "20200101;20191215;vbo2;D\n20200101;20191201;vbo2;B\n20210301;20210301;vbo1;C\n"
    "20240105;20240101;vbo1;A\n20240105;20240101;vbo1;G\n",
}


@pytest.mark.parametrize("rows", LABEL_ROWS.values(), ids=LABEL_ROWS.keys())
def test_a_residence_with_several_labels_keeps_the_latest(tmp_path: Path, rows: str) -> None:
    prepared = _prepare_residences(*_label_inputs(tmp_path, rows)).set_index("id_BAG")

    assert prepared.index.is_unique
    assert prepared["energy_label_int"].to_dict() == {"vbo1": 6, "vbo2": 9}


def test_a_label_date_in_another_format_stops_the_prep(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="05-01-2024"):
        _prepare_residences(*_label_inputs(tmp_path, "05-01-2024;20240101;vbo1;A\n"))


def test_a_pand_on_the_boundary_keeps_its_wall_to_a_pand_outside_the_city() -> None:
    # A sits in the city, B just outside it against A's east wall; the stock prep never sees B.
    parts = _parts(("A", (0, 0, 10, 10), 6.0, NO_LOD22), ("B", (10, 0, 20, 10), 6.0, NO_LOD22))
    boundary = gpd.GeoDataFrame(geometry=[box(-5, -5, 10, 15)], crs=RD_NEW)

    prepared = _prepare_buildings(_clip_to_boundary(parts, boundary)).set_index("id_BAG")

    assert list(prepared.index) == ["A"]
    assert prepared.loc["A", "facade_exposed_E_m2"] == pytest.approx(60.0)
    assert prepared.loc["A", "perimeter_exposed_m"] == pytest.approx(40.0)
