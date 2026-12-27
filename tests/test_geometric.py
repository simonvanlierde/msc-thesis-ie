"""Unit tests for the exposed facades and the window and wall areas built from them."""

import numpy as np
import pandas as pd
import pytest
from shapely import affinity
from shapely.geometry import MultiPolygon, Polygon, box

from cdm.directions import FACADE_EXPOSED_COLUMNS, SOLAR_DIRECTIONS
from cdm.facades import exposed_facades
from cdm.geometric import calc_window_and_wall_areas_vectorised
from cdm.thermodynamic import calc_Q_solar_radiation


def _sectors(**areas: float) -> list[float]:
    """Facade areas in SOLAR_DIRECTIONS order, from keyword areas such as N=60."""
    return [areas.get(direction, 0.0) for direction in SOLAR_DIRECTIONS]


def _reverse(geometry: Polygon | MultiPolygon) -> Polygon | MultiPolygon:
    """The same footprint with every ring walked the other way round."""
    if isinstance(geometry, MultiPolygon):
        return MultiPolygon([_reverse(part) for part in geometry.geoms])
    return Polygon(geometry.exterior.coords[::-1], [ring.coords[::-1] for ring in geometry.interiors])


L_SHAPE = Polygon([(0, 0), (20, 0), (20, 10), (10, 10), (10, 20), (0, 20)])
COURTYARD = Polygon(box(0, 0, 30, 30).exterior.coords, [box(10, 10, 20, 20).exterior.coords])

# Each case: footprints, ground elevations, heights, then per pand the expected facade areas (m2) per
# direction and the expected exposed perimeter (m). Every neighbour edge here ends on a vertex, so the
# expected areas are exact.
CASES = {
    "free-standing square": (
        [box(0, 0, 10, 10)],
        [0.0],
        [6.0],
        [(_sectors(N=60, E=60, S=60, W=60), 40.0)],
    ),
    # Long axis to the north-east: the long sides face north-west and south-east.
    "45 degree rectangle": (
        [affinity.rotate(box(0, 0, 20, 10), 45, origin=(0, 0))],
        [0.0],
        [3.0],
        [(_sectors(NE=30, SE=60, SW=30, NW=60), 60.0)],
    ),
    "terrace of three": (
        [box(0, 0, 6, 10), box(6, 0, 12, 10), box(12, 0, 18, 10)],
        [0.0, 0.0, 0.0],
        [9.0, 9.0, 9.0],
        [
            (_sectors(N=54, S=54, W=90), 22.0),
            (_sectors(N=54, S=54), 12.0),
            (_sectors(N=54, S=54, E=90), 22.0),
        ],
    ),
    "corner pand": (
        [box(0, 0, 10, 10), box(10, 0, 20, 10), box(0, 10, 10, 20)],
        [0.0, 0.0, 0.0],
        [6.0, 6.0, 6.0],
        [
            (_sectors(S=60, W=60), 20.0),
            (_sectors(N=60, E=60, S=60), 30.0),
            (_sectors(N=60, E=60, W=60), 30.0),
        ],
    ),
    # The tall pand keeps the 8 m above its 4 m neighbour; the low one has no wall on that side.
    "tall next to low": (
        [box(0, 0, 10, 10), box(10, 0, 20, 10)],
        [0.0, 0.0],
        [12.0, 4.0],
        [
            (_sectors(N=120, E=80, S=120, W=120), 30.0),
            (_sectors(N=40, E=40, S=40), 30.0),
        ],
    ),
    # Tops, not heights, decide: the low pand stands 1 m higher (top 5 m), so the tall one keeps 7 m.
    "neighbour on higher ground": (
        [box(0, 0, 10, 10), box(10, 0, 20, 10)],
        [0.0, 1.0],
        [12.0, 4.0],
        [
            (_sectors(N=120, E=70, S=120, W=120), 30.0),
            (_sectors(N=40, E=40, S=40), 30.0),
        ],
    ),
    # A polder pand (ground -3.4 m) by a shed whose top (-4 m) is below that ground: the wall keeps its full
    # height, since a neighbour covers only from our own ground up.
    "neighbour below our ground": (
        [box(0, 0, 10, 10), box(10, 0, 14, 4)],
        [-3.4, -5.0],
        [6.0, 1.0],
        [
            (_sectors(N=60, E=60, S=60, W=60), 36.0),
            (_sectors(N=4, E=4, S=4), 12.0),
        ],
    ),
    # The courtyard's walls face inwards: its north wall faces south, and so on.
    "courtyard": (
        [COURTYARD],
        [0.0],
        [6.0],
        [(_sectors(N=240, E=240, S=240, W=240), 160.0)],
    ),
    "L-shape": (
        [L_SHAPE],
        [0.0],
        [3.0],
        [(_sectors(N=60, E=60, S=60, W=60), 80.0)],
    ),
    "multipolygon": (
        [MultiPolygon([box(0, 0, 10, 10), box(20, 0, 25, 5)])],
        [0.0],
        [3.0],
        [(_sectors(N=45, E=45, S=45, W=45), 60.0)],
    ),
    # A (6 m), B (9 m) and C (3 m) meet at (10, 10): the corner takes the tallest neighbour, never a sum.
    "three pands at a corner": (
        [box(0, 0, 10, 10), box(10, 0, 20, 10), box(0, 10, 20, 20)],
        [0.0, 0.0, 0.0],
        [6.0, 9.0, 3.0],
        [
            (_sectors(N=30, S=60, W=60), 20.0),
            (_sectors(N=60, E=90, S=90, W=30), 20.0),
            (_sectors(N=60, E=30, W=30), 40.0),
        ],
    ),
    # A pand inside a taller block's courtyard has no outside wall; the block keeps 3 m above it.
    "fully enclosed": (
        [box(10, 10, 20, 20), COURTYARD],
        [0.0, 0.0],
        [6.0, 9.0],
        [
            (_sectors(), 0.0),
            (_sectors(N=300, E=300, S=300, W=300), 120.0),
        ],
    ),
}


@pytest.mark.parametrize("reverse_rings", [False, True], ids=["as given", "rings reversed"])
@pytest.mark.parametrize(("footprints", "ground", "height", "expected"), CASES.values(), ids=CASES.keys())
def test_exposed_facades(
    footprints: list,
    ground: list[float],
    height: list[float],
    expected: list[tuple[list[float], float]],
    *,
    reverse_rings: bool,
) -> None:
    if reverse_rings:  # the outward normal must not depend on how the source wound its rings
        footprints = [_reverse(footprint) for footprint in footprints]
    facades, perimeter = exposed_facades(np.array(footprints), np.array(ground), np.array(height))

    assert facades.shape == (len(footprints), len(SOLAR_DIRECTIONS))
    assert (facades >= 0).all()
    np.testing.assert_allclose(facades, [areas for areas, _ in expected], atol=1e-6)
    np.testing.assert_allclose(perimeter, [length for _, length in expected], atol=1e-6)


def test_a_neighbour_ending_mid_wall_is_within_one_percent() -> None:
    # B covers 3.3 m of A's 10 m east wall, so the cover ends between two sample points.
    facades, perimeter = exposed_facades(
        np.array([box(0, 0, 10, 10), box(10, 0, 17, 3.3)]),
        np.zeros(2),
        np.array([6.0, 6.0]),
    )
    np.testing.assert_allclose(facades[0].sum(), 6.0 * (40 - 3.3), rtol=0.01)
    np.testing.assert_allclose(perimeter[0], 40 - 3.3, rtol=0.01)


def test_exposed_perimeter_leaves_out_walls_shared_with_another_pand() -> None:
    # A and B share their 10 m side (B 5 cm off, as BAG outlines often are); C stands alone; D touches B at a corner only.
    footprints = np.array([box(0, 0, 10, 10), box(10.05, 0, 20, 10), box(40, 0, 50, 5), box(20.05, 10.05, 25, 15)])
    facades, perimeter = exposed_facades(footprints, np.zeros(4), np.full(4, 3.0))

    np.testing.assert_allclose(perimeter, [30.0, 29.9, 30.0, 19.8], atol=1e-6)
    # Walls of any height to a neighbour leave the floor perimeter: B is as tall as A, so A keeps no east wall.
    np.testing.assert_allclose(facades[0], _sectors(N=30, S=30, W=30), atol=1e-6)


@pytest.mark.parametrize(("ground", "height"), [(np.nan, 3.0), (0.0, np.inf), (0.0, -1.0)])
def test_exposed_facades_rejects_a_bad_elevation(ground: float, height: float) -> None:
    with pytest.raises(ValueError, match="finite"):
        exposed_facades(np.array([box(0, 0, 10, 10)]), np.array([ground]), np.array([height]))


def _stock(**areas: float) -> pd.DataFrame:
    return pd.DataFrame(
        [dict(zip(FACADE_EXPOSED_COLUMNS, _sectors(**areas), strict=True)) | {"f_wall": 0.7, "f_window": 0.3}],
    )


def test_window_and_wall_areas_split_the_exposed_facade() -> None:
    window_per_orientation, window_total, wall_total = calc_window_and_wall_areas_vectorised(_stock(S=100, E=50))

    np.testing.assert_allclose(window_per_orientation[0], _sectors(S=30, E=15))
    np.testing.assert_allclose(window_total, [45.0])
    np.testing.assert_allclose(wall_total, [105.0])


@pytest.mark.parametrize("bad_area", [-1.0, np.nan, np.inf])
def test_window_and_wall_areas_reject_a_bad_facade(bad_area: float) -> None:
    with pytest.raises(ValueError, match="facade"):
        calc_window_and_wall_areas_vectorised(_stock(S=bad_area))


@pytest.mark.parametrize(("areas", "lit"), [({"S": 100.0}, 30.0), ({"N": 100.0}, 0.0), ({}, 0.0)])
def test_exposed_facades_reach_the_solar_gain(areas: dict[str, float], lit: float) -> None:
    """Only the south facade's windows take the sun on a south-only sky; an enclosed pand takes none."""
    stock = _stock(**areas)
    (
        stock["window_area_per_orientation_m2"],
        stock["window_area_total_m2"],
        stock["wall_area_total_m2"],
    ) = calc_window_and_wall_areas_vectorised(stock)
    stock["g_window"] = 0.5
    sky = {f"P_sol_{d}_W_m2": np.full(2, 100.0 if d == "S" else 0.0) for d in SOLAR_DIRECTIONS}

    np.testing.assert_allclose(calc_Q_solar_radiation(stock, sky)[0], [0.5 * lit * 100.0] * 2, rtol=1e-6)
    assert stock["wall_area_total_m2"].iloc[0] == pytest.approx(0.7 * sum(areas.values()))


def test_a_terrace_front_wall_keeps_its_full_length_at_the_party_wall_corners() -> None:
    # The middle house's outline has short edges ending 0.1 m from each corner on the front and back;
    # the neighbours are within 0.15 m of those edges but stand beside the wall, not in front of it.
    middle = Polygon([(6, 0), (6.1, 0), (11.9, 0), (12, 0), (12, 10), (11.9, 10), (6.1, 10), (6, 10)])
    facades, perimeter = exposed_facades(
        np.array([box(0, 0, 6, 10), middle, box(12, 0, 18, 10)]),
        np.zeros(3),
        np.full(3, 9.0),
    )
    np.testing.assert_allclose(facades[1], _sectors(N=54, S=54), atol=1e-6)
    np.testing.assert_allclose(perimeter[1], 12.0, atol=1e-6)


@pytest.mark.parametrize(("gap", "east_wall"), [(-0.1, 0.0), (0.0, 0.0), (0.14, 0.0), (0.2, 60.0)])
def test_a_neighbour_covers_a_wall_up_to_the_tolerance_in_front_of_it(gap: float, east_wall: float) -> None:
    facades, _ = exposed_facades(np.array([box(0, 0, 10, 10), box(10 + gap, -5, 20, 15)]), np.zeros(2), np.full(2, 6.0))
    assert facades[0][SOLAR_DIRECTIONS.index("E")] == pytest.approx(east_wall)


RD_ORIGIN = (81234.567, 455678.91)  # a The Hague coordinate in RD New, where float rounding bites


@pytest.mark.parametrize("origin", [(0.0, 0.0), RD_ORIGIN], ids=["origin", "RD"])
def test_an_outline_coinciding_from_inside_never_covers_a_wall(origin: tuple[float, float]) -> None:
    # A nested pand shares three walls with its host from the inside, a flush annex two, a duplicate all four.
    # None covers the other's walls there; only the walls of the inner pand that lie inside its host are covered.
    nested = [box(0, 0, 20, 10), box(0, 0, 10, 10)]
    duplicate = [box(50, 0, 60, 10), box(50, 0, 60, 10)]
    annex = [box(100, 0, 110, 10), box(105, 0, 110, 5)]
    footprints = np.array([affinity.translate(f, *origin) for f in nested + duplicate + annex])
    facades, perimeter = exposed_facades(footprints, np.zeros(6), np.full(6, 6.0))

    np.testing.assert_allclose(
        facades,
        [
            _sectors(N=120, E=60, S=120, W=60),
            _sectors(N=60, S=60, W=60),
            _sectors(N=60, E=60, S=60, W=60),
            _sectors(N=60, E=60, S=60, W=60),
            _sectors(N=60, E=60, S=60, W=60),
            _sectors(E=30, S=30),
        ],
        atol=1e-6,
    )
    np.testing.assert_allclose(perimeter, [60.0, 30.0, 40.0, 40.0, 40.0, 10.0], atol=1e-6)


def _rotated(degrees_clockwise: float) -> np.ndarray:
    """Facades of a free-standing 10 m x 5 m box, 2 m tall, turned clockwise about its centre."""
    footprint = affinity.rotate(box(0, 0, 10, 5), -degrees_clockwise, origin="centroid")
    return exposed_facades(np.array([footprint]), np.zeros(1), np.full(1, 2.0))[0][0]


@pytest.mark.parametrize(
    ("turn", "expected"),
    [(10.0, _sectors(N=20, E=10, S=20, W=10)), (30.0, _sectors(NE=20, SE=10, SW=20, NW=10))],
    ids=["10 deg to N", "30 deg to NE"],
)
def test_a_wall_goes_to_the_nearest_direction(turn: float, expected: list[float]) -> None:
    np.testing.assert_allclose(_rotated(turn), expected, atol=1e-6)


@pytest.mark.parametrize("steps", range(1, 8))
def test_turning_by_whole_sectors_shifts_the_facades(steps: int) -> None:
    np.testing.assert_allclose(_rotated(17.0 + 45.0 * steps), np.roll(_rotated(17.0), steps), atol=1e-6)
