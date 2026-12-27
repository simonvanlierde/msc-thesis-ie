"""Building envelope geometry: the exposed facade per compass direction and the window and wall areas on it.

@author: Simon van Lierde
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import shapely

from cdm.constants import FACADE_EXPOSED_COLUMNS, SOLAR_DIRECTIONS

if TYPE_CHECKING:
    import pandas as pd

# Footprint edges closer than this to another pand count as shared walls (BAG outlines of adjoining
# pands meet within a few centimetres; 0.15 m also bridges a thin expansion joint).
SHARED_WALL_TOLERANCE_M = 0.15
# Edges are sampled at the midpoints of pieces at most this long. Where a neighbour's wall ends
# mid-edge, the covered length is off by at most half a piece.
FACADE_SAMPLE_STEP_M = 0.5
# Sample points per STRtree query, which bounds the memory of the point geometries and the hit pairs.
_QUERY_CHUNK = 2_000_000
_SECTOR_DEG = 360 / len(SOLAR_DIRECTIONS)


def exposed_facades(
    footprints: np.ndarray,
    ground_m: np.ndarray,
    height_m: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Exposed facade area per compass direction and exposed floor perimeter of each footprint.

    Every edge of every ring (outer rings and courtyards, every part of a MultiPolygon) is a wall
    facing its outward normal, binned into the nearest of the eight ``SOLAR_DIRECTIONS``. Along the
    edge, the wall is exposed above the tallest other footprint up to ``SHARED_WALL_TOLERANCE_M`` in
    front of it (a footprint beside the wall, past a corner, does not cover it):
    ``clip(top_i - max(ground_i, top_j), 0, height_i)`` with ``top = ground + height``, and over its
    full height where no other footprint is there. Walls to neighbours are adiabatic, so a party
    wall adds no area. A footprint missing from ``footprints`` (a pand outside the city) is no neighbour.

    Args:
        footprints: Polygon or MultiPolygon footprints in a metric CRS, one per building.
        ground_m: Ground elevation per building (m).
        height_m: Height above the ground per building (m), positive.

    Returns:
        The exposed facade area (m2), shape (n, 8) in ``SOLAR_DIRECTIONS`` order, and the exposed
        perimeter (m): the outline length with no other footprint in front of it (EN ISO 13370).
    """
    ground_m = np.asarray(ground_m, dtype=float)
    height_m = np.asarray(height_m, dtype=float)
    if not (np.isfinite(ground_m).all() and np.isfinite(height_m).all() and (height_m > 0).all()):
        msg = "Ground elevations must be finite and heights finite and positive"
        raise ValueError(msg)
    top_m = ground_m + height_m

    # Exterior rings counter-clockwise, holes clockwise: the solid lies left of every edge, so the
    # outward normal of an edge (dx, dy) is (dy, -dx), into the street or into the courtyard.
    footprints = shapely.orient_polygons(np.asarray(footprints))
    parts, part_owner = shapely.get_parts(footprints, return_index=True)
    rings, ring_part = shapely.get_rings(parts, return_index=True)
    coords, vertex_ring = shapely.get_coordinates(rings, return_index=True)
    is_edge = vertex_ring[1:] == vertex_ring[:-1]
    start = coords[:-1][is_edge]
    delta = np.diff(coords, axis=0)[is_edge]
    edge_owner = part_owner[ring_part[vertex_ring[:-1][is_edge]]]
    length = np.hypot(delta[:, 0], delta[:, 1])
    # Repeated vertices give zero-length edges, which have no normal and no area.
    keep = length > 0
    start, delta, edge_owner, length = start[keep], delta[keep], edge_owner[keep], length[keep]
    # Azimuth of the normal, clockwise from north: atan2(nx, ny) with (nx, ny) = (dy, -dx).
    azimuth = np.degrees(np.arctan2(delta[:, 1], -delta[:, 0])) % 360
    sector = np.rint(azimuth / _SECTOR_DEG).astype(np.int64) % len(SOLAR_DIRECTIONS)

    pieces = np.maximum(np.ceil(length / FACADE_SAMPLE_STEP_M), 1).astype(np.int64)
    sample_edge = np.repeat(np.arange(len(length)), pieces)
    first_sample = np.cumsum(pieces) - pieces
    fraction = (np.arange(len(sample_edge)) - first_sample[sample_edge] + 0.5) / pieces[sample_edge]
    # Each sample sits half the tolerance in front of the wall, along its outward normal, and a neighbour
    # covers it within half the tolerance. A neighbour in front of the wall (a gap up to the tolerance,
    # or overlapping) covers the wall; one beside it, past a party-wall corner, does not. Sampled on the
    # wall itself, that neighbour's band would take up to 0.15 m off each end of a terrace house's front.
    outward = np.column_stack([delta[:, 1], -delta[:, 0]]) / length[:, None]
    sample_xy = (
        start[sample_edge] + fraction[:, None] * delta[sample_edge] + SHARED_WALL_TOLERANCE_M / 2 * outward[sample_edge]
    )
    sample_owner = edge_owner[sample_edge]

    tree = shapely.STRtree(footprints)
    neighbour_top = np.full(len(sample_edge), -np.inf)
    for begin in range(0, len(sample_edge), _QUERY_CHUNK):
        points = shapely.points(sample_xy[begin : begin + _QUERY_CHUNK])
        hit, other = tree.query(points, predicate="dwithin", distance=SHARED_WALL_TOLERANCE_M / 2)
        hit += begin
        neighbour = other != sample_owner[hit]
        # Neighbours whose bands overlap at a corner: the tallest one decides, so nothing is subtracted twice.
        np.maximum.at(neighbour_top, hit[neighbour], top_m[other[neighbour]])

    piece_length = (length / pieces)[sample_edge]
    exposed_height = np.clip(
        top_m[sample_owner] - np.maximum(ground_m[sample_owner], neighbour_top),
        0.0,
        height_m[sample_owner],
    )
    n, n_sectors = len(footprints), len(SOLAR_DIRECTIONS)
    facades = np.bincount(
        sample_owner * n_sectors + sector[sample_edge],
        weights=piece_length * exposed_height,
        minlength=n * n_sectors,
    ).reshape(n, n_sectors)
    perimeter = np.bincount(sample_owner, weights=piece_length * np.isneginf(neighbour_top), minlength=n)
    return facades, perimeter


def calc_window_and_wall_areas_vectorised(buildings: pd.DataFrame) -> tuple[list[np.ndarray], np.ndarray, np.ndarray]:
    """Window area per compass direction, total window area and total wall area of each building (m2).

    Splits each building's exposed facade (``FACADE_EXPOSED_COLUMNS``, from the stock prep) into
    ``f_window`` windows and ``f_wall`` opaque wall. Returns one length-8 array of window areas per
    building, in ``SOLAR_DIRECTIONS`` order, and the two totals as arrays aligned to ``buildings``.
    """
    facade_area = buildings[list(FACADE_EXPOSED_COLUMNS)].to_numpy(dtype=float)
    # A negative or missing facade would turn into a heat sink or poison the stock totals.
    if not (np.isfinite(facade_area) & (facade_area >= 0)).all():
        msg = "Exposed facade areas should be finite and non-negative"
        raise ValueError(msg)

    window_area_per_orientation = facade_area * buildings["f_window"].to_numpy()[:, None]
    wall_area_total = facade_area.sum(axis=1) * buildings["f_wall"].to_numpy()
    window_area_total = window_area_per_orientation.sum(axis=1)

    return list(window_area_per_orientation), window_area_total, wall_area_total
