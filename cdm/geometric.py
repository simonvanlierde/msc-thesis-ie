"""Window and wall areas on each building's exposed facade.

@author: Simon van Lierde
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from cdm.directions import FACADE_EXPOSED_COLUMNS

if TYPE_CHECKING:
    import pandas as pd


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
