"""Compass directions of the facades, shared by the stock prep and the model.

Kept apart from ``cdm.constants`` so the stock prep imports nothing the heat balance reads, and a
model edit does not rebuild the stock.
"""

# The eight window/facade compass directions, in the order used for both window areas and solar radiation.
SOLAR_DIRECTIONS = ("N", "NE", "E", "SE", "S", "SW", "W", "NW")
# Stock columns: the wall area (m2) facing each direction that is not shared with a neighbouring pand.
FACADE_EXPOSED_COLUMNS = tuple(f"facade_exposed_{direction}_m2" for direction in SOLAR_DIRECTIONS)
