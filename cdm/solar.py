"""Hourly solar irradiance on vertical facades from measured global horizontal irradiance.

The chain follows pvlib (Erbs decomposition, Perez 1990 transposition, isotropic ground reflection) and
reproduces its vertical-facade totals; pvlib itself is not a dependency because its import needs h5py,
which has no Python 3.15 wheel. Method, sources and the pvlib cross-check: docs/decisions/solar-facade-irradiance.md.

@author: Simon van Lierde
"""

import numpy as np
import pandas as pd

from cdm.directions import SOLAR_DIRECTIONS

# Facade azimuth per direction, degrees clockwise from north.
FACADE_AZIMUTH_DEG = dict(zip(SOLAR_DIRECTIONS, range(0, 360, 45), strict=True))

# Perez et al. (1990), Solar Energy 44(5):271-289, Table 6 "all sites composite", per clearness bin:
# F11, F12, F13, F21, F22, F23 (pvlib's 'allsitescomposite1990').
PEREZ_1990 = np.array(
    [
        [-0.0080, 0.5880, -0.0620, -0.0600, 0.0720, -0.0220],
        [0.1300, 0.6830, -0.1510, -0.0190, 0.0660, -0.0290],
        [0.3300, 0.4870, -0.2210, 0.0550, -0.0640, -0.0260],
        [0.5680, 0.1870, -0.2950, 0.1090, -0.1520, -0.0140],
        [0.8730, -0.3920, -0.3620, 0.2260, -0.4620, 0.0010],
        [1.1320, -1.2370, -0.4120, 0.2880, -0.8230, 0.0560],
        [1.0600, -1.6000, -0.3590, 0.2640, -1.1270, 0.1310],
        [0.6780, -0.3270, -0.2500, 0.1560, -1.3770, 0.2510],
    ],
)
PEREZ_EPSILON_BIN_EDGES = (1.065, 1.23, 1.5, 1.95, 2.8, 4.5, 6.2)


def solar_position(times_ut: pd.DatetimeIndex, latitude: float, longitude: float) -> tuple[np.ndarray, np.ndarray]:
    """Return the solar zenith and azimuth (degrees, azimuth clockwise from north) at naive UT timestamps.

    NOAA general solar position (Spencer 1971 series for declination and equation of time), within 0.6 degrees
    of NREL SPA (pvlib's default), which is well inside the hourly resolution of the model.
    """
    day_of_year = times_ut.day_of_year.to_numpy()
    hour = (times_ut.hour + times_ut.minute / 60).to_numpy()
    gamma = 2 * np.pi / 365 * (day_of_year - 1 + (hour - 12) / 24)
    equation_of_time_min = 229.18 * (
        0.000075
        + 0.001868 * np.cos(gamma)
        - 0.032077 * np.sin(gamma)
        - 0.014615 * np.cos(2 * gamma)
        - 0.040849 * np.sin(2 * gamma)
    )
    declination = (
        0.006918
        - 0.399912 * np.cos(gamma)
        + 0.070257 * np.sin(gamma)
        - 0.006758 * np.cos(2 * gamma)
        + 0.000907 * np.sin(2 * gamma)
        - 0.002697 * np.cos(3 * gamma)
        + 0.00148 * np.sin(3 * gamma)
    )
    true_solar_time_min = hour * 60 + equation_of_time_min + 4 * longitude
    hour_angle = np.radians(true_solar_time_min / 4 - 180)
    lat = np.radians(latitude)
    cos_zenith = np.sin(lat) * np.sin(declination) + np.cos(lat) * np.cos(declination) * np.cos(hour_angle)
    zenith = np.degrees(np.arccos(np.clip(cos_zenith, -1, 1)))
    azimuth = np.degrees(
        np.arctan2(np.sin(hour_angle), np.cos(hour_angle) * np.sin(lat) - np.tan(declination) * np.cos(lat)) + np.pi,
    )
    return zenith, azimuth % 360


def facade_irradiance(
    ghi_W_m2: np.ndarray,
    hour_start_ut: pd.Series,
    latitude: float,
    longitude: float,
    ground_albedo: float,
) -> dict[str, np.ndarray]:
    """Transpose hourly global horizontal irradiance onto vertical facades facing the eight compass directions.

    Args:
        ghi_W_m2: Hourly mean global horizontal irradiance, W/m2.
        hour_start_ut: Naive UT timestamps at which each hour starts (KNMI rows after ``H - 1``).
        latitude: Site latitude, degrees north.
        longitude: Site longitude, degrees east.
        ground_albedo: Ground reflectance for the reflected component, -.

    Returns:
        dict[str, np.ndarray]: Hourly mean irradiance on a vertical plane per direction (N ... NW), W/m2.
    """
    ghi = np.asarray(ghi_W_m2, dtype=float)
    # Solar position at the centre of each hour, since KNMI Q is the hour's total.
    times = pd.DatetimeIndex(hour_start_ut) + pd.Timedelta(minutes=30)
    zenith, azimuth = solar_position(times, latitude, longitude)
    cos_zenith = np.cos(np.radians(zenith))

    # Extraterrestrial normal irradiance (Spencer 1971, solar constant 1366.1 W/m2), as pvlib's default.
    b = 2 * np.pi * times.day_of_year.to_numpy() / 365
    dni_extra = 1366.1 * (
        1.00011 + 0.034221 * np.cos(b) + 0.00128 * np.sin(b) + 0.000719 * np.cos(2 * b) + 0.000077 * np.sin(2 * b)
    )

    # Erbs et al. (1982) diffuse fraction from the clearness index (pvlib.irradiance.erbs).
    kt = np.clip(ghi / (dni_extra * np.maximum(cos_zenith, 0.065)), 0, 1)
    diffuse_fraction = np.select(
        [kt <= 0.22, kt <= 0.8],  # noqa: PLR2004
        [1 - 0.09 * kt, 0.9511 - 0.1604 * kt + 4.388 * kt**2 - 16.638 * kt**3 + 12.336 * kt**4],
        default=0.165,
    )
    dhi = diffuse_fraction * ghi
    with np.errstate(divide="ignore", invalid="ignore"):
        dni = (ghi - dhi) / cos_zenith
    beam_invalid = (zenith > 87) | (ghi < 0) | ~(dni >= 0)  # noqa: PLR2004
    dni = np.where(beam_invalid, 0.0, dni)
    dhi = np.where(beam_invalid, ghi, dhi)

    # Perez et al. (1990) sky brightness and clearness; relative airmass after Kasten and Young (1989).
    zenith_rad = np.radians(zenith)
    with np.errstate(divide="ignore", invalid="ignore"):
        airmass = np.where(zenith <= 90, 1 / (cos_zenith + 0.50572 * (96.07995 - zenith) ** -1.6364), np.nan)  # noqa: PLR2004
        epsilon = ((dhi + dni) / dhi + 1.041 * zenith_rad**3) / (1 + 1.041 * zenith_rad**3)
    brightness = dhi * airmass / dni_extra
    coefficients = PEREZ_1990[np.digitize(np.nan_to_num(epsilon, nan=1.0), PEREZ_EPSILON_BIN_EDGES)]
    f1 = np.maximum(coefficients[:, 0] + coefficients[:, 1] * brightness + coefficients[:, 2] * zenith_rad, 0)
    f2 = coefficients[:, 3] + coefficients[:, 4] * brightness + coefficients[:, 5] * zenith_rad
    sky_on = (dhi > 0) & ~np.isnan(airmass)

    irradiance = {}
    for direction, facade_azimuth in FACADE_AZIMUTH_DEG.items():
        # Cosine of the angle of incidence on a vertical plane.
        cos_incidence = np.sin(zenith_rad) * np.cos(np.radians(azimuth - facade_azimuth))
        beam = dni * np.maximum(cos_incidence, 0)
        a_over_b = np.maximum(cos_incidence, 0) / np.maximum(cos_zenith, np.cos(np.radians(85)))
        sky = np.where(sky_on, np.maximum(dhi * (0.5 * (1 - f1) + f1 * a_over_b + f2), 0), 0.0)
        ground = 0.5 * ground_albedo * ghi
        irradiance[direction] = np.maximum(np.nan_to_num(beam + sky + ground), 0)
    return irradiance
