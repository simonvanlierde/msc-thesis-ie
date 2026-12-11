"""This file contains the functions to get the weather data from the API and create time series for the cooling demand model.

@author: Simon van Lierde
"""

import io
import warnings
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from cdm.uhi import add_UHI_fraction

MIN_RESPONSE_LINES_FOR_DATA = 15  # Below this line count, the KNMI API returned only header info and no data

# 6-hourly soil temperature for De Bilt (station 260), the nearest station with ground-temperature records.
# `sourceledger fetch --only knmi-soil` (sources.toml) downloads it here.
KNMI_SUBSURFACE_ZIP = "data/raw/knmi-soil.zip"


def _parse_knmi_response(text: str) -> pd.DataFrame:
    """Parse a KNMI hourly-data response, locating the header row dynamically.

    The export prefixes the data with a variable number of ``#`` comment lines;
    the column header is the last comment line before the first data row. Column
    names are normalised (leading ``# `` stripped, ``HH`` -> ``H``) to match the
    model, which insulates against the KNMI format drifting.
    """
    lines = text.splitlines()
    first_data_row = next(
        index for index, line in enumerate(lines) if line.strip() and not line.lstrip().startswith("#")
    )
    weather = pd.read_csv(io.StringIO(text), header=first_data_row - 1, skipinitialspace=True)
    weather.columns = weather.columns.str.lstrip("# ").str.strip()
    weather = weather.rename(columns={"HH": "H"})
    if len(weather) <= MIN_RESPONSE_LINES_FOR_DATA:
        msg = "KNMI API returned no data rows."
        raise ValueError(msg)
    return weather


def _raise_on_bad_rows(weather: pd.DataFrame, bad: pd.Series, problem: str) -> None:
    """Raise a ValueError naming the first few weather rows (station date and hour) flagged in ``bad``."""
    if bad.any():
        rows = weather.loc[bad, ["YYYYMMDD", "H"]]
        examples = ", ".join(f"{day} H{hour}" for day, hour in rows.head(5).itertuples(index=False))
        msg = f"{len(rows)} weather rows have {problem}, e.g. {examples}."
        raise ValueError(msg)


def get_raw_weather_data(global_parameters: dict[str, float]) -> pd.DataFrame:
    """Get raw weather data from KNMI API and convert to DataFrame.

    Args:
        global_parameters: dict[str, float]: The dictionary containing the global parameters for the cooling demand model.

    Returns:
        pd.DataFrame:  DataFrame containing the raw weather data.
    """
    # Unpack parameters from the global parameters dictionary
    start_year = int(global_parameters["weather_data_start_year"])  # The starting year of the desired weather series.
    end_year = int(global_parameters["weather_data_end_year"])  # The ending year of the desired weather series.
    station = int(
        global_parameters["weather_station"],
    )  # The number of the KNMI weather station. Defaults to 330 (Hoek van Holland).
    # All weather station numbers can be found here: https://cdn.knmi.nl/knmi/map/page/klimatologie/gegevens/AWS_stationsmetadata.txt

    # Define parameters for the KNMI API request
    start_time = f"{start_year}010101"  # Start time for KNMI API request
    end_time = f"{end_year}123124"  # End time for KNMI API request
    weather_measurements = (
        "T:Q:FH"  # Temperature (in tenths of °C), solar radiation (in J/cm2), and hourly mean wind (in tenths of m/s)
    )

    knmi_url = "https://www.daggegevens.knmi.nl/klimatologie/uurgegevens"  # KNMI API url
    knmi_params = {
        "start": start_time,
        "end": end_time,
        "vars": weather_measurements,
        "stns": str(station),
    }  # KNMI API parameters

    backup_local_weather_data_path = (
        "data/input/parameters/raw_weather_data_2018_2022_HvH.csv"  # Local backup used when the API is unavailable
    )
    backup_station = 330  # Hoek van Holland, the only station in the backup file

    # Fetch from the KNMI API, falling back to the committed backup file if the
    # request fails or the response can't be parsed (timeout, empty body, or the
    # API format drifting from what the parser expects).
    used_backup = False
    try:
        response = requests.post(
            knmi_url,
            data=knmi_params,
            timeout=60,
        )  # KNMI API; 5+ years of hourly data is a large, slow response
        response.raise_for_status()
        weather_series_df = _parse_knmi_response(response.text)
    except (requests.exceptions.RequestException, pd.errors.ParserError, ValueError, StopIteration) as error:
        if station != backup_station:
            msg = (
                f"KNMI API unavailable or unparsable ({error}), and the local backup weather file only holds "
                f"station {backup_station}, not the requested station {station}."
            )
            raise ValueError(msg) from error
        warnings.warn(
            f"KNMI API unavailable or unparsable ({error}); using local backup weather data.",
            stacklevel=2,
        )
        weather_series_df = _parse_knmi_response(Path(backup_local_weather_data_path).read_text())
        used_backup = True

    weather_series_df.columns = (
        weather_series_df.columns.str.strip()
    )  # Strip all columns names from extraneous whitespace

    # Convert the raw temperature data to numeric and divide by 10 to get °C
    weather_series_df["T_outdoor_raw_C"] = pd.to_numeric(weather_series_df["T"], errors="coerce").astype("float") / 10

    # Convert the raw wind speed data from 0.1 m/s to m/s (NaN if not available)
    if "FH" in weather_series_df.columns:
        weather_series_df["wind_speed_m_s"] = (
            pd.to_numeric(weather_series_df["FH"], errors="coerce").astype("float") / 10
        )
    else:
        weather_series_df["wind_speed_m_s"] = np.nan

    # Read in string as datetime
    weather_series_df["date"] = pd.to_datetime(
        weather_series_df["YYYYMMDD"].astype(str) + (weather_series_df["H"] - 1).astype(str).str.zfill(2),
        format="%Y%m%d%H",
        errors="coerce",
    )
    _raise_on_bad_rows(weather_series_df, weather_series_df["date"].isna(), "an unparsable date (YYYYMMDD, H)")

    # Remove leap days to prevent errors
    weather_series_df = weather_series_df[weather_series_df["date"].dt.strftime("%m-%d") != "02-29"].reset_index(
        drop=True,
    )

    # The API sometimes returns years outside the requested window, so restrict to [start_year, end_year]
    weather_series_df = weather_series_df[
        (weather_series_df["date"].dt.year >= start_year) & (weather_series_df["date"].dt.year <= end_year)
    ].reset_index(drop=True)

    # One blank hour turns every derived hourly series, and so every annual total, into NaN.
    _raise_on_bad_rows(weather_series_df, weather_series_df["T_outdoor_raw_C"].isna(), "no temperature (T)")
    missing_radiation = pd.to_numeric(weather_series_df["Q"], errors="coerce").isna()
    _raise_on_bad_rows(weather_series_df, missing_radiation, "no radiation (Q)")

    # Never silently model the wrong period: the backup only covers a fixed set of years, so refuse it
    # (rather than returning stale data) when it does not cover the requested weather years.
    if used_backup:
        available_years = {int(year) for year in weather_series_df["date"].dt.year.unique()}
        requested_years = set(range(start_year, end_year + 1))
        if not requested_years <= available_years:
            msg = (
                f"The local backup weather file covers years {sorted(available_years)}, but the model requested "
                f"{start_year}-{end_year}. Download the matching KNMI data or adjust weather_data_start_year / "
                f"weather_data_end_year."
            )
            raise ValueError(msg)

    return weather_series_df


def add_seasonal_temperature_boosts(
    weather_series_df: pd.DataFrame,
    delta_T_winter_C: float,
    delta_T_spring_C: float,
    delta_T_summer_C: float,
    delta_T_autumn_C: float,
) -> pd.DataFrame:
    """Add seasonal temperature boosts to weather DataFrame.

    Args:
        weather_series_df (pd.DataFrame): Weather DataFrame containing the air temperature in °C.
        delta_T_winter_C (float): Temperature boost during the winter, in °C.
        delta_T_spring_C (float): Temperature boost during the spring, in °C.
        delta_T_summer_C (float): Temperature boost during the summer, in °C.
        delta_T_autumn_C (float): Temperature boost during the autumn, in °C.

    Returns:
        pd.DataFrame: Weather DataFrame containing the seasonal temperature boosts for each hour in the time series.
    """
    # Define the start and end months of each season (except autumn, which is the rest of the year)
    winter_months = [12, 1, 2]
    spring_months = [3, 4, 5]
    summer_months = [6, 7, 8]

    # Map each hour to its seasonal boost based on the month, defaulting to autumn
    month = weather_series_df["date"].dt.month
    weather_series_df["delta_T_season_C"] = np.select(
        [month.isin(winter_months), month.isin(spring_months), month.isin(summer_months)],
        [delta_T_winter_C, delta_T_spring_C, delta_T_summer_C],
        default=delta_T_autumn_C,
    )

    return weather_series_df


def add_seasonal_solar_radiation_boosts(
    weather_series_df: pd.DataFrame,
    delta_P_solar_summer: float,
    delta_P_solar_RoY: float,
) -> pd.DataFrame:
    """Add seasonal solar radiation boosts to weather DataFrame.

    Args:
        weather_series_df (pd.DataFrame): Weather DataFrame containing the hourly solar radiation in J/cm2.
        delta_P_solar_summer (float): Relative increase factor for solar radiation during the summer.
        delta_P_solar_RoY (float): Relative increase factor for solar radiation during the rest of the year.

    Returns:
        pd.DataFrame: Weather DataFrame containing the seasonal solar radiation boosts for each hour in the time series.
    """
    # Define the start and end months of the summer season
    summer_months = [6, 7, 8]

    # Apply the summer boost in the summer months, otherwise the rest-of-year boost
    weather_series_df["delta_P_solar"] = np.where(
        weather_series_df["date"].dt.month.isin(summer_months),
        delta_P_solar_summer,
        delta_P_solar_RoY,
    )

    # Rename the original column containing solar radiation data
    weather_series_df = weather_series_df.rename(columns={"Q": "Q_sol_raw_J_cm2"})

    # Multiply the solar radiation with the seasonal solar radiation boost factor and convert from J/cm2 to W/m2 (which can be done as long as the data is in hourly resolution)
    weather_series_df["P_sol_total_W_m2"] = (
        weather_series_df["Q_sol_raw_J_cm2"] * (1 + weather_series_df["delta_P_solar"]) / 3600 * 10000
    )

    return weather_series_df


def add_multidirectional_solar_radiation(
    weather_series_df: pd.DataFrame,
    multidirectional_solar_radiation_fractions_path: str,
) -> pd.DataFrame:
    """Add multidirectional solar radiation to weather DataFrame.

    Args:
        weather_series_df (pd.DataFrame): Weather DataFrame containing the solar radiation in W/m2.
        multidirectional_solar_radiation_fractions_path (str): Path to file containing multidirectional solar radiation fractions for one year.

    Returns:
        pd.DataFrame: Weather DataFrame containing the multidirectional solar radiation in W/m2 for each hour in the time series.
    """
    # Read in multidirectional solar radiation fractions
    multidirectional_solar_radiation_fractions = pd.read_csv(multidirectional_solar_radiation_fractions_path)

    # Determine the amount of years of the weather DataFrame
    years = len(weather_series_df["date"].dt.year.unique())

    # Repeat the multidirectional solar radiation fractions for the amount of years
    multidirectional_solar_radiation_fractions = pd.concat(
        [multidirectional_solar_radiation_fractions] * years,
    ).reset_index(drop=True)

    directions = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]  # Define the eight compass directions

    # Create a new column for each of the eight compass directions (N, NE, E, etc.) multiplying the "Q" radiation with the multidirectional solar radiation fraction in that direction
    for direction in directions:
        weather_series_df[f"P_sol_{direction}_W_m2"] = (
            weather_series_df["P_sol_total_W_m2"] * multidirectional_solar_radiation_fractions[direction]
        )

    return weather_series_df


def add_presence_load_factors(time_series_df: pd.DataFrame, presence_load_factors_path: str) -> pd.DataFrame:
    """Add presence load factors to a time series DataFrame, keyed by the Europe/Amsterdam wall-clock hour.

    The factor file holds one day of 24 rows in local wall-clock time (thesis Table 16): row r covers local
    [r, r+1), so its ``hour`` column (1-24) is hour-ending. The ``date`` column holds the UT hour each row
    starts at (KNMI), and each row takes the factors of its local start hour. On the spring-forward day
    local 02:00 does not occur, so that factor row is skipped; on the fall-back day local 02:00 occurs
    twice and both UT rows take its factors.

    Args:
        time_series_df (pd.DataFrame): Time series DataFrame with a naive UT ``date`` column.
        presence_load_factors_path (str): Path to file containing presence load factors for one day.

    Returns:
        pd.DataFrame: Weather DataFrame containing the presence load factors for each hour in the time series.
    """
    presence_load_factors = pd.read_csv(presence_load_factors_path)
    if len(presence_load_factors) != 24:  # noqa: PLR2004
        msg = f"{presence_load_factors_path} must hold 24 hourly rows, one per local hour; it has {len(presence_load_factors)}."
        raise ValueError(msg)

    local_hour = time_series_df["date"].dt.tz_localize("UTC").dt.tz_convert("Europe/Amsterdam").dt.hour
    # By position, not a join: a duplicated index label would otherwise go many-to-many.
    time_series_df[presence_load_factors.columns] = presence_load_factors.to_numpy()[local_hour.to_numpy()]
    return time_series_df


def create_time_series(
    global_parameters: dict[str, float],
    raw_weather_df: pd.DataFrame,
    multidirectional_solar_radiation_fractions_path: str,
    presence_load_factors_path: str,
) -> dict[str, np.ndarray]:
    """Assembles the hourly model time series (weather, solar and presence factors) into a dictionary of numpy arrays.

    Args:
        global_parameters (dict[str, float]): The dictionary containing the global parameters for the cooling demand model.
        raw_weather_df (pd.DataFrame): DataFrame containing the raw weather data.
        multidirectional_solar_radiation_fractions_path (str): Path to file containing multidirectional solar radiation fractions for one year.
        presence_load_factors_path (str): Path to file containing presence load factors for one day.

    Returns:
        dict[str, np.ndarray]: The dictionary containing the time series data.
    """
    # Unpack parameters from the global parameters dictionary
    uhi_day_fraction = global_parameters["uhi_day_fraction"]  # Share of the nocturnal UHI realized by day, -
    delta_T_winter_C = global_parameters["delta_T_winter_C"]  # Temperature boost during the winter, in °C
    delta_T_spring_C = global_parameters["delta_T_spring_C"]  # Temperature boost during the spring, in °C
    delta_T_summer_C = global_parameters["delta_T_summer_C"]  # Temperature boost during the summer, in °C
    delta_T_autumn_C = global_parameters["delta_T_autumn_C"]  # Temperature boost during the autumn, in °C
    delta_P_solar_summer = global_parameters[
        "delta_P_solar_summer"
    ]  # Relative increase factor for solar radiation during the summer
    delta_P_solar_RoY = global_parameters[
        "delta_P_solar_RoY"
    ]  # Relative increase factor for solar radiation during the rest of the year
    T_thresh_C = global_parameters["T_thresh_C"]  # Cooling threshold temperature, in °C

    # Add the hourly UHI_fraction column while "Q" is still the raw, un-renamed radiation the
    # Theeuwes kernel needs (add_seasonal_solar_radiation_boosts below renames it). UHI is no
    # longer a citywide uplift baked into T_outdoor_C: it is realized per building, downstream,
    # from each building's own UHI_max_C ceiling (see cdm/thermodynamic.py).
    time_series_df = add_UHI_fraction(raw_weather_df, uhi_day_fraction)

    # Add seasonal solar radiation boosts to time series DataFrame
    time_series_df = add_seasonal_solar_radiation_boosts(time_series_df, delta_P_solar_summer, delta_P_solar_RoY)

    # Add multidirectional solar radiation to time series DataFrame
    time_series_df = add_multidirectional_solar_radiation(
        time_series_df,
        multidirectional_solar_radiation_fractions_path,
    )

    # Add seasonal temperature boosts to time series DataFrame
    time_series_df = add_seasonal_temperature_boosts(
        time_series_df,
        delta_T_winter_C,
        delta_T_spring_C,
        delta_T_summer_C,
        delta_T_autumn_C,
    )

    # Create a new column "T_outdoor_C" which sums the T_outdoor_raw_C and delta_T_season_C columns
    time_series_df["T_outdoor_C"] = time_series_df["T_outdoor_raw_C"] + time_series_df["delta_T_season_C"]

    # Add a column to the time series dictionary with the difference between the inside cooling threshold temperature and the outside air temperature in °C
    time_series_df["T_outdoor_minus_indoor_C"] = time_series_df["T_outdoor_C"] - T_thresh_C

    # Add presence load factors to time series DataFrame
    time_series_df = add_presence_load_factors(time_series_df, presence_load_factors_path)

    # Convert the time series DataFrame to a dictionary of numpy arrays
    return {column: time_series_df[column].to_numpy() for column in time_series_df.columns}


def _parse_knmi_subsurface(text: str) -> pd.DataFrame:
    """Parse KNMI 6-hourly soil-temperature text, locating the header row (the line naming YYYYMMDD) dynamically."""
    lines = text.splitlines()
    # The real column row lists both STN and YYYYMMDD; this avoids the prose "YYYYMMDD = datum" metadata line
    header_index = next(index for index, line in enumerate(lines) if "STN" in line and "YYYYMMDD" in line)
    columns = [name.strip() for name in lines[header_index].lstrip("# ").split(",")]
    data = "\n".join(line for line in lines[header_index + 1 :] if line.strip())
    subsurface = pd.read_csv(io.StringIO(data), names=columns, skipinitialspace=True)
    return subsurface.loc[:, [column for column in subsurface.columns if column]]  # drop the empty trailing column


def _read_knmi_subsurface_zip(path: str) -> str:
    """Return the ASCII contents of the single data file in the fetched KNMI soil-temperature zip."""
    with zipfile.ZipFile(path) as archive:
        return archive.read(archive.namelist()[0]).decode("utf-8", errors="replace")


def read_dynamic_subsurface_temperature(
    subsurface_temperature_path: str,
    start_year: int,
    end_year: int,
    measurement_depth_cm: int = 100,
) -> np.ndarray:
    """Reads the dynamic subsurface temperature data from a csv file and converts it to a numpy array.

    Args:
        subsurface_temperature_path (str): The path to the csv file containing the dynamic subsurface temperature data.
        start_year (int): The starting year of the desired time series.
        end_year (int): The ending year of the desired time series.
        measurement_depth_cm (int, optional): The depth at which the subsurface temperature is measured, in cm. Defaults to 100.

    Returns:
        np.ndarray: The numpy array containing the dynamic subsurface temperature data at a depth of 100 cm, in °C.
    """
    # Measurement depth mapping
    depth_mapping = {5: 1, 10: 2, 20: 3, 50: 4, 100: 5}

    # Check if the provided measurement_depth is valid
    if measurement_depth_cm not in depth_mapping:
        msg = "Invalid measurement_depth. Choose from 5, 10, 20, 50, or 100 cm."
        raise ValueError(msg)

    # Read the fetched De Bilt soil temperatures, falling back to the committed backup file
    # if the zip is absent or can't be parsed (not fetched, bad zip, or the format drifting).
    used_backup = False
    try:
        subsurface_temperature_df = _parse_knmi_subsurface(_read_knmi_subsurface_zip(KNMI_SUBSURFACE_ZIP))
    except (
        OSError,
        zipfile.BadZipFile,
        pd.errors.ParserError,
        ValueError,
        StopIteration,
    ) as error:
        warnings.warn(
            f"KNMI subsurface temperature zip unavailable or unparsable ({error}); using local backup file.",
            stacklevel=2,
        )
        subsurface_temperature_df = _parse_knmi_subsurface(Path(subsurface_temperature_path).read_text())
        used_backup = True

    # Read in string as datetime, then restrict to the requested years and drop leap days
    subsurface_temperature_df["date"] = pd.to_datetime(
        subsurface_temperature_df["YYYYMMDD"].astype(str),
        format="%Y%m%d",
        errors="coerce",
    )
    subsurface_temperature_df = subsurface_temperature_df[
        (subsurface_temperature_df["date"].dt.year >= start_year)
        & (subsurface_temperature_df["date"].dt.year <= end_year)
    ]
    subsurface_temperature_df = subsurface_temperature_df[
        subsurface_temperature_df["date"].dt.strftime("%m-%d") != "02-29"
    ].reset_index(drop=True)

    # Never silently model the wrong period: refuse a backup that does not cover the requested years
    if used_backup:
        available_years = {int(year) for year in subsurface_temperature_df["date"].dt.year.unique()}
        requested_years = set(range(start_year, end_year + 1))
        if not requested_years <= available_years:
            msg = (
                f"The local backup subsurface file covers years {sorted(available_years)}, but the model requested "
                f"{start_year}-{end_year}. Download the matching KNMI data or adjust the requested years."
            )
            raise ValueError(msg)

    # Repeat the 6-hourly values to hourly time-steps and convert from 0.1 °C to °C
    ground_temperature_series = (
        subsurface_temperature_df[f"TB{depth_mapping[measurement_depth_cm]}"].repeat(6).reset_index(drop=True)
    )
    return (ground_temperature_series.astype("float") / 10).to_numpy()
