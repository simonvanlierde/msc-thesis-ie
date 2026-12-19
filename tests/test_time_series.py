"""Unit tests for the weather and time-series construction helpers."""

import warnings
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
import pytest
import requests

from cdm import time_series as ts
from cdm.readers import load_parameters


def test_add_seasonal_temperature_boosts_maps_each_season() -> None:
    df = pd.DataFrame({"date": pd.to_datetime(["2022-01-15", "2022-04-15", "2022-07-15", "2022-10-15"])})
    result = ts.add_seasonal_temperature_boosts(
        df,
        delta_T_winter_C=1.0,
        delta_T_spring_C=2.0,
        delta_T_summer_C=3.0,
        delta_T_autumn_C=4.0,
    )

    assert result["delta_T_season_C"].tolist() == [1.0, 2.0, 3.0, 4.0]


def test_add_seasonal_solar_radiation_boosts_converts_units() -> None:
    df = pd.DataFrame({"Q": [360.0], "date": pd.to_datetime(["2022-07-15"])})
    result = ts.add_seasonal_solar_radiation_boosts(df, delta_P_solar_summer=0.5, delta_P_solar_RoY=0.0)

    # 360 J/cm2 with a 50% summer boost, converted to W/m2: 360 * 1.5 / 3600 * 10000.
    assert result["P_sol_total_W_m2"].iloc[0] == pytest.approx(360.0 * 1.5 / 3600 * 10000)
    assert "Q_sol_raw_J_cm2" in result.columns


DIRECTIONS = ("N", "NE", "E", "SE", "S", "SW", "W", "NW")
# pvlib 0.16.1 (Erbs, Perez 1990, albedo 0.2, hour-centre UT) on the same backup years, kWh/m2/yr.
PVLIB_VERTICAL_KWH = {"N": 360, "NE": 474, "E": 713, "SE": 919, "S": 994, "SW": 945, "W": 746, "NW": 494}
# PVGIS seriescalc, lat 51.992 lon 4.122, slope 90, aspect 0 (south), SARAH3 2019-2023.
PVGIS_VERTICAL_SOUTH_KWH = 1007


@pytest.fixture(scope="module")
def backup_year_series() -> tuple[pd.DataFrame, dict]:
    """KNMI 330, 2019-2022, from the committed backup, through the production time-series path, unshaded."""
    params = {
        **load_parameters("SQ")["global"],
        "weather_data_start_year": 2019,
        "weather_data_end_year": 2022,
        "solar_shading_factor": 1.0,
        "window_frame_factor": 1.0,
        "solar_incidence_factor": 1.0,
    }
    with patch("requests.post", side_effect=requests.exceptions.Timeout), warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        weather = ts.get_raw_weather_data(params)
    return weather, ts.create_time_series(params, weather.copy(), "data/input/parameters/presence_load_factors.csv")


def _annual_kwh(series: np.ndarray) -> float:
    return float(series.sum()) / 1000 / (len(series) / 8760)


def test_vertical_south_irradiance_matches_pvgis(backup_year_series: tuple[pd.DataFrame, dict]) -> None:
    _, series = backup_year_series
    assert _annual_kwh(series["P_sol_S_W_m2"]) == pytest.approx(PVGIS_VERTICAL_SOUTH_KWH, rel=0.10)


@pytest.mark.parametrize("direction", DIRECTIONS)
def test_facade_irradiance_reproduces_pvlib(backup_year_series: tuple[pd.DataFrame, dict], direction: str) -> None:
    _, series = backup_year_series
    assert _annual_kwh(series[f"P_sol_{direction}_W_m2"]) == pytest.approx(PVLIB_VERTICAL_KWH[direction], rel=0.01)


def test_direction_irradiance_is_not_a_share_of_horizontal(backup_year_series: tuple[pd.DataFrame, dict]) -> None:
    _, series = backup_year_series
    facades = sum(series[f"P_sol_{d}_W_m2"] for d in DIRECTIONS)
    # Eight vertical planes together see about four times the horizontal total, not once.
    assert facades.sum() / series["P_sol_total_W_m2"].sum() > 3


def test_south_facade_centres_on_solar_noon_on_the_ut_index() -> None:
    # A clear-sky-like year that is symmetric about solar noon at each hour centre (row start + 30 min).
    dates = pd.date_range("2022-01-01", periods=8760, freq="h")
    centre = dates.hour.to_numpy() + 0.5
    declination = np.radians(23.45 * np.sin(np.radians(360 * (284 + dates.day_of_year.to_numpy()) / 365)))
    latitude, longitude = np.radians(51.992), 4.122
    hour_angle = np.radians(15 * (centre + longitude / 15 - 12))
    cos_zenith = np.sin(latitude) * np.sin(declination) + np.cos(latitude) * np.cos(declination) * np.cos(hour_angle)
    df = pd.DataFrame({"P_sol_total_W_m2": 800 * np.maximum(cos_zenith, 0), "date": dates})
    south = ts.add_facade_solar_radiation(df, 330, 0.2, 1.0)["P_sol_S_W_m2"].to_numpy()
    # Mean solar noon in UT is 12:00 minus 4 min per degree east; the equation of time averages out over a year.
    solar_noon_ut = 12 - longitude / 15
    # The spec allows 15 min; the transposition lands within 1 min, and the old fractions file sat 16 min off.
    assert abs((centre * south).sum() / south.sum() - solar_noon_ut) * 60 < 5


def test_facade_irradiance_scales_with_the_shading_factor() -> None:
    df = pd.DataFrame(
        {"P_sol_total_W_m2": [0.0, 500.0], "date": pd.to_datetime(["2022-06-21 00:00", "2022-06-21 11:00"])},
    )
    full = ts.add_facade_solar_radiation(df.copy(), 330, 0.2, 1.0)
    shaded = ts.add_facade_solar_radiation(df.copy(), 330, 0.2, 0.7)
    for direction in DIRECTIONS:
        column = f"P_sol_{direction}_W_m2"
        assert shaded[column].tolist() == pytest.approx([0.0, 0.7 * full[column].iloc[1]])
    assert full["P_sol_S_W_m2"].iloc[1] > full["P_sol_N_W_m2"].iloc[1] > 0


def test_facade_irradiance_rejects_a_station_without_coordinates() -> None:
    df = pd.DataFrame({"P_sol_total_W_m2": [500.0], "date": pd.to_datetime(["2022-06-21 11:00"])})
    with pytest.raises(ValueError, match="KNMI station 260"):
        ts.add_facade_solar_radiation(df, 260, 0.2, 1.0)


@pytest.mark.parametrize(
    ("day", "ut_hour", "local_hour"),
    [
        ("2022-07-15", 6, 8),  # CEST, UT+2
        ("2022-01-15", 6, 7),  # CET, UT+1
        ("2022-03-27", 0, 1),  # spring forward: UT 00 is the last CET hour
        ("2022-03-27", 1, 3),  # local 02:00 never happens
        ("2022-10-30", 0, 2),  # fall back: local 02:00 occurs twice
        ("2022-10-30", 1, 2),
        ("2022-10-30", 2, 3),
    ],
)
def test_add_presence_load_factors_maps_ut_rows_to_local_clock(
    tmp_path: Path,
    day: str,
    ut_hour: int,
    local_hour: int,
) -> None:
    """The schedule is wall-clock time (thesis Table 16); KNMI rows are UT hour-starting."""
    factors_path = tmp_path / "presence.csv"
    # Row r of the file covers local [r, r+1); give each row its own start hour as the factor.
    pd.DataFrame({"presence_people_office": list(range(24))}).to_csv(factors_path, index=False)

    time_series_df = pd.DataFrame({"date": pd.date_range(day, periods=24, freq="h")})
    result = ts.add_presence_load_factors(time_series_df, str(factors_path))

    assert result["presence_people_office"].iloc[ut_hour] == local_hour


def test_add_presence_load_factors_keeps_rows_with_a_duplicated_index(tmp_path: Path) -> None:
    factors_path = tmp_path / "presence.csv"
    pd.DataFrame({"presence_people_office": list(range(24))}).to_csv(factors_path, index=False)

    dates = pd.date_range("2022-07-15", periods=4, freq="h")
    time_series_df = pd.DataFrame({"date": dates}, index=[0, 0, 1, 1])
    result = ts.add_presence_load_factors(time_series_df, str(factors_path))

    assert result["presence_people_office"].tolist() == [2, 3, 4, 5]


def test_add_presence_load_factors_rejects_a_schedule_that_is_not_24_hours(tmp_path: Path) -> None:
    factors_path = tmp_path / "presence.csv"
    pd.DataFrame({"presence_people_office": list(range(23))}).to_csv(factors_path, index=False)

    time_series_df = pd.DataFrame({"date": pd.date_range("2022-07-15", periods=24, freq="h")})
    with pytest.raises(ValueError, match="24 hourly rows"):
        ts.add_presence_load_factors(time_series_df, str(factors_path))


def test_get_raw_weather_data_falls_back_to_local_file_on_timeout(
    monkeypatch: pytest.MonkeyPatch,
    global_parameters: dict,
) -> None:
    # The KNMI request times out, so the locally cached backup file must be used instead.
    def fake_post(*_args: object, **_kwargs: object) -> None:
        raise requests.exceptions.Timeout

    monkeypatch.setattr(ts.requests, "post", fake_post)
    params = {
        **global_parameters,
        "weather_data_start_year": 2018,
        "weather_data_end_year": 2022,
        "weather_station": 330,
    }

    with pytest.warns(UserWarning, match="backup"):
        result = ts.get_raw_weather_data(params)

    assert not result.empty
    assert "T_outdoor_raw_C" in result.columns
    assert "date" in result.columns


BACKUP_WEATHER = "data/input/parameters/raw_weather_data_2018_2022_HvH.csv"


@pytest.mark.parametrize(
    ("bad_row", "problem"),
    [
        ("  330,20180101,    3,     ,    0", "no temperature"),
        ("  330,20180101,    3,   72,     ", "no radiation"),
        ("  330,2018013x,    3,   72,    0", "an unparsable date"),
    ],
)
def test_get_raw_weather_data_names_rows_with_missing_values(
    monkeypatch: pytest.MonkeyPatch,
    bad_row: str,
    problem: str,
) -> None:
    """One blank hour would make every annual total NaN; the loader must refuse it and name the row."""
    lines = Path(BACKUP_WEATHER).read_text().splitlines()
    third_hour = next(i for i, line in enumerate(lines) if line.startswith("  330,20180101,    3,"))
    lines[third_hour] = bad_row
    response = Mock(text="\n".join(lines))
    monkeypatch.setattr(ts.requests, "post", lambda *_args, **_kwargs: response)
    params = {"weather_data_start_year": 2018.0, "weather_data_end_year": 2018.0, "weather_station": 330.0}

    with pytest.raises(ValueError, match=rf"1 weather rows have {problem}.*H3"):
        ts.get_raw_weather_data(params)


def test_get_raw_weather_data_refuses_the_backup_for_another_station(monkeypatch: pytest.MonkeyPatch) -> None:
    """The committed backup holds station 330 only; serving it for another station would model the wrong place."""

    def fake_post(*_args: object, **_kwargs: object) -> None:
        raise requests.exceptions.Timeout

    monkeypatch.setattr(ts.requests, "post", fake_post)
    params = {"weather_data_start_year": 2018.0, "weather_data_end_year": 2022.0, "weather_station": 344.0}

    with pytest.raises(ValueError, match="only holds station 330, not the requested station 344"):
        ts.get_raw_weather_data(params)


def test_ground_temperature_cycle_peaks_in_late_summer() -> None:
    dates = pd.Series(pd.date_range("2022-01-01", "2022-12-31 23:00", freq="h"))
    cycle = ts.ground_temperature_cycle(dates, peak_day=232)
    ground_C = 11.8 + 5.1 * cycle

    assert ground_C.mean() == pytest.approx(11.8, abs=0.01)
    assert ground_C.max() == pytest.approx(11.8 + 5.1, abs=1e-3)
    assert ground_C.min() == pytest.approx(11.8 - 5.1, abs=1e-3)
    assert dates[np.argmax(cycle)].day_of_year == 232  # 20 August
    assert dates[np.argmin(cycle)].month == 2  # about half a year earlier


def test_time_series_carries_the_ground_cycle(monkeypatch: pytest.MonkeyPatch) -> None:
    from tests.test_integration import _load_sq_inputs  # noqa: PLC0415 - reuses the offline weather setup

    inputs = _load_sq_inputs(monkeypatch)
    parameters, weather = inputs["global_parameters"], inputs["raw_weather_data"]
    series = ts.create_time_series(parameters, weather, inputs["presence_load_factors_path"])

    expected = ts.ground_temperature_cycle(weather["date"], parameters["ground_temperature_peak_day"])
    np.testing.assert_array_equal(series["ground_temperature_cycle"], expected)
