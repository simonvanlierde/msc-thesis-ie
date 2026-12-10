"""Unit tests for the weather and time-series construction helpers."""

import zipfile
from pathlib import Path
from unittest.mock import Mock

import pandas as pd
import pytest
import requests

from cdm import time_series as ts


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


def test_add_multidirectional_solar_radiation(tmp_path: Path) -> None:
    fractions_path = tmp_path / "fractions.csv"
    pd.DataFrame(
        {direction: [0.1, 0.2] for direction in ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]},
    ).to_csv(fractions_path, index=False)

    df = pd.DataFrame({"P_sol_total_W_m2": [1000.0, 2000.0], "date": pd.to_datetime(["2022-06-01", "2022-06-02"])})
    result = ts.add_multidirectional_solar_radiation(df, str(fractions_path))

    assert result["P_sol_N_W_m2"].tolist() == pytest.approx([1000.0 * 0.1, 2000.0 * 0.2])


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


def test_read_dynamic_subsurface_temperature(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Force the local backup by pointing at a KNMI zip that was never fetched.
    monkeypatch.setattr(ts, "KNMI_SUBSURFACE_ZIP", str(tmp_path / "missing.zip"))

    path = tmp_path / "subsurface.csv"
    header_skip = "\n".join(f"# comment line {i}" for i in range(16))
    rows = "\n".join(
        f"260,20200601,{hour}, 53, 56, 55, 58, {value}"
        for hour, value in zip([6, 12, 18, 24], [100, 110, 120, 130], strict=True)
    )
    path.write_text(f"{header_skip}\n# STN,YYYYMMDD,HH,  TB1,  TB2,  TB3,  TB4,  TB5\n{rows}\n")

    with pytest.warns(UserWarning, match="backup"):
        result = ts.read_dynamic_subsurface_temperature(
            str(path),
            start_year=2020,
            end_year=2020,
            measurement_depth_cm=100,
        )

    # Four 6-hourly TB5 readings, each repeated to hourly resolution and divided by 10.
    assert len(result) == 24
    assert result[0] == pytest.approx(10.0)
    assert result[-1] == pytest.approx(13.0)


def test_read_dynamic_subsurface_temperature_reads_fetched_zip(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    text = "# STN,YYYYMMDD,HH,  TB1,  TB2,  TB3,  TB4,  TB5\n" + "\n".join(
        f"260,20200601,{hour}, 53, 56, 55, 58, {value}"
        for hour, value in zip([6, 12, 18, 24], [100, 110, 120, 130], strict=True)
    )
    fetched = tmp_path / "knmi-soil.zip"
    with zipfile.ZipFile(fetched, "w") as archive:
        archive.writestr("bodemtemps_260.txt", text)
    monkeypatch.setattr(ts, "KNMI_SUBSURFACE_ZIP", str(fetched))

    # The backup path does not exist: reading it would fail, so the fetched zip must be used.
    result = ts.read_dynamic_subsurface_temperature(str(tmp_path / "absent.csv"), start_year=2020, end_year=2020)

    assert result[0] == pytest.approx(10.0)
    assert len(result) == 24


def test_read_dynamic_subsurface_temperature_rejects_bad_depth(tmp_path: Path) -> None:
    path = tmp_path / "subsurface.csv"
    path.write_text("\n".join(f"# line {i}" for i in range(20)))

    with pytest.raises(ValueError, match="measurement_depth"):
        ts.read_dynamic_subsurface_temperature(str(path), start_year=2020, end_year=2020, measurement_depth_cm=42)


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
