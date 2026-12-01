"""The weather series carries hourly mean wind speed for the UHI weather factor."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import requests

from cdm.time_series import _parse_knmi_response, get_raw_weather_data

BACKUP = Path("data/input/parameters/raw_weather_data_2018_2022_HvH.csv")


def _knmi_response_with_wind() -> str:
    """The committed backup rows plus an FH column (0.1 m/s), shaped like a live KNMI response."""
    backup = _parse_knmi_response(BACKUP.read_text())
    fh = 60 + 40 * np.sin(np.arange(len(backup)) / 50)  # 2.0 to 10.0 m/s
    backup["FH"] = fh.round().astype(int)
    return "# " + backup.to_csv(index=False)


def test_wind_speed_column(monkeypatch: pytest.MonkeyPatch) -> None:
    """wind_speed_m_s is converted from 0.1 m/s to m/s and matches the response, not a 0.1 m/s unit slip."""
    text = _knmi_response_with_wind()
    monkeypatch.setattr(
        requests,
        "post",
        lambda *_args, **_kwargs: SimpleNamespace(text=text, raise_for_status=lambda: None),
    )
    params: dict[str, float] = {"weather_data_start_year": 2018, "weather_data_end_year": 2022, "weather_station": 330}
    df = get_raw_weather_data(params)
    wind = df["wind_speed_m_s"].dropna()
    assert len(wind) > 0.99 * len(df)
    assert float(wind.min()) >= 0.0
    assert float(wind.max()) < 45.0
    assert 3.0 < float(wind.mean()) < 10.0
    expected = _parse_knmi_response(text)["FH"] / 10
    # the pipeline may trim or reindex the window edges, so compare the first hours and the mean
    np.testing.assert_allclose(wind.to_numpy()[:100], expected.to_numpy()[:100], rtol=0, atol=1e-9)  # exact /10
    assert float(wind.mean()) == pytest.approx(float(expected.mean()), abs=0.05)
