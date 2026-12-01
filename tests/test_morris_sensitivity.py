import sys
from typing import TYPE_CHECKING

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest

from scripts import run_morris_sensitivity as morris

if TYPE_CHECKING:
    from pathlib import Path


def test_morris_reports_linear_effects_in_each_output_unit(monkeypatch: pytest.MonkeyPatch) -> None:
    def evaluate(design: np.ndarray, _static: dict) -> pd.DataFrame:
        return pd.DataFrame({"thermal": 2 * design[:, 0], "grid": -10 * design[:, -1]})

    monkeypatch.setattr(morris, "evaluate_design", evaluate)
    indices = morris.screen({}, "SQ", trajectories=4, seed=0)
    expected = {
        ("thermal", "T_thresh_C"): 6,
        ("grid", morris.GRID_PARAMETER): -2.332,
    }
    # Unscaled effects use the change across each full input range.
    columns = ["output", "parameter", "mu", "mu_star", "sigma"]
    for output, parameter, mu, mu_star, sigma in indices[columns].itertuples(index=False, name=None):
        effect = expected.get((output, parameter), 0)
        assert mu == pytest.approx(effect, abs=1e-12)
        assert mu_star == pytest.approx(abs(effect), abs=1e-12)
        assert sigma == pytest.approx(0, abs=1e-12)
    pd.testing.assert_frame_equal(
        indices,
        morris.screen({}, "SQ", trajectories=4, seed=0),
    )


def test_morris_rejects_nonfinite_responses(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        morris,
        "evaluate_design",
        lambda design, _static: pd.DataFrame({"cooling": np.full(len(design), np.nan)}),
    )
    with pytest.raises(ValueError, match="non-finite model results"):
        morris.screen({}, "SQ", trajectories=2, seed=42)


def test_morris_reuses_demand_for_matching_thermal_inputs(monkeypatch: pytest.MonkeyPatch) -> None:
    thermal_calls = []

    def demand(
        _buildings: pd.DataFrame,
        _weather: pd.DataFrame,
        parameters: dict,
        *_inputs: object,
        **_kw: object,
    ) -> float:
        thermal_calls.append(parameters["T_thresh_C"])
        return parameters["T_thresh_C"]

    def impact(_name: str, grid: float, _parameters: dict, _static: dict, cooling: float) -> dict[str, float]:
        return {"response": cooling + grid}

    monkeypatch.setattr(morris, "run_cooling_demand_stage", demand)
    monkeypatch.setattr(morris, "global_sensitivity_step", impact)
    static = {
        "buildings": pd.DataFrame(),
        "raw_weather_data": pd.DataFrame(),
        "global_parameters": {},
        "building_type_parameters": [],
        "energy_class_parameters": [],
        "multi_directional_solar_radiation_fractions_path": "",
        "presence_load_factors_path": "",
        "workers": 1,
    }
    design = np.array([[23.0, 0.5, 0.0, 0.1], [26.0, 0.5, 0.0, 0.1], [23.0, 0.5, 0.0, 0.2]])

    result = morris.evaluate_design(design, static)
    assert thermal_calls == [23.0, 26.0]
    assert result["response"].to_list() == pytest.approx([23.1, 26.1, 23.2], abs=1e-12)


def test_morris_cli_on_buildings_and_hourly_weather(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    buildings = gpd.read_file("tests/fixtures/bag_2000.gpkg", layer="buildings").head(4)
    buildings["energy_label"] = "A"
    buildings["energy_label_int"] = 1
    stock = tmp_path / "buildings.gpkg"
    buildings.to_file(stock, layer="buildings")

    dates = pd.date_range("2022-01-01", periods=8760, freq="h")
    daytime = (dates.hour >= 6) & (dates.hour < 19)
    weather = tmp_path / "weather.csv"
    pd.DataFrame(
        {
            "date": dates,
            "H": dates.hour + 1,
            "T_outdoor_raw_C": np.where(daytime, 28.0, 20.0),
            "Q": np.where(daytime, 100, 0),
            "wind_speed_m_s": 3.0,
        },
    ).to_csv(weather, index=False)

    output = tmp_path / "results" / "morris.csv"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_morris_sensitivity",
            "--buildings",
            str(stock),
            "--buildings-layer",
            "buildings",
            "--weather-csv",
            str(weather),
            "--solar-fractions",
            "data/input/parameters/multidirectional_solar_radiation_fractions.csv",
            "--presence-load-factors",
            "data/input/parameters/presence_load_factors.csv",
            "--trajectories",
            "2",
            "--workers",
            "1",
            "--output",
            str(output),
        ],
    )
    assert morris.main() == 0
    table = pd.read_csv(output)
    assert len(table) == 20
    assert (table["scenario"] == "SQ").all()
    assert np.isfinite(table[list(morris.INDICES)].to_numpy()).all()
    grid = table[table["parameter"] == morris.GRID_PARAMETER].set_index("output")
    assert grid.loc["Cooling energy demand (kWh/m2)", "mu_star"] == pytest.approx(0, abs=1e-12)
    assert grid.loc["GHG emissions (kg CO2eq/m2)", "mu_star"] > 0


def test_morris_cli_rejects_output_over_model_parameters(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_morris_sensitivity",
            "--buildings",
            "unused.gpkg",
            "--buildings-layer",
            "buildings",
            "--weather-csv",
            "unused.csv",
            "--solar-fractions",
            "unused-solar.csv",
            "--presence-load-factors",
            "unused-presence.csv",
            "--output",
            str(morris.PARAMETERS_TOML),
        ],
    )
    with pytest.raises(SystemExit) as exc_info:
        morris.main()
    assert exc_info.value.code == 2
