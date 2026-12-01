import json
import subprocess
import sys
from typing import TYPE_CHECKING

import geopandas as gpd
import pytest

from scripts import profile_sensitivity

if TYPE_CHECKING:
    from pathlib import Path


def test_empty_workload_is_rejected_before_writing(tmp_path: Path) -> None:
    profile = tmp_path / "invalid.prof"
    result = subprocess.run(  # noqa: S603 - Fixed interpreter and module; paths come from pytest.
        [
            sys.executable,
            "-m",
            "scripts.profile_sensitivity",
            "--source",
            "missing.gpkg",
            "--profile",
            str(profile),
            "sensitivity",
            "--steps",
            "0",
        ],
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode == 2
    assert "--steps" in result.stderr
    assert not result.stdout
    assert not profile.exists()


def test_missing_source_uses_io_exit_code(tmp_path: Path) -> None:
    result = subprocess.run(  # noqa: S603 - Fixed interpreter and module; paths come from pytest.
        [
            sys.executable,
            "-m",
            "scripts.profile_sensitivity",
            "--source",
            str(tmp_path / "missing.gpkg"),
            "--profile",
            str(tmp_path / "missing.prof"),
            "sensitivity",
        ],
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode == 3
    assert result.stderr.startswith("error:")
    assert "Traceback" not in result.stderr
    assert not result.stdout


# 21 cap steps round to 20 whole percentiles, so the cap sweep returns fewer rows than steps.
@pytest.mark.parametrize(
    ("variable", "steps"),
    [
        ("T_thresh_C", 2),
        ("SEER", 2),
        ("market_penetration", 2),
        ("peak_cooling_percentile_cap", 2),
        ("peak_cooling_percentile_cap", 21),
    ],
)
def test_real_sensitivity_profile_is_offline_and_complete(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    variable: str,
    steps: int,
) -> None:
    buildings = gpd.read_file("tests/fixtures/bag_2000.gpkg", layer="buildings").head(4)
    buildings["energy_label"] = "A"
    buildings["energy_label_int"] = 1
    source = tmp_path / "stock.gpkg"
    buildings.to_file(source, layer="BAG_buildings_full", driver="GPKG")
    profile = tmp_path / "case.prof"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "profile",
            "--source",
            str(source),
            "--profile",
            str(profile),
            "sensitivity",
            "--sample",
            "2",
            "--steps",
            str(steps),
            "--variable",
            variable,
        ],
    )
    assert profile_sensitivity.main() == 0
    report = json.loads(capsys.readouterr().out)
    assert report["workload"]["buildings"] == 2
    assert report["workload"]["weather_hours"] == 8760
    assert report["workload"]["steps"] == steps
    assert report["workload"]["variable"] == variable
    assert report["peak_rss_mib"] > 0
    assert report["wall_seconds"] > 0
    assert profile.stat().st_size > 0
    # A second run must preserve the original profile instead of truncating it.
    original = profile.read_bytes()
    assert profile_sensitivity.main() == 3
    assert profile.read_bytes() == original
    assert f"{profile} exists; choose a new --profile" in capsys.readouterr().err


@pytest.mark.parametrize("name", ["release", "release.v0.1"])
def test_profile_cannot_overwrite_measured_archive(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    name: str,
) -> None:
    output = tmp_path / name
    archive = tmp_path / f"{name}.zip"
    buildings = gpd.read_file("tests/fixtures/bag_2000.gpkg", layer="buildings").head(2)
    source = tmp_path / "stock.gpkg"
    buildings.to_file(source, layer="BAG_buildings_full", driver="GPKG")
    monkeypatch.setattr(
        sys,
        "argv",
        ["profile", "--source", str(source), "--profile", str(archive), "package", "--output", str(output)],
    )
    with pytest.raises(SystemExit) as error:
        profile_sensitivity.main()
    assert error.value.code == 2
    assert not output.exists()
    assert not archive.exists()


@pytest.mark.parametrize(
    "relative_profile",
    ["release", "release/run.prof", "release-review", "release-review/run.prof"],
)
def test_profile_cannot_create_package_output_directory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    relative_profile: str,
) -> None:
    output = tmp_path / "release"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "profile",
            "--source",
            "missing.gpkg",
            "--profile",
            str(tmp_path / relative_profile),
            "package",
            "--output",
            str(output),
        ],
    )
    with pytest.raises(SystemExit) as error:
        profile_sensitivity.main()
    assert error.value.code == 2
    assert not output.exists()
    assert not (tmp_path / "release-review").exists()


def _stock(tmp_path: Path, rows: int) -> Path:
    buildings = gpd.read_file("tests/fixtures/bag_2000.gpkg", layer="buildings").head(rows)
    buildings["energy_label"] = "A"
    buildings["energy_label_int"] = 1
    source = tmp_path / "stock.gpkg"
    buildings.to_file(source, layer="BAG_buildings_full", driver="GPKG")
    return source


def _run(monkeypatch: pytest.MonkeyPatch, source: Path, profile: Path, *extra: str) -> int:
    monkeypatch.setattr(
        sys,
        "argv",
        ["profile", "--source", str(source), "--profile", str(profile), "sensitivity", *extra],
    )
    return profile_sensitivity.main()


def test_two_year_weather_window(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    rc = _run(
        monkeypatch,
        _stock(tmp_path, 4),
        tmp_path / "w.prof",
        "--sample",
        "2",
        "--steps",
        "2",
        "--weather-years",
        "2",
    )
    assert rc == 0
    workload = json.loads(capsys.readouterr().out)["workload"]
    assert workload["weather_hours"] == 17520
    assert workload["weather_years"] == 2


@pytest.mark.parametrize("bad", [["--weather-years", "0"], ["--weather-years", "6"], ["--variable", "bogus"]])
def test_invalid_choice_is_usage_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    bad: list[str],
) -> None:
    profile = tmp_path / "bad.prof"
    with pytest.raises(SystemExit) as error:
        _run(monkeypatch, tmp_path / "missing.gpkg", profile, *bad)
    assert error.value.code == 2
    assert bad[0] in capsys.readouterr().err
    assert not profile.exists()


def test_empty_filtered_stock_exits_one(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    profile = tmp_path / "empty.prof"
    assert _run(monkeypatch, _stock(tmp_path, 0), profile) == 1
    captured = capsys.readouterr()
    assert captured.err.startswith("error: no modelled buildings")
    assert not captured.out
    assert not profile.exists()


def test_unknown_layer_exits_three(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    profile = tmp_path / "layer.prof"
    assert _run(monkeypatch, _stock(tmp_path, 2), profile, "--layer", "nope") == 3
