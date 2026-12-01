"""Unit tests for the run_cdm_stage helpers."""

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import pytest

from scripts import run_cdm_stage, run_cooling_mix_sensitivity, run_morris_sensitivity, run_sensitivity
from scripts.run_cdm_stage import _drop_array_columns

if TYPE_CHECKING:
    from collections.abc import Callable


def test_drop_array_columns_drops_a_column_whose_first_cell_is_none() -> None:
    """Array columns must be found by scanning, not by iloc[0]: a None first cell hid them before."""
    buildings = pd.DataFrame(
        {
            "scalar": [1.0, 2.0],
            # First cell None, second an array: GeoPackage cannot serialize this column.
            "hourly": [None, np.arange(3)],
        },
    )

    result = _drop_array_columns(buildings)

    assert list(result.columns) == ["scalar"]


def test_drop_array_columns_keeps_plain_object_columns() -> None:
    """String/object columns that never hold arrays must survive."""
    buildings = pd.DataFrame({"id_BAG": ["a", "b"], "value": [1.0, 2.0]})

    result = _drop_array_columns(buildings)

    assert list(result.columns) == ["id_BAG", "value"]


@pytest.mark.parametrize(
    ("entry_point", "argv"),
    [
        (run_cdm_stage.main, ["cooling-demand", "--scenario", "2050"]),
        (run_cdm_stage.main, ["lca", "--scenario", "2050"]),
        (run_sensitivity.main, ["--scenario", "2050"]),
        (run_cooling_mix_sensitivity.main, ["--scenario", "2050"]),
        (run_morris_sensitivity.main, ["--scenario", "2050"]),
    ],
)
def test_unknown_scenario_is_a_usage_error(
    entry_point: Callable[[], object],
    argv: list[str],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A mistyped --scenario must exit 2 at parse time, not reach the parameter lookup as a KeyError."""
    monkeypatch.setattr("sys.argv", ["prog", *argv])

    with pytest.raises(SystemExit) as exc_info:
        entry_point()

    assert exc_info.value.code == 2
    # Other required flags are missing too; the scenario must be the error argparse reports.
    assert "argument --scenario: invalid choice: '2050'" in capsys.readouterr().err
