"""Tests for the import closure the Snakefile declares as each rule's model_src."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING

from scripts.local_imports import local_imports

if TYPE_CHECKING:
    import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_model_stage_reaches_the_heat_balance_but_not_the_plot_helpers(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(ROOT)
    sources = local_imports("scripts/run_cdm_stage.py")

    assert {"cdm/__init__.py", "cdm/thermodynamic.py", "cdm/uhi.py"} <= set(sources)
    assert "cdm/figures_sensitivity.py" not in sources
    assert "scripts/run_cdm_stage.py" not in sources


def test_follows_scripts_notebooks_and_relative_imports(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    package = tmp_path / "pkg"
    package.mkdir()
    (package / "__init__.py").write_text("")
    (package / "core.py").write_text("from . import helper\n")
    (package / "helper.py").write_text("import json\n")
    (package / "unused.py").write_text("")
    cell = {"cell_type": "code", "source": ["%matplotlib inline\n", "from pkg import core\n"]}
    (tmp_path / "analysis.ipynb").write_text(json.dumps({"cells": [cell]}))

    assert local_imports("analysis.ipynb", "absent.py") == ["pkg/__init__.py", "pkg/core.py", "pkg/helper.py"]
