"""Tests for the import closure the Snakefile declares as each rule's model_src."""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

from scripts.local_imports import local_imports

ROOT = Path(__file__).resolve().parents[1]
SNAKEFILE = (ROOT / "Snakefile").read_text()
DASHBOARD_SCRIPTS = re.findall(r'"(dashboard/scripts/\w+\.py)"', SNAKEFILE)
ENTRY_POINTS = [*re.findall(r'local_imports\("([^"]+)"\)', SNAKEFILE), *DASHBOARD_SCRIPTS]

# Imports an entry point the way its rule runs it (a notebook's import statements, a script as a
# module without its __main__ block) and prints every repository file Python loaded.
LOADED_MODULES = """
import ast, importlib, json, sys
from pathlib import Path

entry = sys.argv[1]
if entry.endswith(".ipynb"):
    for cell in json.loads(Path(entry).read_text())["cells"]:
        if cell["cell_type"] == "code":
            for node in ast.parse("".join(cell["source"])).body:
                if isinstance(node, (ast.Import, ast.ImportFrom)):
                    exec(compile(ast.Module([node], []), entry, "exec"), {})
else:
    importlib.import_module(entry.removesuffix(".py").replace("/", "."))
root = Path.cwd().resolve()
for module in list(sys.modules.values()):
    path = Path(getattr(module, "__file__", None) or "/").resolve()
    if path.is_relative_to(root) and ".venv" not in path.parts:
        print(path.relative_to(root))
"""


def test_model_stage_reaches_the_heat_balance_but_not_the_plot_helpers(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(ROOT)
    sources = local_imports("scripts/run_cdm_stage.py")

    assert {"cdm/__init__.py", "cdm/solar.py", "cdm/thermodynamic.py", "cdm/uhi.py"} <= set(sources)
    assert "cdm/figures_sensitivity.py" not in sources
    assert "scripts/run_cdm_stage.py" not in sources
    # `python -m scripts.run_cdm_stage` runs the package __init__ first.
    assert "scripts/__init__.py" in sources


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


def test_snakefile_entry_points_are_all_found() -> None:
    # Every local_imports(...) call is a literal path or the dashboard script list.
    calls = re.findall(r"^[^#\n]*local_imports\(", SNAKEFILE, re.MULTILINE)
    assert len(calls) == len(ENTRY_POINTS) - len(DASHBOARD_SCRIPTS) + 1
    assert len(DASHBOARD_SCRIPTS) == 3


@pytest.mark.parametrize("entry_point", sorted(set(ENTRY_POINTS)))
def test_runtime_imports_are_declared(entry_point: str, monkeypatch: pytest.MonkeyPatch) -> None:
    result = subprocess.run(  # noqa: S603
        [sys.executable, "-c", LOADED_MODULES, entry_point],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
        timeout=300,
    )
    loaded = set(result.stdout.split()) - {entry_point}
    monkeypatch.chdir(ROOT)

    assert loaded <= set(local_imports(entry_point))


@pytest.mark.parametrize(
    ("name", "text"),
    [
        ("loader.py", "import importlib\nimportlib.import_module('pkg.core')\n"),
        ("runner.py", "import runpy\nrunpy.run_path('other.py')\n"),
        ("notebook.ipynb", json.dumps({"cells": [{"cell_type": "code", "source": ["%run other.py\n"]}]})),
    ],
)
def test_refuses_loads_it_cannot_follow(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str, text: str) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / name).write_text(text)

    with pytest.raises(ValueError, match="cannot follow"):
        local_imports(name)
