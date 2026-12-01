"""The figures the dashboard states in its copy must match the committed scenario data."""

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
COPIED = (
    "dashboard/scripts/build_scenarios.py",
    "dashboard/src/components/TodayHero.tsx",
    "dashboard/src/components/HowItWorks.tsx",
    "dashboard/public/data/scenarios.json",
    "data/input/parameters",
)


def _check(root: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "dashboard/scripts/build_scenarios.py", "--check"],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )


def test_page_figures_match_committed_scenarios() -> None:
    result = _check(REPO_ROOT)
    assert result.returncode == 0, result.stdout + result.stderr


# Each edit changes one figure in one place; a plain "3%" or "85%" search would still find it elsewhere.
@pytest.mark.parametrize(
    ("component", "old", "new"),
    [
        ("TodayHero.tsx", "machines (3%)", "machines (4%)"),
        ("TodayHero.tsx", "about 85% of Hague", "about 86% of Hague"),
        ("TodayHero.tsx", 'value: "54%"', 'value: "55%"'),
        ("HowItWorks.tsx", "vs 73% of offices", "vs 74% of offices"),
    ],
)
def test_page_check_fails_when_one_figure_drifts(tmp_path: Path, component: str, old: str, new: str) -> None:
    for name in COPIED:
        source, destination = REPO_ROOT / name, tmp_path / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        if source.is_dir():
            shutil.copytree(source, destination)
        else:
            shutil.copy2(source, destination)
    page = tmp_path / "dashboard/src/components" / component
    text = page.read_text()
    assert text.count(old) == 1
    page.write_text(text.replace(old, new))

    result = _check(tmp_path)
    assert result.returncode != 0
    assert "page source no longer shows" in result.stderr
