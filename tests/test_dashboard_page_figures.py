"""The figures the README and the dashboard state in their copy must match the committed scenario data."""

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
COPIED = (
    "README.md",
    "dashboard/scripts/build_scenarios.py",
    "dashboard/src/components",
    "dashboard/src/lib/scenarioMeta.ts",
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
# One case per file the check reads, so a file dropped from page_figures fails here.
@pytest.mark.parametrize(
    ("source", "old", "new"),
    [
        ("README.md", "**+24%** (Medium)", "**+25%** (Medium)"),
        ("README.md", "~64,000 buildings", "~65,000 buildings"),
        ("dashboard/src/components/TodayHero.tsx", "machines (3%)", "machines (4%)"),
        ("dashboard/src/components/TodayHero.tsx", "about 85% of Hague", "about 86% of Hague"),
        ("dashboard/src/components/TodayHero.tsx", 'value: "54%"', 'value: "55%"'),
        ("dashboard/src/components/TodayHero.tsx", "= 486143;", "= 486144;"),
        ("dashboard/src/components/HowItWorks.tsx", "vs 73% of offices", "vs 74% of offices"),
        ("dashboard/src/components/HowItWorks.tsx", "~64,000 buildings", "~99,000 buildings"),
        ("dashboard/src/components/Fork.tsx", "12-fold", "40-fold"),
        ("dashboard/src/components/NearTerm.tsx", "262 to 159 g", "262 to 160 g"),
        ("dashboard/src/components/LcaView.tsx", "3.1 to 4.0 times", "3 to 4 times"),
        ("dashboard/src/components/Coda.tsx", "starting at 23 °C", "starting at 24 °C"),
        ("dashboard/src/lib/scenarioMeta.ts", "drop 28%, to 13.3 kt", "drop 28%, to 13.4 kt"),
        ("dashboard/src/lib/scenarioMeta.ts", 'grid: "159 g CO₂-eq/kWh (stalls)"', 'grid: "160 g CO₂-eq/kWh (stalls)"'),
        ("dashboard/src/lib/scenarioMeta.ts", "+182% new homes", "+180% new homes"),
    ],
)
def test_page_check_fails_when_one_figure_drifts(tmp_path: Path, source: str, old: str, new: str) -> None:
    for name in COPIED:
        original, destination = REPO_ROOT / name, tmp_path / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        if original.is_dir():
            shutil.copytree(original, destination)
        else:
            shutil.copy2(original, destination)
    page = tmp_path / source
    text = page.read_text()
    assert text.count(old) == 1
    page.write_text(text.replace(old, new))

    result = _check(tmp_path)
    assert result.returncode != 0
    assert "page source no longer shows" in result.stderr
