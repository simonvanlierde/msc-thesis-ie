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
    "dashboard/index.html",
    "docs/methods.md",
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


def _copy_inputs(root: Path) -> None:
    for name in COPIED:
        original, destination = REPO_ROOT / name, root / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        if original.is_dir():
            shutil.copytree(original, destination)
        else:
            shutil.copy2(original, destination)


def test_page_figures_match_committed_scenarios() -> None:
    result = _check(REPO_ROOT)
    assert result.returncode == 0, result.stdout + result.stderr


# Each edit changes one figure in one place; a plain "3%" or "85%" search would still find it elsewhere.
# One case per file the check reads, so a file dropped from page_figures fails here.
@pytest.mark.parametrize(
    ("source", "old", "new"),
    [
        ("README.md", "**+32%** (Medium)", "**+33%** (Medium)"),
        ("README.md", "covers the **81%**", "covers the **80%**"),
        ("README.md", "~63,000 buildings", "~65,000 buildings"),
        ("README.md", "electricity grid (262 g", "electricity grid (263 g"),
        ("README.md", "2021\N{EN DASH}2025 weather", "2020\N{EN DASH}2025 weather"),
        ("dashboard/src/components/HowItWorks.tsx", "above 25 °C", "above 24 °C"),
        ("dashboard/src/components/TodayHero.tsx", "machines (3%)", "machines (4%)"),
        ("dashboard/src/components/TodayHero.tsx", "about 85% of Hague", "about 86% of Hague"),
        ("dashboard/src/components/TodayHero.tsx", 'value: "63%"', 'value: "64%"'),
        ("dashboard/src/components/TodayHero.tsx", "= 467832;", "= 467833;"),
        ("dashboard/src/components/HowItWorks.tsx", "vs 76% of offices", "vs 77% of offices"),
        ("dashboard/src/components/HowItWorks.tsx", "~63,000 buildings", "~99,000 buildings"),
        ("dashboard/src/components/Fork.tsx", "13-fold", "40-fold"),
        ("dashboard/src/components/LcaView.tsx", "reach 3.3 to", "reach 3.2 to"),
        ("dashboard/index.html", "cause 66% of its", "cause 67% of its"),
        ("docs/methods.md", "is 1,077 MW", "is 1,078 MW"),
        ("dashboard/src/components/Coda.tsx", "starting at 23 °C", "starting at 24 °C"),
        ("dashboard/src/lib/scenarioMeta.ts", "average 0.3 °C warmer", "average 0.4 °C warmer"),
        ("dashboard/src/lib/scenarioMeta.ts", 'grid: "159 g CO₂-eq/kWh (stalls)"', 'grid: "160 g CO₂-eq/kWh (stalls)"'),
        ("dashboard/src/lib/scenarioMeta.ts", "+182% new homes", "+180% new homes"),
        ("dashboard/src/lib/scenarioMeta.ts", "GWP 809", "GWP 810"),
    ],
)
def test_page_check_fails_when_one_figure_drifts(tmp_path: Path, source: str, old: str, new: str) -> None:
    _copy_inputs(tmp_path)
    page = tmp_path / source
    text = page.read_text()
    assert text.count(old) == 1
    page.write_text(text.replace(old, new))

    result = _check(tmp_path)
    assert result.returncode != 0
    assert "page source no longer shows" in result.stderr


# Both values stay in scenarioMeta.ts, only under the wrong scenario: a file-wide search misses this.
@pytest.mark.parametrize(
    ("a", "b"),
    [
        ("Cools at 26 °C", "Cools at 23 °C"),  # 2050 Low and High comfort
        ('grid: "29 g', 'grid: "42 g'),  # 2050 Low and Medium grid
        ("+0.6 °C summer", "+1.3 °C summer"),  # 2050 Low and High warming
    ],
)
def test_page_check_fails_when_two_scenarios_swap_values(tmp_path: Path, a: str, b: str) -> None:
    _copy_inputs(tmp_path)
    meta = tmp_path / "dashboard/src/lib/scenarioMeta.ts"
    text = meta.read_text()
    assert text.count(a) == text.count(b) == 1
    meta.write_text(text.replace(a, "\0").replace(b, a).replace("\0", b))

    result = _check(tmp_path)
    assert result.returncode != 0
    assert "page source no longer shows" in result.stderr
