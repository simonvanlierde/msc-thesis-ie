"""The figures the dashboard states in its copy must match the committed scenario data."""

import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_page_figures_match_committed_scenarios() -> None:
    subprocess.run(
        [sys.executable, "dashboard/scripts/build_scenarios.py", "--check"],
        cwd=REPO_ROOT,
        check=True,
        timeout=60,
    )
