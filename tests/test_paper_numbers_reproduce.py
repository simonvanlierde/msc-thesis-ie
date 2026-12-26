"""Snakemake's paper_numbers rule must reproduce the pinned paper_numbers.json.

The rule's inputs are the per-archetype scenario results. The current ones come from the
full pipeline on the real BAG stock, which CI does not have, so this test runs the rule on
the committed reference results in data/output/ instead. That checks scripts/paper_numbers.py
and its Snakemake wiring, not the model: a change to the model does not move these numbers.
The SQ city hourly demand is a synthetic two-year series. The rest of `snakemake paper` (the F2 figure) needs the per-building GeoPackage, so it is left out.

To repin after an intended change to paper_numbers.py, copy the rule's new JSON over
tests/paper_numbers_pinned.json.
"""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).parents[1]
REFERENCE_RESULTS_DIR = REPO_ROOT / "data/output"
PINNED = REPO_ROOT / "tests/paper_numbers_pinned.json"
SCENARIOS = ["SQ", "2030", "2050_L", "2050_M", "2050_H"]


def _flat(node: object, path: str = "") -> dict[str, object]:
    """Flatten nested JSON to {path: leaf}; approx() rejects nested dicts."""
    if isinstance(node, dict):
        return {k: v for key, child in node.items() for k, v in _flat(child, f"{path}/{key}").items()}
    if isinstance(node, list):
        return {k: v for i, child in enumerate(node) for k, v in _flat(child, f"{path}/{i}").items()}
    return {path: node}


# The rule must read the files of the configured subset, not hard-coded _full ones.
@pytest.mark.parametrize("subset", ["full", "sample"])
def test_snakemake_paper_numbers_matches_pinned_json(tmp_path: Path, subset: str, stock_gpkg: Path) -> None:
    # The coverage share comes from the six-pand stock fixture, at the path the rule reads.
    assert stock_gpkg.parent == tmp_path / "geodata"
    for scenario in SCENARIOS:
        shutil.copy(
            REFERENCE_RESULTS_DIR / f"CDM_results_{scenario}_full.csv",
            tmp_path / f"CDM_results_{scenario}_{subset}.csv",
        )
    # Two years of city demand peaking at 2 and 4 MWh: a coincident peak of 3,000 kW.
    city_hourly = tmp_path / "intermediate" / f"city_hourly_cooling_SQ_{subset}.csv"
    city_hourly.parent.mkdir()
    demand_Wh = [0.0] * (2 * 8760)
    demand_Wh[100], demand_Wh[8760 + 100] = 2e6, 4e6
    city_hourly.write_text("Q_cooling_demand_Wh\n" + "\n".join(map(str, demand_Wh)) + "\n")
    output = tmp_path / ("paper_numbers.json" if subset == "full" else f"paper_numbers_{subset}.json")

    # --nolock: a pipeline run in the same checkout must not block (or be blocked by) the test.
    # --drop-metadata: keep the test's run out of .snakemake's rerun records.
    # Copied reference CSVs must not schedule producers when upstream raw caches are stale.
    subprocess.run(  # noqa: S603 -- fixed argv, no user input
        [
            sys.executable,
            "-m",
            "snakemake",
            "--cores",
            "1",
            "--nolock",
            "--drop-metadata",
            "--allowed-rules",
            "paper_numbers",
            "--config",
            f"results_dir={tmp_path}",
            f"building_subset={subset}",
            "--",
            str(output),
        ],
        cwd=REPO_ROOT,
        env={**os.environ, "XDG_CACHE_HOME": str(tmp_path / ".cache")},
        check=True,
        # NOTE: guards against a hung Snakemake (--allowed-rules already blocks downloads); 120 s leaves
        # room for a loaded host.
        timeout=120,
    )

    # rel=1e-9: summation order shifts floats at ~1e-15 relative across dependency bumps.
    assert _flat(json.loads(output.read_text())) == pytest.approx(_flat(json.loads(PINNED.read_text())), rel=1e-9)
