"""Rebuild tests/fixtures/bag_2000.gpkg from the prepared full stock, without reading energy labels.

Recipe (tests/fixtures/README.md): keep in-use residential and office pands, sort by BAG ID, sample
2,000 rows with pandas ``random_state=42``, sort by BAG ID again. Only the open dataset columns are
read, so no EP-Online value reaches the fixture. Also writes provenance.json and the fixture's
SHA256SUMS line. Rebuilding from the same source gives the same bytes.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import geopandas as gpd
import pyogrio

from cdm.readers import MODELLED_END_USE_FILTER
from scripts.build_dataset_release import FIELDS, sha256

FIXTURE_DIR = Path("tests/fixtures")
SAMPLE_ROWS = 2000
RANDOM_STATE = 42
LAYER = "buildings"
# GeoPackage stamps each write in gpkg_contents.last_change; a fixed stamp makes rebuilds byte-identical.
WRITE_DATE = "2026-12-01T00:00:00.000Z"


def build_fixture(source: Path, layer: str, output: Path) -> gpd.GeoDataFrame:
    """Sample the fixture rows from ``source`` and write them to ``output``."""
    stock = gpd.read_file(
        source,
        layer=layer,
        columns=list(FIELDS),
        where=f"status = 'Pand in gebruik' AND {MODELLED_END_USE_FILTER}",
    )
    stock = stock.sort_values("id_BAG", kind="stable").reset_index(drop=True)
    sample = stock.sample(n=SAMPLE_ROWS, random_state=RANDOM_STATE).sort_values("id_BAG", kind="stable")[
        [*FIELDS, "geometry"]
    ]
    output.unlink(missing_ok=True)
    pyogrio.set_gdal_config_options({"OGR_CURRENT_DATE": WRITE_DATE})
    sample.to_file(output, layer=LAYER, driver="GPKG")
    return sample


def main() -> None:
    """Build the fixture and record its provenance."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        type=Path,
        default=Path("results/geodata/BAG_buildings_with_residence_data_full.gpkg"),
    )
    parser.add_argument("--layer", default="BAG_buildings_full")
    parser.add_argument("--fixture-dir", type=Path, default=FIXTURE_DIR)
    args = parser.parse_args()

    output = args.fixture_dir / "bag_2000.gpkg"
    build_fixture(args.source, args.layer, output)
    provenance = {
        "source_path": "results/geodata/BAG_buildings_with_residence_data_full.gpkg",
        "source_sha256": sha256(args.source),
        "sample_rows": SAMPLE_ROWS,
        "random_state": RANDOM_STATE,
        "label_source": "independent synthetic cycle in test; no EP-Online columns read",
        "fixture_sha256": sha256(output),
    }
    (args.fixture_dir / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    sums = args.fixture_dir / "SHA256SUMS"
    lines = [line for line in sums.read_text().splitlines() if not line.endswith("*bag_2000.gpkg")]
    sums.write_text("\n".join([f"{provenance['fixture_sha256']} *bag_2000.gpkg", *lines]) + "\n")


if __name__ == "__main__":
    main()
