"""Tests for the Habib et al. (2025) UHImax raster fetch."""

from __future__ import annotations

import zipfile
from pathlib import Path

import numpy as np
import pytest
import rasterio

from scripts.gis import fetch_uhi_habib

RASTER = Path("data/input/geodata/UHImax_habib_TheHague_5m.tif")


@pytest.mark.skipif(not RASTER.exists(), reason="raster not fetched yet (network rule)")
def test_habib_raster_is_valid() -> None:
    """The fetched UHImax raster is RD New, 5 m, plausible-valued, and covers The Hague."""
    with rasterio.open(RASTER) as src:
        assert src.crs.to_epsg() == 28992
        assert abs(src.res[0] - 5.0) < 0.01
        band = src.read(1, masked=True)
        valid = band.compressed()
        assert valid.size > 0
        # canopy-air UHImax for a Dutch city: positive, and far below the old 8.3 C surface figure
        assert float(valid.min()) >= 0.0
        assert float(np.percentile(valid, 99)) < 12.0
        # The Hague city-centre coordinate (RD New) must fall inside the raster bounds
        x, y = 81400, 455200
        assert src.bounds.left < x < src.bounds.right
        assert src.bounds.bottom < y < src.bounds.top


def test_extract_member_reextracts_when_size_mismatched(tmp_path: Path) -> None:
    """A dest left over from an interrupted extract (wrong size) is overwritten, not trusted."""
    archive = tmp_path / "archive.zip"
    content = b"hello world"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("member.tif", content)
    dest = tmp_path / "out.tif"
    dest.write_bytes(b"truncated")  # wrong size

    fetch_uhi_habib.extract_member(archive, "member.tif", dest)

    assert dest.read_bytes() == content


def test_extract_member_skips_when_size_matches(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A dest that already matches the member's size is not re-extracted."""
    archive = tmp_path / "archive.zip"
    content = b"hello world"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("member.tif", content)
    dest = tmp_path / "out.tif"
    dest.write_bytes(content)

    calls: list[str] = []
    monkeypatch.setattr(fetch_uhi_habib.shutil, "copyfileobj", lambda *_a, **_k: calls.append("copied"))

    fetch_uhi_habib.extract_member(archive, "member.tif", dest)

    assert calls == []
