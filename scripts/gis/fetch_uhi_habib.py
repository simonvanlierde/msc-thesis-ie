"""Extract the Habib et al. (2025) 5 m UHImax raster for a city from the 4TU archive.

4TU serves the whole 99-municipality dataset as a single ~4.5 GB archive
(``UHI_NL.zip``) rather than per-municipality downloads.
``sourceledger fetch --only habib-uhi`` downloads and checksums it; this extracts
only the city's UHImax member, reprojects to EPSG:28992 if needed, and writes
the model input raster. License: CC BY-SA 4.0 (attribution required in the
paper's data statement).
"""

from __future__ import annotations

import argparse
import shutil
import zipfile
from pathlib import Path

import rasterio
from rasterio.crs import CRS  # ty: ignore[import-not-found]  # NOTE: compiled module without stubs since rasterio 1.5
from rasterio.warp import Resampling, calculate_default_transform, reproject

RD_NEW_EPSG = 28992
RD_NEW = CRS.from_epsg(RD_NEW_EPSG)


def extract_member(archive_path: Path, member: str, dest: Path) -> None:
    """Extract a single member (The Hague's UHImax GeoTIFF) from the national zip.

    Skips re-extraction only when a cached dest already matches the member's
    uncompressed size, so a partial extract from an interrupted run is redone
    rather than treated as valid.
    """
    with zipfile.ZipFile(archive_path) as zf:
        info = zf.getinfo(member)
        if dest.exists() and dest.stat().st_size == info.file_size:
            return
        dest.parent.mkdir(parents=True, exist_ok=True)
        with zf.open(member) as src, dest.open("wb") as fh:
            shutil.copyfileobj(src, fh)


def ensure_rd_new(src_path: Path, out_path: Path) -> None:
    """Write out_path in EPSG:28992, reprojecting only if the source differs."""
    with rasterio.open(src_path) as src:
        if src.crs is not None and src.crs.to_epsg() == RD_NEW_EPSG:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src_path, out_path)
            return
        transform, width, height = calculate_default_transform(src.crs, RD_NEW, src.width, src.height, *src.bounds)
        meta = src.meta | {"crs": RD_NEW, "transform": transform, "width": width, "height": height}
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with rasterio.open(out_path, "w", **meta) as dst:
            reproject(
                source=rasterio.band(src, 1),
                destination=rasterio.band(dst, 1),
                resampling=Resampling.bilinear,
            )


def main() -> None:
    """Extract and normalize the Habib UHImax raster."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", type=Path, required=True, help="The fetched national UHI_NL zip.")
    parser.add_argument("--zip-member", required=True, help="Path inside the archive to The Hague's UHImax GeoTIFF.")
    parser.add_argument("--cache-dir", type=Path, default=Path("data/raw/habib_uhi"), help="Extraction directory.")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    extracted = args.cache_dir / Path(args.zip_member).name
    extract_member(args.archive, args.zip_member, extracted)

    ensure_rd_new(extracted, args.output)


if __name__ == "__main__":
    main()
