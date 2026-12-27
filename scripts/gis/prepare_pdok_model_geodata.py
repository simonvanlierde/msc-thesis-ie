"""Prepare model geodata from PDOK BAG and 3D Basisvoorziening sources."""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import zipfile
from pathlib import Path
from typing import cast

import geopandas as gpd
import numpy as np
import pandas as pd
import pyogrio

from cdm.directions import FACADE_EXPOSED_COLUMNS
from cdm.facades import exposed_facades

ENERGY_LABEL_TO_INT = {
    "A+++++": 1,
    "A++++": 2,
    "A+++": 3,
    "A++": 4,
    "A+": 5,
    "A": 6,
    "B": 7,
    "C": 8,
    "D": 9,
    "E": 10,
    "F": 11,
    "G": 12,
}


def _first_existing_column(columns: pd.Index, candidates: list[str], purpose: str) -> str:
    normalized = {column.lower(): column for column in columns}
    for candidate in candidates:
        if candidate.lower() in normalized:
            return normalized[candidate.lower()]
    msg = f"Could not find {purpose} column. Tried {candidates}. Available columns: {list(columns)}"
    raise ValueError(msg)


# The only BAG verblijfsobject attributes the model needs, out of the 28 the fetch stores.
RESIDENCE_SOURCE_COLUMNS = ["identificatie", "oppervlakte", "gebruiksdoel", "status"]

_EP_WANTED_COLUMNS = {"bagverblijfsobjectid", "energieklasse", "registratiedatum", "opnamedatum"}
_MAX_PREAMBLE_SCAN = 20  # preamble is 2 rows in practice; scan a few extra for drift


# BAG pand id column in the 3D Basisvoorziening height tiles.
PAND_ID_COLUMNS = ["identificatie", "bagpandid", "id_bag"]
# Median LoD2.2 volume over part area x roof height that reads the roof as height above the ground
# (0.988 over the 2025 Hague stock).
_ROOF_VOLUME_RATIO = (0.9, 1.1)


def _ep_header_skiprows(path: Path) -> int:
    """Locate the EP-Online CSV header row (the export begins with a short key;value preamble)."""
    with path.open(encoding="utf-8", errors="replace") as handle:
        for index, line in enumerate(handle):
            if "bagverblijfsobjectid" in line.lower():
                return index
            if index > _MAX_PREAMBLE_SCAN:
                break
    return 0


def _read_ep_online_labels(path: Path) -> pd.DataFrame:
    """Read the two needed columns from the semicolon-separated EP-Online export (~1.5 GB uncompressed)."""
    return pd.read_csv(
        path,
        sep=";",
        skiprows=_ep_header_skiprows(path),
        dtype="str",
        usecols=lambda name: name.strip().lower() in _EP_WANTED_COLUMNS,
    )


def _tile_bbox(gpkg_path: Path, boundary: gpd.GeoDataFrame | None) -> tuple[float, float, float, float] | None:
    """Boundary extent in the tile's own CRS, which is what pyogrio's bbox filter requires."""
    if boundary is None:
        return None
    crs = pyogrio.read_info(gpkg_path)["crs"]  # cheap: metadata only, no features read
    return tuple(boundary.to_crs(crs).total_bounds)


def _read_height_tiles(manifest_path: Path, boundary: gpd.GeoDataFrame | None = None) -> gpd.GeoDataFrame:
    manifest = json.loads(manifest_path.read_text())
    frames = []
    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir_path = Path(tmpdir)
        for tile in manifest["tiles"]:
            local_path = Path(tile["local_path"])
            if local_path.suffix.lower() == ".zip":
                with zipfile.ZipFile(local_path) as archive:
                    archive.extractall(tmpdir_path / local_path.stem)
                gpkg_paths = sorted((tmpdir_path / local_path.stem).rglob("*.gpkg"))
            else:
                gpkg_paths = [local_path]
            if not gpkg_paths:
                msg = f"No GeoPackage found in {local_path}"
                raise ValueError(msg)
            # Let OGR drop out-of-city features before they ever reach pandas.
            frames.extend(gpd.read_file(gpkg_path, bbox=_tile_bbox(gpkg_path, boundary)) for gpkg_path in gpkg_paths)

    if not frames:
        msg = "No PDOK 3D height tile data was loaded."
        raise ValueError(msg)
    return gpd.GeoDataFrame(pd.concat(frames, ignore_index=True), crs=frames[0].crs)


def _prepare_buildings(height_tiles: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    # Candidate names verified against a 2025 PDOK 3D Basisvoorziening
    # ``hoogtestatistieken_gebouwen`` tile (layer "buildings"): BAG id is
    # ``identificatie``, status ``status``, build year ``oorspronkelijkbouwjaar``,
    # the ground ``rf_h_ground`` (m NAP) and the roof ``rf_h_roof_70p``, the 70th percentile roof.
    # Kadaster's product description (https://3d.kadaster.nl/productbeschrijving/, table 2) gives the
    # roof percentiles in m NAP, but the 2025 data has them above the ground: in tile 30DN2, 54% of parts
    # have a roof minimum below their ground, and the median ``rf_volume_lod22`` / sum(part area x 70p)
    # is 0.989 read above the ground against 1.494 read as NAP. ``rf_h_roof_ridge`` is in NAP.
    # _check_roof_datum stops the prep if a release moves the percentiles to NAP. NAP roof fields such
    # as 3DBAG's ``b3_h_dak_70p`` must not match here.
    bag_id = _first_existing_column(height_tiles.columns, PAND_ID_COLUMNS, "BAG pand id")
    status = _first_existing_column(height_tiles.columns, ["status", "pandstatus"], "building status")
    construction_year = _first_existing_column(
        height_tiles.columns,
        ["oorspronkelijkbouwjaar", "bouwjaar", "construction_year"],
        "construction year",
    )
    ground = _first_existing_column(height_tiles.columns, ["rf_h_ground"], "ground elevation")
    roof = _first_existing_column(height_tiles.columns, ["rf_h_roof_70p"], "roof height above ground")

    buildings = height_tiles.rename(
        columns={
            bag_id: "id_BAG",
            status: "status",
            construction_year: "construction_year",
            ground: "ground_elevation_m",
            roof: "roof_height_m",
        },
    ).copy()
    buildings["status"] = buildings["status"].replace({"bestaand": "Pand in gebruik", "Bestaand": "Pand in gebruik"})
    _check_roof_datum(cast("gpd.GeoDataFrame", buildings))
    buildings = _dissolve_parts(cast("gpd.GeoDataFrame", buildings))
    no_ground = buildings.loc[~np.isfinite(buildings["ground_elevation_m"].to_numpy(dtype=float)), "id_BAG"]
    if len(no_ground):
        msg = f"{len(no_ground)} pands have no finite ground elevation ({ground}), first: {list(no_ground[:5])}"
        raise ValueError(msg)
    # Every pand with a height is a neighbour, not only the modelled homes and offices; pands outside the
    # city were clipped away and pands without a height dropped, so walls to them stay exposed.
    facades, buildings["perimeter_exposed_m"] = exposed_facades(
        buildings.geometry.to_numpy(),
        buildings["ground_elevation_m"].to_numpy(dtype=float),
        buildings["height_m"].to_numpy(dtype=float),
    )
    buildings[list(FACADE_EXPOSED_COLUMNS)] = facades
    return buildings


def _check_roof_datum(parts: gpd.GeoDataFrame) -> None:
    """Stop when the roof heights do not read as heights above the ground.

    Compares each pand's LoD2.2 volume with its parts' area times their positive roof height. Read
    above the ground, the median ratio is about 1; roof heights in m NAP would put it near
    1 + ground / height and add the ground level to every height. Skipped when no pand carries both.
    """
    if "rf_volume_lod22" not in parts:
        return
    height = parts["roof_height_m"].astype(float)
    extruded = (parts.geometry.area * height.where(height > 0, 0.0)).groupby(parts["id_BAG"]).sum()
    lod22 = parts.groupby("id_BAG")["rf_volume_lod22"].first().astype(float)
    ratio = (lod22 / extruded.where(extruded > 0)).dropna()
    if len(ratio) and not _ROOF_VOLUME_RATIO[0] <= ratio.median() <= _ROOF_VOLUME_RATIO[1]:
        msg = (
            f"Median LoD2.2 volume over part area x roof height is {ratio.median():.3f}, outside "
            f"{_ROOF_VOLUME_RATIO}: the roof heights may no longer be above the ground (m NAP?)"
        )
        raise ValueError(msg)


def _dissolve_parts(parts: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Merge the LoD2.2 roof parts of each BAG pand into one building with a positive height.

    The height is the summed volume of the parts with a positive roof height over the merged footprint,
    so the pand keeps that volume; parts with a roof height of zero or less add footprint but no volume.
    When no part has a positive roof height, the pand's LoD2.2 volume (the same on every part) over its
    footprint is used instead. Pands with neither are dropped and counted in the log.
    """
    part_height = parts["roof_height_m"].astype(float)
    valid = part_height > 0
    # The other rf_* columns describe one roof part, and nothing downstream reads them.
    part_columns = [column for column in parts.columns if column.startswith("rf_") and column != "rf_volume_lod22"]
    part_columns.append("roof_height_m")
    parts = cast(
        "gpd.GeoDataFrame",
        parts.drop(columns=part_columns).assign(_valid_volume=(parts.geometry.area * part_height).where(valid, 0.0)),
    )
    # Every remaining attribute is the same on all parts of a pand.
    aggfunc = {
        column: "sum" if column == "_valid_volume" else "first"
        for column in parts.columns.drop(["id_BAG", parts.geometry.name])
    }
    buildings = parts.dissolve(by="id_BAG", aggfunc=aggfunc, as_index=False)

    buildings["floor_area_ground_m2"] = buildings.geometry.area
    buildings["height_m"] = (
        buildings["_valid_volume"].where(buildings["_valid_volume"] > 0) / buildings["floor_area_ground_m2"]
    )
    if "rf_volume_lod22" in buildings:
        buildings["height_m"] = buildings["height_m"].fillna(
            buildings["rf_volume_lod22"] / buildings["floor_area_ground_m2"],
        )
    keep = buildings["height_m"] > 0
    print(f"Dropped {(~keep).sum()} of {len(buildings)} pands with no positive height.", file=sys.stderr)  # noqa: T201
    buildings = buildings[keep].drop(columns="_valid_volume").reset_index(drop=True)
    buildings["roof_elevation_m"] = buildings["ground_elevation_m"].astype(float) + buildings["height_m"]
    buildings["volume_m3"] = buildings["floor_area_ground_m2"] * buildings["height_m"]
    return buildings


def _prepare_residences(residences_path: Path, energy_labels_path: Path) -> gpd.GeoDataFrame:
    # Only 4 of the source's 28 attribute columns are used. pyogrio silently ignores
    # names it cannot find, so validate against the real schema before reading.
    available = set(pyogrio.read_info(residences_path)["fields"])
    missing = [column for column in RESIDENCE_SOURCE_COLUMNS if column not in available]
    if missing:
        msg = f"BAG verblijfsobject data is missing columns {missing}. Available columns: {sorted(available)}"
        raise ValueError(msg)

    residences = gpd.read_file(residences_path, columns=RESIDENCE_SOURCE_COLUMNS)
    residences = residences.rename(
        columns={
            "identificatie": "id_BAG",
            "oppervlakte": "floor_area_m2",
            "gebruiksdoel": "end_use",
        },
    )
    residences = residences[["id_BAG", "floor_area_m2", "status", "end_use", "geometry"]]
    residences = residences[residences["status"] == "Verblijfsobject in gebruik"].copy()

    labels = _read_ep_online_labels(energy_labels_path)
    label_id = _first_existing_column(
        labels.columns,
        ["BAGVerblijfsobjectID", "bagverblijfsobjectid"],
        "EP-Online BAG verblijfsobject id",
    )
    label_value = _first_existing_column(
        labels.columns,
        ["Energieklasse", "energieklasse", "energy_label"],
        "EP-Online energy label",
    )
    dates = {
        _first_existing_column(labels.columns, [name], f"EP-Online {name}"): column
        for name, column in (("Registratiedatum", "registered"), ("Opnamedatum", "recorded"))
    }
    labels = labels.rename(columns={label_id: "id_BAG", label_value: "energy_label", **dates})
    labels["energy_label_int"] = labels["energy_label"].map(ENERGY_LABEL_TO_INT)
    labels = labels.dropna(subset=["id_BAG", "energy_label_int"])
    # A residence can hold several labels (e.g. one at delivery, a later one for the existing home). Keep the
    # latest registered, then the latest recorded; of labels tied on both dates, the best class, so the choice
    # never depends on the export's row order. Without this the merge below repeats the residence.
    for column in dates.values():
        # A string sort is a date sort only for YYYYMMDD: any other format must stop the prep, not reorder labels.
        labels[column] = pd.to_datetime(labels[column], format="%Y%m%d", errors="raise")
    labels = labels.sort_values(
        ["registered", "recorded", "energy_label_int"],
        ascending=[True, True, False],
        kind="stable",
        na_position="first",
    ).drop_duplicates("id_BAG", keep="last")

    return residences.merge(labels[["id_BAG", "energy_label_int"]], on="id_BAG", how="left")


def _join_buildings_residences(buildings: gpd.GeoDataFrame, residences: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    # BAG residences arrive in lon/lat (CRS84); the height tiles are in RD New
    # (EPSG:28992). Reproject before the spatial join so "within" is meaningful.
    residences = residences.to_crs(buildings.crs)
    joined = gpd.sjoin(residences, buildings, predicate="within")
    # Overlapping pands can both contain a residence; count it once, in the smallest pand.
    joined = joined.sort_values(["floor_area_ground_m2", "id_BAG_right"], kind="stable")
    joined = joined[~joined.index.duplicated()]
    joined["energy_label_int"] = joined["energy_label_int"].astype("float")

    # Floor-area-weighted mean energy label per building. Vectorised group sums
    # (no groupby-apply) so it behaves the same across pandas 2.0-3.0.
    labelled = joined.dropna(subset="energy_label_int")
    by_building = labelled["index_right"]
    weighted_label_sum = (labelled["energy_label_int"] * labelled["floor_area_m2"]).groupby(by_building).sum()
    floor_area_sum = labelled["floor_area_m2"].groupby(by_building).sum()
    # .round() breaks exact ties half-to-even: a mean of 2.5 becomes label 2, 3.5 becomes 4. The
    # committed results use this rule; no source specifies a tie rule for mixed-label buildings.
    mean_label = (weighted_label_sum / floor_area_sum).round().rename("energy_label_int")
    # A mixed-use residence lists its uses comma-separated; split its floor area evenly over them.
    uses = joined["end_use"].str.split(",")
    votes = (
        joined.assign(end_use=uses, floor_area_m2=joined["floor_area_m2"] / uses.str.len())
        .explode("end_use")
        .groupby(["index_right", "end_use"])["floor_area_m2"]
        .sum()
        .reset_index()
    )
    # The largest floor area wins; a tie goes to woonfunctie, then kantoorfunctie.
    votes["tie_rank"] = votes["end_use"].map({"woonfunctie": 2, "kantoorfunctie": 1}).fillna(0)
    end_use = (
        votes.sort_values(["index_right", "floor_area_m2", "tie_rank"], kind="stable")
        .drop_duplicates("index_right", keep="last")
        .set_index("index_right")["end_use"]
    )
    # Every residence adds floor area, but only one with a woonfunctie is a dwelling.
    is_dwelling = joined["end_use"].str.contains("woonfunctie", regex=False, na=False)
    floor_area_and_count = (
        joined.assign(dwelling_id=joined["id_BAG_left"].where(is_dwelling))
        .groupby("index_right")
        .agg(
            floor_area_total_m2=("floor_area_m2", "sum"),
            number_of_residences=("dwelling_id", "nunique"),
        )
    )

    buildings = cast(
        "gpd.GeoDataFrame",
        buildings.merge(mean_label, left_index=True, right_index=True, how="left")
        .merge(end_use, left_index=True, right_index=True, how="left")
        .merge(floor_area_and_count, left_index=True, right_index=True, how="left"),
    )
    buildings["energy_label"] = buildings["energy_label_int"].replace(
        {value: key for key, value in ENERGY_LABEL_TO_INT.items()},
    )
    return buildings


def _clip_to_boundary(buildings: gpd.GeoDataFrame, boundary: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Keep only the pands whose footprint sits inside the municipal boundary polygon."""
    boundary_geom = boundary.to_crs(buildings.crs).union_all()
    pand_id = _first_existing_column(buildings.columns, PAND_ID_COLUMNS, "BAG pand id")
    # A pand is in when any of its parts is, so a pand on the boundary is not cut into a partial footprint.
    inside = (
        buildings.geometry.representative_point().within(boundary_geom).groupby(buildings[pand_id]).transform("any")
    )
    # Contiguous index, as the pre-clip concat(ignore_index=True) used to guarantee downstream.
    return buildings[inside].reset_index(drop=True)


def main() -> None:
    """Prepare model input geodata."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--height-manifest", required=True)
    parser.add_argument("--bag-residences", required=True)
    parser.add_argument("--energy-labels", required=True)
    parser.add_argument("--boundary", help="City boundary GeoJSON; buildings outside it are dropped.")
    parser.add_argument("--output", required=True)
    parser.add_argument("--layer", required=True)
    args = parser.parse_args()

    # Clip before deriving geometry: the facade/volume work and the sjoin then run
    # only on buildings that survive, instead of on the whole national tile extent.
    boundary = gpd.read_file(args.boundary) if args.boundary else None
    height_tiles = _read_height_tiles(Path(args.height_manifest), boundary)
    if boundary is not None:
        height_tiles = _clip_to_boundary(height_tiles, boundary)

    buildings = _prepare_buildings(height_tiles)
    residences = _prepare_residences(Path(args.bag_residences), Path(args.energy_labels))
    prepared = _join_buildings_residences(buildings, residences)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    prepared.to_file(output, layer=args.layer, driver="GPKG")


if __name__ == "__main__":
    main()
